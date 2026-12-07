import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

from PyQt6.QtWebEngineWidgets import QWebEngineView
from PyQt6.QtWebEngineCore import QWebEnginePage
from PyQt6.QtCore import QUrl


class MapPage(QWebEnginePage):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._console_handler = None

    def javaScriptConsoleMessage(self, level, message, lineNumber, sourceID):
        # 修复：PyQt6 的 level 是枚举，不能和 int 比较
        level_map = {
            QWebEnginePage.JavaScriptConsoleMessageLevel.InfoMessageLevel: "Info",
            QWebEnginePage.JavaScriptConsoleMessageLevel.WarningMessageLevel: "Warn",
            QWebEnginePage.JavaScriptConsoleMessageLevel.ErrorMessageLevel: "Error",
        }
        prefix = level_map.get(level, "Fatal")
        
        # 调试：打印所有 JS 日志
        print(f"[JS-{prefix}] {sourceID}:{lineNumber} | {message}")

        if self._console_handler and isinstance(message, str) and message.startswith("PYPOINT|"):
            try:
                self._console_handler(message[8:])
            except Exception as e:
                print(f"[MapPage] _console_handler 异常: {e}")


class MapWidget(QWebEngineView):
    """Leaflet Canvas 渲染 + 回调函数（绕过信号槽绑定问题）"""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self._is_ready = False
        self._pending_points = None
        self._pending_highlight = None
        
        # 关键：直接存 Python 回调，不经过 pyqtSignal
        self.on_point_clicked_callback = None

        self._page = MapPage(self)
        self._page._console_handler = self._handle_console
        self.setPage(self._page)

        self.loadFinished.connect(self._on_load_finished)
        self.setHtml(self._generate_html(), baseUrl=QUrl("https://localhost"))

    def _on_load_finished(self, ok):
        print(f"[MapWidget] loadFinished: {ok}")
        self._is_ready = True
        if self._pending_points is not None:
            self.load_points(self._pending_points)
            self._pending_points = None
        if self._pending_highlight is not None:
            self.highlight(self._pending_highlight)
            self._pending_highlight = None

    def _handle_console(self, payload: str):
        print(f"[MapWidget] 收到 JS: {payload[:60]}...")
        try:
            data = json.loads(payload)
            cb = self.on_point_clicked_callback
            if cb is not None:
                # 诊断：打印回调绑定的 self 的 id
                cb_self = getattr(cb, '__self__', None)
                print(f"[MapWidget] 回调对象 id={id(cb) if cb_self is None else id(cb_self)}, 方法={cb.__qualname__}")
                cb(data)
                print(f"[MapWidget] 回调返回成功")
            else:
                print("[MapWidget] 警告: on_point_clicked_callback 未设置")
        except Exception as e:
            print(f"[MapWidget] 回调异常: {e}")
            import traceback
            traceback.print_exc()

    def _generate_html(self):
        return """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/leaflet@1.9.4/dist/leaflet.css" crossorigin=""/>
<script src="https://cdn.jsdelivr.net/npm/leaflet@1.9.4/dist/leaflet.js" crossorigin=""></script>
<style>
    html, body { margin:0; padding:0; height:100%; overflow:hidden; background:#1a1a1a; }
    #map { width:100%; height:100%; }
</style>
</head>
<body>
<div id="map"></div>
<script>
    var map = L.map('map', {preferCanvas: true});
    var markerLayer = L.layerGroup().addTo(map);

    var esriImagery = L.tileLayer(
        'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}', {
        attribution: 'Tiles &copy; Esri', maxZoom: 19
    });
    var esriTopo = L.tileLayer(
        'https://server.arcgisonline.com/ArcGIS/rest/services/World_Topo_Map/MapServer/tile/{z}/{y}/{x}', {
        attribution: 'Tiles &copy; Esri', maxZoom: 19
    });
    var openTopo = L.tileLayer(
        'https://{s}.tile.opentopomap.org/{z}/{x}/{y}.png', {
        attribution: 'Map data: &copy; OpenStreetMap, SRTM | Style: &copy; OpenTopoMap',
        subdomains: 'abc', maxZoom: 17
    });

    esriImagery.addTo(map);
    L.control.layers({
        "Esri 卫星影像": esriImagery,
        "Esri 地形图": esriTopo,
        "OpenTopoMap": openTopo
    }, null, {collapsed: true, position: 'topright'}).addTo(map);
    L.control.scale({metric: true, imperial: false, position: 'bottomleft'}).addTo(map);

    window.loadPoints = function(pts) {
        markerLayer.clearLayers();
        if (!pts || pts.length === 0) return;
        var coords = [];
        pts.forEach(function(p) {
            coords.push([p.lat, p.lon]);
            var m = L.circleMarker([p.lat, p.lon], {
                radius: 4,
                stroke: false,
                fillColor: p.color || '#ef5350',
                fillOpacity: 0.85,
                ptId: p.id,
                origFill: p.color || '#ef5350'
            });
            m.on('click', function() {
                console.log("PYPOINT|" + JSON.stringify({id: p.id}));
            });
            m.addTo(markerLayer);
        });
        if (coords.length > 0) {
            var bounds = L.latLngBounds(coords);
            map.fitBounds(bounds, {padding: [80, 80], maxZoom: 14, animate: false});
        }
    };

    window.highlightPoint = function(pid) {
        markerLayer.eachLayer(function(m) {
            if (m.options.ptId === pid) {
                m.setStyle({radius: 8, stroke: true, color: '#00e676', weight: 2, fillColor: '#69f0ae'});
                map.panTo(m.getLatLng());
            } else {
                m.setStyle({radius: 4, stroke: false, fillColor: m.options.origFill || '#ef5350'});
            }
        });
    };
</script>
</body>
</html>"""

    def load_points(self, points: list[dict]):
        clean = []
        for p in points:
            cp = {
                'id': int(p.get('id', 0)),
                'lat': float(p['lat']) if 'lat' in p else 0.0,
                'lon': float(p['lon']) if 'lon' in p else 0.0,
                'color': str(p.get('color', '#ef5350')),
            }
            clean.append(cp)

        if not self._is_ready:
            self._pending_points = clean
            return

        js = f"if(window.loadPoints) window.loadPoints({json.dumps(clean)});"
        self.page().runJavaScript(js)

    def highlight(self, point_id: int):
        if not self._is_ready:
            self._pending_highlight = point_id
            return
        self.page().runJavaScript(f"if(window.highlightPoint) window.highlightPoint({int(point_id)});")


def values_to_hex(values, cmap='RdBu_r', vmin=None, vmax=None):
    values = np.asarray(values, dtype=float)
    valid = np.isfinite(values)
    if not np.any(valid):
        return ['#999999'] * len(values)
    vmin = vmin if vmin is not None else np.min(values[valid])
    vmax = vmax if vmax is not None else np.max(values[valid])
    if vmin == vmax:
        return ['#999999'] * len(values)
    norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
    cmap_obj = plt.get_cmap(cmap)
    rgba = cmap_obj(norm(values))
    hex_colors = []
    for i, c in enumerate(rgba):
        if not np.isfinite(values[i]):
            hex_colors.append('#999999')
        else:
            hex_colors.append(mcolors.to_hex(c))
    return hex_colors