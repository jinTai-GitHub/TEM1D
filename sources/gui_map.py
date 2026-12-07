import sys
import json
import random
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QTableWidget, QTableWidgetItem, QSplitter, QLabel, QPushButton
)
from PyQt6.QtWebEngineWidgets import QWebEngineView
from PyQt6.QtCore import Qt, QTimer, QUrl


class TerrainMapView(QWebEngineView):
    """
    基于 Leaflet + 在线地形瓦片的测点地图组件。
    默认使用 Esri WorldTopoMap（含地形渲染和中文标注），
    同时提供 OpenTopoMap、卫星影像图层切换。
    """
    def __init__(self, parent=None):
        super().__init__(parent)
        self._points = []
        # baseUrl 避免某些相对路径警告，此处使用 CDN 绝对路径，无实际影响
        self.setHtml(self._generate_html(), baseUrl=QUrl("https://localhost"))

    def _generate_html(self):
        return """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" 
      integrity="sha256-p4NxAoJBhIIN+hmNHrzRCf9tD/miZyoHS5obTRR9BMY=" crossorigin=""/>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js" 
        integrity="sha256-20nQCchB9co0qIjJZRGuk2/Z9VM+kNiyxNV1lvTlZBo=" crossorigin=""></script>
<style>
    html, body { margin: 0; padding: 0; height: 100%; overflow: hidden; background: #f0f0f0; }
    #map { width: 100%; height: 100%; }
    .point-tooltip { font-size: 11px; font-weight: bold; color: #b71c1c;
                     text-shadow: 1px 1px 0 #fff; border: none; background: none; box-shadow: none; }
    .survey-popup { font-family: "Microsoft YaHei", sans-serif; font-size: 13px; line-height: 1.5; }
    .survey-popup b { color: #c62828; }
</style>
</head>
<body>
<div id="map"></div>
<script>
    var map = L.map('map');
    var markerLayer = L.layerGroup().addTo(map);

    // 1. Esri World Topo Map (推荐：地形+中文标注，中国区域较完整)
    var esriTopo = L.tileLayer(
        'https://server.arcgisonline.com/ArcGIS/rest/services/World_Topo_Map/MapServer/tile/{z}/{y}/{x}', {
        attribution: 'Tiles &copy; Esri',
        maxZoom: 19
    });

    // 2. OpenTopoMap (开源，简洁地形渲染)
    var openTopo = L.tileLayer(
        'https://{s}.tile.opentopomap.org/{z}/{x}/{y}.png', {
        attribution: 'Map data: &copy; OpenStreetMap, SRTM | Style: &copy; OpenTopoMap',
        subdomains: 'abc',
        maxZoom: 17
    });

    // 3. 卫星影像 (用于对照实际地表)
    var esriImagery = L.tileLayer(
        'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}', {
        attribution: 'Tiles &copy; Esri',
        maxZoom: 19
    });

    // 默认加载 Esri 地形图
    esriTopo.addTo(map);

    // 图层切换
    L.control.layers({
        "Esri 地形图 (详细)": esriTopo,
        "OpenTopoMap (开源)": openTopo,
        "卫星影像": esriImagery
    }, null, {collapsed: true, position: 'topright'}).addTo(map);

    // 比例尺
    L.control.scale({metric: true, imperial: false, position: 'bottomleft'}).addTo(map);

    // 接收 Python 数据并渲染测点
    window.setSurveyPoints = function(points) {
        markerLayer.clearLayers();
        if (!points || points.length === 0) return;

        var latlngs = [];
        points.forEach(function(pt) {
            var lat = pt.lat;
            var lon = pt.lon;
            latlngs.push([lat, lon]);

            var marker = L.circleMarker([lat, lon], {
                radius: pt.radius || 7,
                color: pt.color || '#c62828',
                weight: 2,
                fillColor: pt.fillColor || '#ef5350',
                fillOpacity: 0.85
            });

            // 构建 popup
            var html = '<div class="survey-popup">' +
                       '<b>测点 ' + (pt.id !== undefined ? pt.id : '') + '</b><br>' +
                       '纬度: ' + lat.toFixed(6) + '<br>' +
                       '经度: ' + lon.toFixed(6);
            if (pt.x !== undefined && pt.y !== undefined) {
                html += '<br>平面 X: ' + pt.x + '<br>平面 Y: ' + pt.y;
            }
            if (pt.elev !== undefined) {
                html += '<br>高程: ' + pt.elev + ' m';
            }
            if (pt.note) {
                html += '<br>备注: ' + pt.note;
            }
            html += '</div>';
            marker.bindPopup(html);

            // 永久显示测点编号
            marker.bindTooltip(String(pt.id !== undefined ? pt.id : ''), {
                permanent: true, direction: 'top', offset: [0, -8],
                className: 'point-tooltip'
            });

            marker.addTo(markerLayer);
        });

        // 自动缩放以适应所有测点
        if (latlngs.length > 0) {
            var bounds = L.latLngBounds(latlngs);
            map.fitBounds(bounds, {padding: [80, 80], maxZoom: 14, animate: true});
        }
    };

    // 高亮指定 ID 测点
    window.highlightPoint = function(pid) {
        markerLayer.eachLayer(function(layer) {
            var tip = layer.getTooltip();
            if (tip && tip.getContent() === String(pid)) {
                layer.setStyle({radius: 13, color: '#2e7d32', fillColor: '#81c784', weight: 3});
                map.panTo(layer.getLatLng());
                layer.openPopup();
            } else {
                layer.setStyle({radius: 7, color: '#c62828', fillColor: '#ef5350', weight: 2});
            }
        });
    };
</script>
</body>
</html>"""

    def load_survey_points(self, points):
        """
        向地图加载/刷新测点。
        points: list[dict], 必须包含 lat、lon；建议包含 id、x、y、elev、note。
        """
        self._points = points
        js = f"if(window.setSurveyPoints) window.setSurveyPoints({json.dumps(points)});"
        self.page().runJavaScript(js)

    def highlight(self, point_id):
        """高亮指定 ID 的测点并居中"""
        self.page().runJavaScript(f"if(window.highlightPoint) window.highlightPoint({point_id});")


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("航空电磁测点地形显示 (PyQt6 + Leaflet)")
        self.resize(1400, 900)

        splitter = QSplitter(Qt.Orientation.Horizontal)

        # 左侧面板：测点数据表格
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(6, 6, 6, 6)
        left_layout.addWidget(QLabel("测点列表（点击行可在地图中高亮对应测点）"))
        self.table = QTableWidget()
        self.table.setColumnCount(6)
        self.table.setHorizontalHeaderLabels(["ID", "纬度", "经度", "X (m)", "Y (m)", "高程(m)"])
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        left_layout.addWidget(self.table)

        btn = QPushButton("手动刷新地图测点")
        btn.clicked.connect(self.send_to_map)
        left_layout.addWidget(btn)

        # 右侧面板：地图
        self.map_view = TerrainMapView()

        splitter.addWidget(left)
        splitter.addWidget(self.map_view)
        splitter.setSizes([360, 1040])
        self.setCentralWidget(splitter)

        # 模拟数据：广东-广西某区域测线
        self._data = self.generate_demo_data()
        self.fill_table()

        # 表格联动地图
        self.table.itemSelectionChanged.connect(self.on_table_select)

        # 延迟发送数据到地图，等待 Web 引擎完成初始化
        QTimer.singleShot(1000, self.send_to_map)

    def generate_demo_data(self):
        """模拟一条航空电磁测线数据"""
        pts = []
        base_lat, base_lon = 23.85, 110.45  # 近似广西东部
        for i in range(20):
            lat = base_lat + i * 0.04 + random.uniform(-0.005, 0.005)
            lon = base_lon + i * 0.06 + random.uniform(-0.005, 0.005)
            pts.append({
                'id': i,
                'lat': round(lat, 6),
                'lon': round(lon, 6),
                'x': 10000 + i * 400,
                'y': 20000 + i * 250,
                'elev': round(80 + random.uniform(-30, 120), 1),
                'note': f'测线L1-点{i}'
            })
        return pts

    def fill_table(self):
        self.table.setRowCount(len(self._data))
        for i, pt in enumerate(self._data):
            self.table.setItem(i, 0, QTableWidgetItem(str(pt['id'])))
            self.table.setItem(i, 1, QTableWidgetItem(str(pt['lat'])))
            self.table.setItem(i, 2, QTableWidgetItem(str(pt['lon'])))
            self.table.setItem(i, 3, QTableWidgetItem(str(pt['x'])))
            self.table.setItem(i, 4, QTableWidgetItem(str(pt['y'])))
            self.table.setItem(i, 5, QTableWidgetItem(str(pt['elev'])))
        self.table.resizeColumnsToContents()

    def send_to_map(self):
        self.map_view.load_survey_points(self._data)

    def on_table_select(self):
        items = self.table.selectedItems()
        if items:
            row = items[0].row()
            pid = self._data[row]['id']
            self.map_view.highlight(pid)


if __name__ == '__main__':
    app = QApplication(sys.argv)
    app.setStyle('Fusion')
    win = MainWindow()
    win.show()
    sys.exit(app.exec())