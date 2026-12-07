import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

from PySide6.QtWebEngineWidgets import QWebEngineView
from PySide6.QtWebEngineCore import QWebEnginePage
from PySide6.QtCore import QUrl, Signal, Qt
from PySide6 import QtWidgets, QtCore, QtGui


# ==================== 核心地图控件 ====================
class MapPage(QWebEnginePage):
    """
    自定义 QWebEnginePage，用于拦截 JS console.log 实现 Python-JS 通信。
    PySide6 版本。
    """
    def __init__(self, parent=None):
        super().__init__(parent)
        self._console_handler = None

    def javaScriptConsoleMessage(self, level, message, lineNumber, sourceID):
        # PySide6: level 是 QWebEnginePage.JavaScriptConsoleMessageLevel 枚举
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
    """
    Leaflet Canvas 渲染 + 回调函数/信号（绕过信号槽绑定问题）
    这是底层地图控件，直接操作 Web 引擎。
    """
    # PySide6 信号：点击地图上的点时发射
    sig_point_clicked = Signal(dict)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._is_ready = False
        self._pending_points = None
        self._pending_highlight = None

        # 保留 Python 回调方式（兼容旧接口）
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
        try:
            data = json.loads(payload)
            # 兼容旧回调接口
            cb = self.on_point_clicked_callback
            if cb is not None:
                cb_self = getattr(cb, '__self__', None)
                print(f"[MapWidget] 回调对象 id={id(cb) if cb_self is None else id(cb_self)}, 方法={cb.__qualname__}")
                cb(data)
                print(f"[MapWidget] 回调返回成功")
            else:
                print("[MapWidget] 警告: on_point_clicked_callback 未设置")
            # 同时发射 PySide6 信号
            self.sig_point_clicked.emit(data)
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
        """加载点数据到地图"""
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
        """高亮指定测点"""
        if not self._is_ready:
            self._pending_highlight = point_id
            return
        self.page().runJavaScript(f"if(window.highlightPoint) window.highlightPoint({int(point_id)});")


# ==================== 可嵌入模块 ====================
class MapModule(QtWidgets.QWidget):
    """
    可嵌入的地图模块。
    可嵌入任意 QWidget / QMainWindow / QTabWidget，或独立显示。
    """
    sig_point_clicked = Signal(dict)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._selected_point = None
        self._setup_ui()

    def _setup_ui(self):
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)

        # 顶部信息栏
        info_bar = QtWidgets.QHBoxLayout()
        self.lbl_count = QtWidgets.QLabel("测点数: 0")
        self.lbl_count.setStyleSheet("color: #555; font-size: 11px;")
        info_bar.addWidget(self.lbl_count)
        info_bar.addStretch()
        self.lbl_status = QtWidgets.QLabel("地图加载中...")
        self.lbl_status.setStyleSheet("color: #2196F3; font-size: 11px;")
        info_bar.addWidget(self.lbl_status)
        layout.addLayout(info_bar)

        # 核心地图控件
        self.map_widget = MapWidget()
        self.map_widget.sig_point_clicked.connect(self._on_point_clicked)
        self.map_widget.loadFinished.connect(self._on_map_ready)
        layout.addWidget(self.map_widget, 1)  # stretch=1，占满剩余空间

    def _on_map_ready(self, ok):
        self.lbl_status.setText("地图就绪" if ok else "地图加载失败")

    def _on_point_clicked(self, pt_data: dict):
        self._selected_point = pt_data
        pt_id = pt_data.get('id', 'unknown')
        self.lbl_status.setText(f"选中测点 ID: {pt_id}")
        self.sig_point_clicked.emit(pt_data)

    # ---------------- 外部接口 ----------------

    def set_data(self, points: list[dict]):
        """加载点数据。points: 包含 id, lat, lon, color 等字段的字典列表。"""
        self.map_widget.load_points(points)
        self.lbl_count.setText(f"测点数: {len(points)}")

    def highlight_point(self, point_id: int):
        """高亮指定测点"""
        self.map_widget.highlight(point_id)

    def set_callback(self, callback):
        """
        设置点击回调函数（兼容 gui_base.py 的旧接口）。
        callback(pt_data: dict) -> None
        """
        self.map_widget.on_point_clicked_callback = callback

    def get_selected_point(self) -> dict | None:
        """获取最后一次点击的测点数据"""
        return self._selected_point


# ==================== 独立弹窗 ====================
class MapDialog(QtWidgets.QDialog):
    """
    地图独立窗口（模态或非模态对话框）。
    用法参考 gui_dataEditor_pyside6.py 的 ATEMEditorDialog。
    """
    sig_point_clicked = Signal(dict)

    def __init__(self, points: list[dict] = None, parent=None,
                 title="地图查看器", modal: bool = False):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(1000, 750)
        if modal:
            self.setWindowModality(Qt.WindowModal)

        self._selected_point = None
        self._setup_ui()

        if points is not None:
            self.module.set_data(points)

    def _setup_ui(self):
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(5, 5, 5, 5)

        # 嵌入地图模块（隐藏内部状态栏，自己控制）
        self.module = MapModule()
        self.module.sig_point_clicked.connect(self._on_point_clicked)
        layout.addWidget(self.module, 1)

        # 底部按钮栏
        btn_layout = QtWidgets.QHBoxLayout()
        btn_layout.addStretch()

        # 显示当前选中信息
        self.lbl_selection = QtWidgets.QLabel("未选中测点")
        self.lbl_selection.setStyleSheet("color: #666; font-size: 12px;")
        btn_layout.addWidget(self.lbl_selection)
        btn_layout.addSpacing(20)

        # 确定 / 取消 / 关闭
        btn_ok = QtWidgets.QPushButton("确定")
        btn_ok.setDefault(True)
        btn_ok.clicked.connect(self.accept)
        btn_layout.addWidget(btn_ok)

        btn_cancel = QtWidgets.QPushButton("取消")
        btn_cancel.clicked.connect(self.reject)
        btn_layout.addWidget(btn_cancel)

        layout.addLayout(btn_layout)

    def _on_point_clicked(self, pt_data: dict):
        self._selected_point = pt_data
        pt_id = pt_data.get('id', 'unknown')
        self.lbl_selection.setText(f"当前选中: 测点 #{pt_id}")
        self.sig_point_clicked.emit(pt_data)

    # ---------------- 外部接口 ----------------

    def set_data(self, points: list[dict]):
        """加载点数据"""
        self.module.set_data(points)

    def highlight_point(self, point_id: int):
        """高亮指定测点"""
        self.module.highlight_point(point_id)

    def set_callback(self, callback):
        """设置底层地图点击回调（兼容旧接口）"""
        self.module.set_callback(callback)

    def get_selected_point(self) -> dict | None:
        """获取最后一次点击的测点"""
        return self._selected_point

    @classmethod
    def show_map(cls, points: list[dict], parent=None, title="地图查看器"):
        """
        类方法，一键弹出模态地图窗口。
        返回 (accepted: bool, selected_point: dict | None)。
        """
        dialog = cls(points=points, parent=parent, title=title, modal=True)
        result = dialog.exec()
        if result == QtWidgets.QDialog.Accepted:
            return True, dialog.get_selected_point()
        else:
            return False, None


# ==================== 便捷入口 ====================
def show_map(points: list[dict], parent=None, title="地图查看器",
             modal: bool = True, callback=None):
    """
    便捷函数：一键显示地图。

    Parameters
    ----------
    points : list[dict]
        点数据列表，每个元素建议包含：id, lat, lon, color（可选）
    parent : QWidget, optional
        父窗口
    title : str
        窗口标题
    modal : bool
        是否以模态对话框方式显示（True=阻塞，False=非阻塞立即返回）
    callback : callable, optional
        点击测点时的回调函数 callback(pt_data: dict)

    Returns
    -------
    若 modal=True : (bool, dict | None)  -> (是否确认, 选中的测点)
    若 modal=False: MapDialog 实例（自行保管引用防止被回收）
    """
    dialog = MapDialog(points=points, parent=parent, title=title, modal=modal)
    if callback is not None:
        dialog.sig_point_clicked.connect(callback)
    if modal:
        result = dialog.exec()
        return result == QtWidgets.QDialog.Accepted, dialog.get_selected_point()
    else:
        dialog.show()
        return dialog


# ==================== 工具函数 ====================
def values_to_hex(values, cmap='RdBu_r', vmin=None, vmax=None):
    """将数值数组映射为十六进制颜色字符串列表"""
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


# ==================== 用法示例 ====================
if __name__ == "__main__":
    import sys

    # 强制 pyqtgraph 使用 PySide6（如果同时用到的话）
    import os
    os.environ["PYQTGRAPH_QT_LIB"] = "PySide6"

    app = QtWidgets.QApplication(sys.argv)

    # 模拟测点数据
    np.random.seed(42)
    n_points = 300
    # 模拟北京附近的坐标
    lons = 116.3 + np.random.randn(n_points) * 0.08
    lats = 39.9 + np.random.randn(n_points) * 0.08
    values = np.random.randn(n_points)
    colors = values_to_hex(values, cmap='RdBu_r')

    points = []
    for i in range(n_points):
        points.append({
            'id': i,
            'lat': float(lats[i]),
            'lon': float(lons[i]),
            'value': float(values[i]),
            'color': colors[i]
        })

    # ============================================================
    # 选择测试模式："dialog" 或 "embed"
    # ============================================================
    test_mode = "dialog"

    if test_mode != "dialog":
        # ===== 方式1：独立弹窗（模态）=====
        def on_click(pt):
            print(f"[实时回调] 点击了测点 {pt.get('id')}")
        # 方式 1a: 使用便捷函数
        accepted, selected = show_map(points, title="测点分布图 - 模态对话框",
                                      modal=True, callback=on_click)
        print(f"[测试] 弹窗关闭: accepted={accepted}, selected={selected}")

        # 方式 1b: 使用类方法（效果同上）
        # accepted, selected = MapDialog.show_map(points, title="测点分布图")

        # 方式 1c: 非模态弹窗 + 实时回调
        # dialog = show_map(points, title="非模态地图", modal=False, callback=on_click)
        # dialog.show()  # 已包含在 show_map 中

    else:
        # ===== 方式2：嵌入到主窗口 =====
        main_window = QtWidgets.QMainWindow()
        main_window.setWindowTitle("主窗口 - 嵌入地图测试")
        main_window.resize(1200, 800)

        # 中央放地图模块
        map_module = MapModule()
        map_module.set_data(points)
        map_module.sig_point_clicked.connect(
            lambda pt: print(f"[主窗口收到信号] 点击测点 ID={pt.get('id')}")
        )
        main_window.setCentralWidget(map_module)

        main_window.show()
        sys.exit(app.exec())
