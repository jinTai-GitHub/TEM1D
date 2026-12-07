import numpy as np
import os,sys
import pyqtgraph as pg
from PyQt6 import QtWidgets, QtCore, QtGui

# ==================== MouseMode 架构（参考 glue） ====================
class MouseModeBase(QtCore.QObject):
    """
    参考 glue.viewers.matplotlib.mouse_mode.MouseMode
    封装一种鼠标交互模式，和工具栏互斥激活
    """
    sig_status_message = QtCore.pyqtSignal(str)

    def __init__(self, plot_widget):
        super().__init__()
        self.plot_widget = plot_widget
        self.active = False

    def activate(self):
        self.active = True

    def deactivate(self):
        self.active = False

    def on_mouse_press(self, event):
        """子类重写：处理鼠标按下，event 为 QMouseEvent"""
        pass

    def on_mouse_drag(self, event):
        """子类重写：处理鼠标拖拽，event 为 QMouseEvent"""
        pass

    def on_mouse_release(self, event):
        """子类重写：处理鼠标释放，event 为 QMouseEvent"""
        pass


class PanMode(MouseModeBase):
    """浏览模式：允许 pyqtgraph 默认的平移/缩放行为"""

    def __init__(self, plot_widget):
        super().__init__(plot_widget)
        self.name = "浏览"
        self.icon = "🔍"

    def activate(self):
        super().activate()
        vb = self.plot_widget.getViewBox()
        vb.setMouseMode(pg.ViewBox.PanMode)
        self.plot_widget.setMouseEnabled(x=True, y=True)
        self.sig_status_message.emit("浏览模式：滚轮缩放，右键拖拽平移")


class MarkPointMode(MouseModeBase):
    """
    单点标记模式
    点击最近的数据点切换其坏点状态
    """

    def __init__(self, plot_widget, editor_tab):
        super().__init__(plot_widget)
        self.editor_tab = editor_tab
        self.name = "标记点"
        self.icon = "👆"
        self._pick_radius = 10  # 像素容差，参考 glue 的 PICK_THRESH

    def activate(self):
        super().activate()
        vb = self.plot_widget.getViewBox()
        vb.setMouseMode(pg.ViewBox.PanMode)  # 保持 PanMode，但我们在 click 事件里拦截
        self.plot_widget.setMouseEnabled(x=False, y=False)
        self.sig_status_message.emit("标记模式：点击最近的数据点切换坏点状态")

    def deactivate(self):
        super().deactivate()
        self.plot_widget.setMouseEnabled(x=True, y=True)

    def _event_to_scene_pos(self, event):
        """将 QMouseEvent 转为 scene 坐标（像素）"""
        return self.plot_widget.mapToScene(event.pos())
    
    def _view_to_data(self, xView, yView):
        """将 ViewBox 坐标转为数据坐标"""
        xRaw = 10**xView if self.plot_widget.getAxis('bottom').logMode else xView
        yRaw = 10**yView if self.plot_widget.getAxis('left').logMode else yView
        return xRaw, yRaw
    
    def _data_to_view(self, xData, yData):
        """将数据坐标转为 ViewBox 坐标"""
        xView = np.log10(xData) if self.plot_widget.getAxis('bottom').logMode else xData
        yView = np.log10(yData) if self.plot_widget.getAxis('left').logMode else yData
        return xView, yView
    
    def on_mouse_press(self, event):
        if not self.active:
            return

        scene_pos = self._event_to_scene_pos(event)
        vb = self.plot_widget.getViewBox()

        # 找到最近的数据点（在 scene 像素坐标系中计算距离）
        best_dist = float('inf')
        best_rec = -1
        best_ch = -1

        for ch in range(self.editor_tab.nCh):
            x_data = np.arange(self.editor_tab.nRec)
            y_data = self.editor_tab.data[:, ch]
            x_view, y_view = self._data_to_view(x_data, y_data)
            for i in range(self.editor_tab.nRec):
                pt = vb.mapViewToScene(pg.Point(x_view[i], y_view[i]))
                dist = np.hypot(pt.x() - scene_pos.x(), pt.y() - scene_pos.y())
                if dist < best_dist and dist < self._pick_radius * 2:
                    best_dist = dist
                    best_rec = i
                    best_ch = ch

        if best_rec >= 0:
            self.editor_tab.toggle_invalid(best_rec, best_ch)
            self.sig_status_message.emit(
                f"已切换 测点 {best_rec} / 通道 {best_ch} 的坏点状态"
            )
        else:
            self.sig_status_message.emit("未点击到有效数据点")


class RectSelectMode(MouseModeBase):
    """
    矩形框选模式
    参考 glue 的 ROI 拖拽选择，拖拽画矩形框批量标记/取消标记
    """

    def __init__(self, plot_widget, editor_tab):
        super().__init__(plot_widget)
        self.editor_tab = editor_tab
        self.name = "框选"
        self.icon = "⬜"
        self._roi = None
        self._drag_start = None

    def activate(self):
        super().activate()
        # 【关键】显式禁用 X 和 Y 轴的 autoRange，防止被 A 按钮污染
        vb = self.plot_widget.getViewBox()
        vb.enableAutoRange(x=False, y=False)
        self.plot_widget.setMouseEnabled(x=False, y=False) #切换到这个模式的时候，禁用鼠滚轮缩放和右键拖拽
        self.sig_status_message.emit("框选模式：视图已锁定, 拖拽画出矩形，批量标记/取消坏点")

    def deactivate(self):
        super().deactivate()
        self._remove_roi()
        self._clear_selection_visuals()
        self.plot_widget.setMouseEnabled(x=True, y=True)

    def _remove_roi(self):
        if self._roi is not None:
            self.plot_widget.getViewBox().removeItem(self._roi)
            self._roi = None

    def _clear_selection_visuals(self):
        """清除框选时的视觉反馈（高亮 + 标签）"""
        for j in range(self.editor_tab.nCh):
            if j < len(self.editor_tab.highlight_dots):
                self.editor_tab.highlight_dots[j].clear()
        self.editor_tab.selection_info.setVisible(False)

    def _event_to_data(self, event):
        """将 QMouseEvent 转为ViewBox坐标"""
        scene_pos = self.plot_widget.mapToScene(event.pos())
        vb = self.plot_widget.getViewBox()
        return vb.mapSceneToView(scene_pos)

    def _view_to_data(self, xView, yView):
        """将 ViewBox 坐标转为数据坐标"""
        xRaw = 10**xView if self.plot_widget.getAxis('bottom').logMode else xView
        yRaw = 10**yView if self.plot_widget.getAxis('left').logMode else yView
        return xRaw, yRaw

    def on_mouse_press(self, event):
        if not self.active:
            return
        vb = self.plot_widget.getViewBox()
        vb.enableAutoRange(x=False, y=False)
        self._drag_start = self._event_to_data(event)
        self._locked_x_range, self._locked_y_range = vb.viewRange()

    def on_mouse_drag(self, event):
        if not self.active or self._drag_start is None:
            return
        current = self._event_to_data(event)

        x0, y0 = self._drag_start.x(), self._drag_start.y()
        x1, y1 = current.x(), current.y()
        if self._roi is None:
            self._roi = QtWidgets.QGraphicsRectItem()
            # 红色虚线框，cosmetic=True 保证线宽始终是 2 像素，不受缩放影响
            pen = QtGui.QPen(QtGui.QColor(255, 0, 0))
            pen.setWidth(4)
            pen.setStyle(QtCore.Qt.PenStyle.DashLine)
            pen.setCosmetic(True)
            self._roi.setPen(pen)
            # 半透明黄色填充，让你能直观看到框的范围，确认位置
            self._roi.setBrush(QtGui.QBrush(QtGui.QColor(255, 255, 0, 10)))
            # 【关键1】禁用事件拦截！否则鼠标在框上移动时事件被它吃掉，拖拽会中断/乱跳
            self._roi.setEnabled(False)
            # 【关键2】置顶，确保框在曲线和散点之上
            self._roi.setZValue(100)
            self.plot_widget.getViewBox().addItem(self._roi)

        x_min_view, x_max_view = sorted([x0, x1])
        y_min_view, y_max_view = sorted([y0, y1])
        x_max_view += 1e-6 if (abs(x_max_view - x_min_view) < 1e-9) else .0
        y_max_view += 1e-6 if (abs(y_max_view - y_min_view) < 1e-9) else .0
        self._roi.setRect(QtCore.QRectF(x_min_view, y_min_view, x_max_view - x_min_view, y_max_view - y_min_view))

        # ===== 实时高亮显示圈中的点 =====
        x_min_raw,y_min_raw = self._view_to_data(x_min_view, y_min_view)# 将 ViewBox 坐标转为数据坐标
        x_max_raw,y_max_raw = self._view_to_data(x_max_view, y_max_view)# 将 ViewBox 坐标转为数据坐标
            
        x_data = np.arange(self.editor_tab.nRec)
        for j in self.editor_tab.current_channels:
            y = self.editor_tab.data[:, j]
            in_rect = (
                (x_data >= x_min_raw) & (x_data <= x_max_raw) &
                (y >= y_min_raw) & (y <= y_max_raw)
            )
            idx = np.where(in_rect)[0]
            if len(idx) > 0:
                self.editor_tab.highlight_dots[j].setData(x_data[idx], y[idx])
            else:
                self.editor_tab.highlight_dots[j].clear()


        # ===== 计算总点数 & 更新边界标签 =====
        x_indices = np.arange(self.editor_tab.nRec)[:, None]
        mask = (
            (x_indices >= x_min_raw) & (x_indices <= x_max_raw) &
            (self.editor_tab.data >= y_min_raw) & (self.editor_tab.data <= y_max_raw)
        )
        n_inside = np.count_nonzero(mask)
        self.editor_tab.selection_info.setPos(x1, y1)#设置标签的位置,让它跟鼠标一起移动
        self.editor_tab.selection_info.setText(f"选中点数量: {n_inside}")
        self.editor_tab.selection_info.setVisible(True)

        self.sig_status_message.emit(f"框选中：{n_inside} 个点 | 释放鼠标完成标记/取消")

    def on_mouse_release(self, event):
        if not self.active or self._drag_start is None:
            return

        current = self._event_to_data(event)

        x_min_view, x_max_view = sorted([self._drag_start.x(), current.x()])
        y_min_view, y_max_view = sorted([self._drag_start.y(), current.y()])
        x_min_raw, y_min_raw = self._view_to_data(x_min_view, y_min_view)# 将 ViewBox 坐标转为数据坐标
        x_max_raw, y_max_raw = self._view_to_data(x_max_view, y_max_view)# 将 ViewBox 坐标转为数据坐标

        # 找出矩形内的所有数据点
        mask = np.zeros((self.editor_tab.nRec, self.editor_tab.nCh), dtype=bool)
        for ch in self.editor_tab.current_channels:
            x_data = np.arange(self.editor_tab.nRec)
            y_data = self.editor_tab.data[:, ch]
            in_rect = (
                (x_data >= x_min_raw) & (x_data <= x_max_raw) &
                (y_data >= y_min_raw) & (y_data <= y_max_raw)
            )
            mask[:, ch] = in_rect

        n_selected = np.count_nonzero(mask)
        if n_selected > 0:
            # 判断是标记还是取消：如果选区内坏点占多数则取消，否则标记
            current_bad_in_sel = self.editor_tab.invalid_mask[mask]
            if np.mean(current_bad_in_sel) > 0.5:
                self.editor_tab.set_invalid_mask(mask, add=False)
                self.sig_status_message.emit(f"框选取消 {n_selected} 个坏点标记")
            else:
                self.editor_tab.set_invalid_mask(mask, add=True)
                self.sig_status_message.emit(f"框选标记 {n_selected} 个坏点")

        self._drag_start = None
        self._remove_roi()
        self._clear_selection_visuals()

class XRangeSelectMode(MouseModeBase):
    """
    X 区间选择模式
    拖拽画出一条竖向带，只要数据点的 X（测点编号）落在区间内，就全部标记/取消。
    Y 方向不限（贯穿整个视图）。
    """

    def __init__(self, plot_widget, editor_tab):
        super().__init__(plot_widget)
        self.editor_tab = editor_tab
        self.name = "区间"
        self.icon = "↔️"
        self._roi_lines = []   # 存储两条竖线和填充带
        self._drag_start = None

    def activate(self):
        super().activate()
        vb = self.plot_widget.getViewBox()
        vb.enableAutoRange(x=False, y=False)
        self.plot_widget.setMouseEnabled(x=False, y=False)
        self.sig_status_message.emit("区间模式：拖拽选择 X 范围，贯穿全部 Y 方向")

    def deactivate(self):
        super().deactivate()
        self._remove_roi()
        self._clear_selection_visuals()
        self.plot_widget.setMouseEnabled(x=True, y=True)

    def _remove_roi(self):
        vb = self.plot_widget.getViewBox()
        for item in self._roi_lines:
            vb.removeItem(item)
        self._roi_lines = []

    def _clear_selection_visuals(self):
        for j in range(self.editor_tab.nCh):
            if j < len(self.editor_tab.highlight_dots):
                self.editor_tab.highlight_dots[j].clear()
        self.editor_tab.selection_info.setVisible(False)

    def _event_to_data(self, event):
        scene_pos = self.plot_widget.mapToScene(event.pos())
        vb = self.plot_widget.getViewBox()
        return vb.mapSceneToView(scene_pos)

    def _view_to_data(self, xView, yView):
        xRaw = 10**xView if self.plot_widget.getAxis('bottom').logMode else xView
        yRaw = 10**yView if self.plot_widget.getAxis('left').logMode else yView
        return xRaw, yRaw

    def on_mouse_press(self, event):
        if not self.active:
            return
        vb = self.plot_widget.getViewBox()
        vb.enableAutoRange(x=False, y=False)
        self._drag_start = self._event_to_data(event)
        self._locked_x_range, self._locked_y_range = vb.viewRange()

    def on_mouse_drag(self, event):
        if not self.active or self._drag_start is None:
            return

        current = self._event_to_data(event)
        x0, x1 = self._drag_start.x(), current.x()
        x_min_view, x_max_view = sorted([x0, x1])
        x_max_view += 1e-6 if abs(x_max_view - x_min_view) < 1e-9 else 0.0

        # 获取当前视图 Y 范围，让条带"贯穿"整个画面
        y_min_view, y_max_view = self._locked_y_range

        # 首次创建 ROI 可视化元素：两条竖线 + 半透明填充带
        if not self._roi_lines:
            pen = QtGui.QPen(QtGui.QColor(255, 0, 0))
            pen.setWidth(4)
            pen.setStyle(QtCore.Qt.PenStyle.DashLine)
            pen.setCosmetic(True)

            # 左竖线
            line_l = QtWidgets.QGraphicsLineItem()
            line_l.setPen(pen)
            line_l.setEnabled(False)
            line_l.setZValue(100)
            vb = self.plot_widget.getViewBox()
            vb.addItem(line_l)
            self._roi_lines.append(line_l)

            # 右竖线
            line_r = QtWidgets.QGraphicsLineItem()
            line_r.setPen(pen)
            line_r.setEnabled(False)
            line_r.setZValue(100)
            vb.addItem(line_r)
            self._roi_lines.append(line_r)

            # 半透明填充带
            band = QtWidgets.QGraphicsRectItem()
            band_pen = QtGui.QPen(QtGui.QColor(255, 0, 0, 50))
            band_pen.setWidth(1)
            band_pen.setCosmetic(True)
            band.setPen(band_pen)
            band.setBrush(QtGui.QBrush(QtGui.QColor(255, 255, 0, 15)))
            band.setEnabled(False)
            band.setZValue(99)
            vb.addItem(band)
            self._roi_lines.append(band)

        # 更新两条竖线位置
        self._roi_lines[0].setLine(x_min_view, y_min_view, x_min_view, y_max_view)
        self._roi_lines[1].setLine(x_max_view, y_min_view, x_max_view, y_max_view)
        # 更新填充带
        self._roi_lines[2].setRect(
            QtCore.QRectF(x_min_view, y_min_view,
                          x_max_view - x_min_view,
                          y_max_view - y_min_view)
        )

        # ===== 实时高亮：只判 X，Y 不限 =====
        x_min_raw, _ = self._view_to_data(x_min_view, 0)
        x_max_raw, _ = self._view_to_data(x_max_view, 0)
        x_data = np.arange(self.editor_tab.nRec)

        for j in self.editor_tab.current_channels:
            y = self.editor_tab.data[:, j]
            in_range = (x_data >= x_min_raw) & (x_data <= x_max_raw)
            idx = np.where(in_range)[0]
            if len(idx) > 0:
                self.editor_tab.highlight_dots[j].setData(x_data[idx], y[idx])
            else:
                self.editor_tab.highlight_dots[j].clear()

        # 计算总点数（所有通道）
        mask = np.zeros((self.editor_tab.nRec, self.editor_tab.nCh), dtype=bool)
        for ch in range(self.editor_tab.nCh):
            mask[:, ch] = (x_data >= x_min_raw) & (x_data <= x_max_raw)
        n_inside = np.count_nonzero(mask)

        self.editor_tab.selection_info.setPos(x1, current.y())
        self.editor_tab.selection_info.setText(f"选中点数量: {n_inside}")
        self.editor_tab.selection_info.setVisible(True)

        self.sig_status_message.emit(f"区间选中：{n_inside} 个点 | 释放鼠标完成标记/取消")

    def on_mouse_release(self, event):
        if not self.active or self._drag_start is None:
            return

        current = self._event_to_data(event)
        x_min_view, x_max_view = sorted([self._drag_start.x(), current.x()])
        x_min_raw, _ = self._view_to_data(x_min_view, 0)
        x_max_raw, _ = self._view_to_data(x_max_view, 0)

        # 只判 X，所有 Y 都计入
        mask = np.zeros((self.editor_tab.nRec, self.editor_tab.nCh), dtype=bool)
        x_data = np.arange(self.editor_tab.nRec)
        for ch in self.editor_tab.current_channels:
            in_range = (x_data >= x_min_raw) & (x_data <= x_max_raw)
            mask[:, ch] = in_range

        n_selected = np.count_nonzero(mask)
        if n_selected > 0:
            current_bad_in_sel = self.editor_tab.invalid_mask[mask]
            if np.mean(current_bad_in_sel) > 0.5:
                self.editor_tab.set_invalid_mask(mask, add=False)
                self.sig_status_message.emit(f"区间取消 {n_selected} 个坏点标记")
            else:
                self.editor_tab.set_invalid_mask(mask, add=True)
                self.sig_status_message.emit(f"区间标记 {n_selected} 个坏点")

        self._drag_start = None
        self._remove_roi()
        self._clear_selection_visuals()

class PlotEventFilter(QtCore.QObject):
    """
    参考 glue 的 MouseMode 事件分发机制。
    在 PlotWidget 的 viewport 上拦截鼠标事件，分发给当前 MouseMode。
    """

    def __init__(self, plot_editor_tab):
        super().__init__(plot_editor_tab)
        self.editor = plot_editor_tab
        self._pressed = False

    def eventFilter(self, obj, event):
        # 浏览模式下不拦截，让 pyqtgraph 的 ViewBox 自己处理平移/缩放
        if isinstance(self.editor._current_mode, PanMode):
            return False

        etype = event.type()

        if etype == QtCore.QEvent.Type.MouseButtonPress:
            self._pressed = True
            self.editor._current_mode.on_mouse_press(event)
            return True  # 拦截，阻止 ViewBox 处理

        elif etype == QtCore.QEvent.Type.MouseMove:
            if self._pressed:
                self.editor._current_mode.on_mouse_drag(event)
            return True

        elif etype == QtCore.QEvent.Type.MouseButtonRelease:
            self._pressed = False
            self.editor._current_mode.on_mouse_release(event)
            return True

        return False


# ==================== 子页面：可视化编辑 ====================
class PlotEditorTab(QtWidgets.QWidget):
    """第一个 Tab：绘图与交互编辑"""

    # 状态变更信号（参考 glue 的 CallbackProperty）
    sig_invalid_changed = QtCore.pyqtSignal(object)  # 参数：invalid_mask
    sig_save_requested = QtCore.pyqtSignal()
    sig_apply_requested = QtCore.pyqtSignal()

    def __init__(self, parent=None):
        self.refreshCount =0
        super().__init__(parent)
        self._setup_ui()
        self.data = None
        self.times = None
        self.nRec = 0
        self.nCh = 0
        self.invalid_mask = None
        self.display_mode = 'all'
        self.current_channels = []
        self._channel_colors = []
        self._channel_brushes = []

        # 操作历史（简单版撤销/重做）
        self._history = []
        self._history_idx = -1
        self._max_history = 50

    def _setup_ui(self):
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(5, 5, 5, 5)

        # ========== 工具栏（参考 glue 的 BasicToolbar） ==========
        toolbar = QtWidgets.QHBoxLayout()

        # 模式切换按钮组（互斥，像 glue 的工具栏）
        self.mode_group = QtWidgets.QButtonGroup(self)
        self.mode_group.setExclusive(True)

        self.btn_pan = QtWidgets.QPushButton("🔍 浏览")
        self.btn_pan.setCheckable(True)
        self.btn_pan.setChecked(True)
        self.btn_pan.clicked.connect(lambda: self._activate_mode('pan'))
        self.mode_group.addButton(self.btn_pan)
        toolbar.addWidget(self.btn_pan)

        self.btn_mark = QtWidgets.QPushButton("👆 标记点")
        self.btn_mark.setCheckable(True)
        self.btn_mark.clicked.connect(lambda: self._activate_mode('mark'))
        self.mode_group.addButton(self.btn_mark)
        toolbar.addWidget(self.btn_mark)

        self.btn_rect = QtWidgets.QPushButton("⬜ 框选")
        self.btn_rect.setCheckable(True)
        self.btn_rect.clicked.connect(lambda: self._activate_mode('rect'))
        self.mode_group.addButton(self.btn_rect)
        toolbar.addWidget(self.btn_rect)
        # 在 _setup_ui 的 toolbar 区域，框选按钮后面加：
        self.btn_xrange = QtWidgets.QPushButton("↔️ 区间")
        self.btn_xrange.setCheckable(True)
        self.btn_xrange.clicked.connect(lambda: self._activate_mode('xrange'))
        self.mode_group.addButton(self.btn_xrange)
        toolbar.addWidget(self.btn_xrange)

        toolbar.addSpacing(20)

        # 显示模式：按钮显示全部 + 下拉框选单通道（下拉框始终可用）
        self.btn_all = QtWidgets.QPushButton("显示全部通道")
        self.btn_all.clicked.connect(lambda: self._set_display_mode('all'))
        toolbar.addWidget(self.btn_all)

        toolbar.addWidget(QtWidgets.QLabel("通道:"))
        self.combo_channel = QtWidgets.QComboBox()
        self.combo_channel.currentIndexChanged.connect(self._on_channel_selected)
        toolbar.addWidget(self.combo_channel)
        toolbar.addSpacing(20)

        # 撤销/重做
        self.btn_undo = QtWidgets.QPushButton("↩ 撤销")
        self.btn_undo.clicked.connect(self.undo)
        self.btn_undo.setShortcut(QtGui.QKeySequence("Ctrl+Z"))
        toolbar.addWidget(self.btn_undo)

        self.btn_redo = QtWidgets.QPushButton("↪ 重做")
        self.btn_redo.clicked.connect(self.redo)
        self.btn_redo.setShortcut(QtGui.QKeySequence("Ctrl+Y"))
        toolbar.addWidget(self.btn_redo)

        toolbar.addSpacing(20)

        # 快捷操作
        self.btn_clear = QtWidgets.QPushButton("清除所有标记")
        self.btn_clear.clicked.connect(self.clear_all_marks)
        toolbar.addWidget(self.btn_clear)

        self.btn_auto = QtWidgets.QPushButton("自动标记异常值")
        self.btn_auto.clicked.connect(self.auto_mark_outliers)
        toolbar.addWidget(self.btn_auto)

        # 状态标签
        toolbar.addStretch()
        self.lbl_status = QtWidgets.QLabel("就绪")
        toolbar.addWidget(self.lbl_status)

        layout.addLayout(toolbar)

        # ========== 绘图区 ==========
        self.plot_widget = pg.PlotWidget()
        self._apply_sci_style(self.plot_widget)
        layout.addWidget(self.plot_widget)

        # 框选信息标签（固定在视图右上角）
        self.selection_info = pg.TextItem(
            text="", color=(0, 0, 0),
            fill=pg.mkBrush(255, 255, 255, 200),
            anchor=(1, 1)  # 右下角对齐
        )
        self.selection_info.setVisible(False)
        self.plot_widget.addItem(self.selection_info)

        # 初始化容器
        self.curves = []
        self.dots = []
        self.bad_marks = []
        self.highlight_dots = []

        # ========== 初始化 MouseMode（参考 glue 的模式管理） ==========
        self.modes = {
            'pan': PanMode(self.plot_widget),
            'mark': MarkPointMode(self.plot_widget, self),
            'rect': RectSelectMode(self.plot_widget, self),
            'xrange': XRangeSelectMode(self.plot_widget, self),  
        }
        self._current_mode = self.modes['pan']
        self._current_mode.activate()

        # 连接所有模式的状态消息到标签
        for mode in self.modes.values():
            mode.sig_status_message.connect(self.lbl_status.setText)

        # 连接鼠标事件到当前模式（改为事件过滤器，参考 glue 的事件分发）
        self._event_filter = PlotEventFilter(self)
        self.plot_widget.viewport().installEventFilter(self._event_filter)

        # 自定义右键菜单
        self.plot_widget.setMenuEnabled(False)
        self.plot_widget.getViewBox().menu = None  # 禁用默认右键菜单

    def _activate_mode(self, mode_name):
        """激活指定模式，自动停用其他模式（参考 glue 的 toolbar）"""
        if self._current_mode is not None:
            self._current_mode.deactivate()
        self._current_mode = self.modes[mode_name]
        self._current_mode.activate()

    def _set_display_mode(self, mode):
        """切换显示模式：全部通道 / 单通道"""
        self.display_mode = mode
        if mode == 'single' and self.nCh > 0:
            idx = self.combo_channel.currentIndex()
            if idx >= 0:
                self.current_channels = [idx]
                self.lbl_status.setText(f"单通道模式：显示 Ch-{idx}")
        else:
            self.current_channels = list(range(self.nCh))
            self.lbl_status.setText("显示全部通道")
        self.refresh()

    def _on_channel_selected(self, index):
        """下拉框选择通道时触发"""
        if index < 0 or self.data is None:
            return
        self.display_mode = 'single'
        self.current_channels = [index]
        self.btn_all.setChecked(False)
        self.lbl_status.setText(f"单通道模式：显示 Ch-{index}")
        self.refresh()

    def _apply_sci_style(self, pw):
        pw.setBackground('w')
        pw.setAntialiasing(True)
        pw.setLabel('bottom', '测点编号', **{
            'color': '#000000', 'font-size': '14px', 'font-family': 'Times New Roman'
        })
        pw.setLabel('left', '响应值', **{
            'color': '#000000', 'font-size': '14px', 'font-family': 'Times New Roman'
        })
        pw.showGrid(x=True, y=True, alpha=0.3)
        pw.setLogMode(x=False, y=True)
        pw.getAxis('bottom').enableAutoSIPrefix(True)
        pw.getAxis('left').enableAutoSIPrefix(True)
        # pw.enableAutoRange(x=False, y=True)

    def set_data(self, data, times):
        """接收 (nRec, nChannel) 数据"""
        self.data = np.abs(data.copy().astype(float))
        self.data = np.maximum(self.data, 1e-12)
        self.times = times
        self.nRec, self.nCh = data.shape
        self.invalid_mask = np.zeros((self.nRec, self.nCh), dtype=bool)

        # 计算通道颜色（供 combo box 和 plot 共用）
        colors = [pg.intColor(i, self.nCh, maxValue=220) for i in range(self.nCh)]
        self._channel_colors = colors
        self._channel_brushes = [pg.mkBrush(color=c, alpha=100) for c in colors]

        # 填充通道下拉框（先屏蔽信号，避免 addItem 触发 refresh 时 dots 还未初始化）
        self.combo_channel.blockSignals(True)
        self.combo_channel.clear()
        for j in range(self.nCh):
            self.combo_channel.addItem(f"Ch-{j}")
            self.combo_channel.setItemData(
                j, colors[j], QtCore.Qt.ItemDataRole.ForegroundRole
            )
        self.combo_channel.blockSignals(False)

        self._init_plot_items()
        # 初始化完成后直接设为全部显示
        self._set_display_mode('all')
        self.combo_channel.setCurrentIndex(0)  # 下拉框默认选"全部"
        self.refresh()

    def _init_plot_items(self):
        """根据通道数创建曲线和散点"""
        for c in self.curves:
            self.plot_widget.removeItem(c)
        for d in self.dots:
            self.plot_widget.removeItem(d)
        for b in self.bad_marks:
            self.plot_widget.removeItem(b)
        for h in getattr(self, 'highlight_dots', []):
            self.plot_widget.removeItem(h)

        self.curves.clear()
        self.dots.clear()
        self.bad_marks.clear()
        self.highlight_dots = []

        for j in range(self.nCh):
            pen = pg.mkPen(color=self._channel_colors[j], width=1.0)
            curve = pg.PlotDataItem(pen=pen,) # 全部用PlotDataItem, 可以自动转换
            self.plot_widget.addItem(curve)
            self.curves.append(curve)

            dot = pg.PlotDataItem(
                pen=pg.mkPen(None),# 不绘制曲线,只绘制点
                symbol='o', symbolSize=4,
                symbolPen=pg.mkPen(None), symbolBrush=self._channel_brushes[j],
            )
            self.plot_widget.addItem(dot)
            self.dots.append(dot)

            bad = pg.PlotDataItem(
                pen=pg.mkPen(None),
                symbol='x', symbolSize=5,
                symbolPen=pg.mkPen(None), symbolBrush=pg.mkBrush(255, 0, 0, 240),
            )
            self.plot_widget.addItem(bad)
            self.bad_marks.append(bad)

            # 框选高亮（拖拽时临时显示圈中的点）
            hl = pg.PlotDataItem(
                pen=pg.mkPen(None),
                symbol='o', symbolSize=5,
                symbolPen=pg.mkPen('k', width=1), 
                symbolBrush=pg.mkBrush(255, 255, 0, 220),  # 亮黄色
            )
            self.plot_widget.addItem(hl)
            self.highlight_dots.append(hl)

        if self.nRec > 0:
            y_all = self.data.ravel()
            y_min_raw = np.percentile(y_all, 0.1) * 0.5
            y_max_raw = np.percentile(y_all, 99.9) * 2
            y_min_view = np.log10(y_min_raw) if self.plot_widget.getAxis('left').logMode else y_min_raw
            y_max_view = np.log10(y_max_raw) if self.plot_widget.getAxis('left').logMode else y_max_raw
            self.plot_widget.setRange(
                xRange=[0, self.nRec - 1],
                yRange=[y_min_view, y_max_view],
                padding=0
            )
        self.plot_widget.getViewBox().disableAutoRange()
    
    # ==================== 核心数据操作（带历史记录） ====================
    def _push_history(self):
        """保存当前状态到历史栈"""
        if self.invalid_mask is None:
            return
        # 截断 redo 分支
        self._history = self._history[:self._history_idx + 1]
        self._history.append(self.invalid_mask.copy())
        if len(self._history) > self._max_history:
            self._history.pop(0)
        else:
            self._history_idx += 1
        self._update_undo_buttons()

    def undo(self):
        if self._history_idx > 0:
            self._history_idx -= 1
            self.invalid_mask = self._history[self._history_idx].copy()
            self.refresh()
            self.sig_invalid_changed.emit(self.invalid_mask)
            self.lbl_status.setText(f"撤销：历史记录 {self._history_idx + 1}/{len(self._history)}")

    def redo(self):
        if self._history_idx < len(self._history) - 1:
            self._history_idx += 1
            self.invalid_mask = self._history[self._history_idx].copy()
            self.refresh()
            self.sig_invalid_changed.emit(self.invalid_mask)
            self.lbl_status.setText(f"重做：历史记录 {self._history_idx + 1}/{len(self._history)}")

    def _update_undo_buttons(self):
        self.btn_undo.setEnabled(self._history_idx > 0)
        self.btn_redo.setEnabled(self._history_idx < len(self._history) - 1)

    def toggle_invalid(self, rec_idx, ch_idx):
        """切换单个点的坏点状态"""
        self._push_history()
        self.invalid_mask[rec_idx, ch_idx] = not self.invalid_mask[rec_idx, ch_idx]
        self.refresh()
        self.sig_invalid_changed.emit(self.invalid_mask)

    def set_invalid_mask(self, mask, add=True):
        """
        批量设置坏点
        add=True: 标记为坏点
        add=False: 取消坏点标记
        """
        self._push_history()
        if add:
            self.invalid_mask = self.invalid_mask | mask
        else:
            self.invalid_mask = self.invalid_mask & (~mask)
        self.refresh()
        self.sig_invalid_changed.emit(self.invalid_mask)

    def clear_all_marks(self):
        """清除所有标记"""
        if np.any(self.invalid_mask):
            self._push_history()
            self.invalid_mask[:] = False
            self.refresh()
            self.sig_invalid_changed.emit(self.invalid_mask)
            self.lbl_status.setText("已清除所有坏点标记")

    def auto_mark_outliers(self):
        """自动标记异常值（3-sigma 规则）"""
        self._push_history()
        for ch in range(self.nCh):
            y = self.data[:, ch]
            median = np.median(y)
            mad = np.median(np.abs(y - median))
            if mad > 0:
                threshold = 5 * mad  # 约 3.5 sigma
                self.invalid_mask[:, ch] |= np.abs(y - median) > threshold
        self.refresh()
        n_bad = np.count_nonzero(self.invalid_mask)
        self.sig_invalid_changed.emit(self.invalid_mask)
        self.lbl_status.setText(f"自动标记完成：共 {n_bad} 个坏点")

    def refresh(self):
        """根据数据和掩码刷新显示"""
        if self.data is None:
            return

        x = np.arange(self.nRec)
        for j in range(self.nCh):
            y = self.data[:, j]
            valid_mask = ~self.invalid_mask[:, j]
            bad_mask = self.invalid_mask[:, j]

            if self.display_mode == 'single' and j not in self.current_channels:
                # 非当前通道：置灰（灰色 + 半透明 + 小点）
                self.curves[j].setPen(pg.mkPen(color=self._channel_colors[j], width=1.0))
                self.curves[j].setOpacity(0.2)
                self.dots[j].setSymbolBrush(pg.mkBrush(180, 180, 180, 50))
                self.dots[j].setSymbolSize(2)
                self.dots[j].setData(x[valid_mask], y[valid_mask])
                self.bad_marks[j].clear()
                if j < len(self.highlight_dots):
                    self.highlight_dots[j].clear()
                continue
            if self.display_mode == 'single' and j in self.current_channels:
                self.curves[j].setPen(pg.mkPen(color=self._channel_colors[j], width=3.0))
                self.curves[j].setOpacity(1.0)
                self.dots[j].setSymbolSize(6)
                self.dots[j].setSymbolBrush(self._channel_brushes[j])

                
            if self.display_mode == 'all':
                self.curves[j].setPen(pg.mkPen(color=self._channel_colors[j], width=2.0))
                self.curves[j].setOpacity(1.0)
                self.dots[j].setSymbolSize(4)
                self.dots[j].setSymbolBrush(self._channel_brushes[j])
                
            # 当前通道或全部模式：恢复正常颜色
            if self._channel_brushes:
                self.dots[j].setBrush(self._channel_brushes[j])

            # 绘制曲线
            self.curves[j].setData(x[valid_mask], y[valid_mask])
            # 显示有效点
            self.dots[j].setData(x[valid_mask], y[valid_mask])

            # 显示坏点（红×）
            bad_idx = np.where(bad_mask)[0]
            if len(bad_idx) > 0:
                self.bad_marks[j].setData(x[bad_idx], y[bad_idx])
            else:
                self.bad_marks[j].clear()

            # 清除框选高亮
            if j < len(self.highlight_dots):
                self.highlight_dots[j].clear()
            
        self._update_undo_buttons()
    
    
# ==================== 子页面：数据表格 ====================
class DataTableTab(QtWidgets.QWidget):
    """第二个 Tab：原始数据表格查看"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._setup_ui()
        self.data = None
        self.invalid_mask = None

    def _setup_ui(self):
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(5, 5, 5, 5)

        toolbar = QtWidgets.QHBoxLayout()
        btn_export = QtWidgets.QPushButton("导出 CSV")
        btn_export.clicked.connect(self.export_csv)
        toolbar.addWidget(btn_export)
        toolbar.addStretch()
        layout.addLayout(toolbar)

        self.table = QtWidgets.QTableWidget()
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        layout.addWidget(self.table)

    def set_data(self, data, times=None):
        """填充表格"""
        self.data = data
        nRec, nCh = data.shape

        self.table.clear()
        self.table.setRowCount(nRec)
        self.table.setColumnCount(nCh)

        headers = [f"Ch-{j}" for j in range(nCh)]
        self.table.setHorizontalHeaderLabels(headers)
        self.table.setVerticalHeaderLabels([f"Pt-{i}" for i in range(nRec)])

        for i in range(min(nRec, 500)):
            for j in range(nCh):
                item = QtWidgets.QTableWidgetItem(f"{data[i, j]:.6e}")
                if data[i, j] <= 0:
                    item.setBackground(QtGui.QColor(255, 200, 200))
                self.table.setItem(i, j, item)

        self.table.resizeColumnsToContents()

    def refresh_highlight(self, invalid_mask):
        """高亮显示被标记的单元格"""
        if self.data is None or invalid_mask is None:
            return

        self.invalid_mask = invalid_mask
        nRec, nCh = self.data.shape

        for i in range(min(nRec, 500)):
            for j in range(nCh):
                item = self.table.item(i, j)
                if item is None:
                    continue
                if invalid_mask[i, j]:
                    item.setBackground(QtGui.QColor(255, 100, 100))
                    item.setForeground(QtGui.QColor(255, 255, 255))
                elif self.data[i, j] <= 0:
                    item.setBackground(QtGui.QColor(255, 200, 200))
                    item.setForeground(QtGui.QColor(0, 0, 0))
                else:
                    item.setBackground(QtGui.QColor(255, 255, 255))
                    item.setForeground(QtGui.QColor(0, 0, 0))

    def export_csv(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "导出数据", "data.csv", "CSV (*.csv)")
        if path and self.data is not None:
            np.savetxt(path, self.data, delimiter=",")


# ==================== 主模块：可嵌入的编辑器 ====================
class ATEMEditorModule(QtWidgets.QWidget):
    """
    ATEM 数据可视化编辑模块
    可嵌入任意 QWidget / QMainWindow，或独立显示
    """
    # 保存完成信号（path 为保存路径，mask 为保存的掩码）
    sig_mask_saved = QtCore.pyqtSignal(str, object)
    sig_mask_applied = QtCore.pyqtSignal(object)

    def __init__(self, parent=None, show_action_bar=True):
        super().__init__(parent)
        self.invalid_mask = None
        self._show_action_bar = show_action_bar
        self._setup_ui()

    def _setup_ui(self):
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self.tabs = QtWidgets.QTabWidget()
        layout.addWidget(self.tabs)

        # Tab 1: 可视化编辑
        self.plot_tab = PlotEditorTab()
        self.tabs.addTab(self.plot_tab, "可视化编辑")

        # Tab 2: 数据表格
        self.table_tab = DataTableTab()
        self.tabs.addTab(self.table_tab, "数据表格")

        # 用 Signal 同步状态（参考 glue 的回调机制），以便子模块间通信
        self.plot_tab.sig_invalid_changed.connect(self._on_invalid_changed)
        
        # ===== 底部操作栏（嵌入模式显示，对话框模式隐藏）=====
        if self._show_action_bar:
            self._setup_action_bar(layout)
    
    def _setup_action_bar(self, parent_layout):
        """底部操作栏：保存掩码 + 应用"""
        action_bar = QtWidgets.QHBoxLayout()
        action_bar.addStretch()

        btn_save = QtWidgets.QPushButton("💾 保存掩码到文件")
        btn_save.clicked.connect(self.save_invalid_mask)
        action_bar.addWidget(btn_save)

        btn_apply = QtWidgets.QPushButton("✅ 应用")
        btn_apply.clicked.connect(self.apply_and_return)
        action_bar.addWidget(btn_apply)

        parent_layout.addLayout(action_bar)

    def _on_invalid_changed(self, invalid_mask):
        """Plot 中的坏点状态变更时同步到 Table"""
        self.invalid_mask = invalid_mask
        self.table_tab.refresh_highlight(invalid_mask)

    # ---------------- 外部接口 ----------------

    def set_data(self, data, times=None):
        """外部传入数据，初始化所有子模块"""
        self.data = np.array(data, dtype=float)
        self.times = times if times is not None else np.arange(self.data.shape[1])
        self.invalid_mask = np.zeros_like(self.data, dtype=bool)

        self.plot_tab.set_data(self.data, self.times)
        self.table_tab.set_data(self.data, self.times)

    def get_clean_data(self):
        """获取当前数据（后续可加入插值后的数据）"""
        return self.data.copy()

    def get_invalid_mask(self):
        """获取标记的坏点掩码"""
        return self.invalid_mask.copy() if self.invalid_mask is not None else None

    def add_tab(self, widget, title):
        """扩展接口：添加新 Tab"""
        self.tabs.addTab(widget, title)

    def on_tab_changed(self, index):
        """Tab 切换时同步状态"""
        if index == 1 and self.invalid_mask is not None:
            self.table_tab.refresh_highlight(self.invalid_mask)

    def mark_invalid(self, mask):
        """外部调用：批量标记坏点"""
        if self.invalid_mask is not None and mask.shape == self.invalid_mask.shape:
            self.plot_tab.set_invalid_mask(mask, add=True)

    # ==================== 保存功能 ====================
    def save_invalid_mask(self, path=None):
        """
        保存 invalid_mask 到文件。
        如果未提供 path，则弹出 QFileDialog 让用户选择。
        返回保存成功的路径，取消则返回 None。
        参考 glue_qt.io.subset_mask.QtSubsetMaskExporter 的实现。
        """
        if self.invalid_mask is None:
            QtWidgets.QMessageBox.warning(self, "警告", "当前没有可保存的掩码数据")
            return None

        # 如果未指定路径，弹出保存对话框
        if path is None:
            filters = (
                "NumPy 二进制 (*.npy);;"
                "NumPy 压缩 (*.npz);;"
                "MATLAB (*.mat);;"
                "CSV 文本 (*.csv)"
            )
            path, selected_filter = QtWidgets.QFileDialog.getSaveFileName(
                self, "保存坏点掩码", "invalid_mask.npy", filters
            )
            if not path:
                return None  # 用户取消

        path = str(path)

        # 根据扩展名自动选择格式（如果用户没写扩展名，默认 npy）
        ext = os.path.splitext(path)[1].lower()
        if ext == '':
            path += '.npy'
            ext = '.npy'

        try:
            if ext == '.npy':
                np.save(path, self.invalid_mask)
            elif ext == '.npz':
                np.savez(path, invalid_mask=self.invalid_mask)
            elif ext == '.csv':
                np.savetxt(path, self.invalid_mask.astype(int), delimiter=",", fmt="%d")
            else:
                # 默认 npy
                np.save(path, self.invalid_mask)
            self.sig_mask_saved.emit(path, self.invalid_mask.copy())
            return path

        except Exception as e:
            QtWidgets.QMessageBox.critical(self, "保存失败", str(e))
            return None

    def apply_and_return(self):
        """
        用户点击"应用/确认"时调用。
        发射 sig_mask_applied，让调用者知道可以来取结果了。
        """
        if self.invalid_mask is not None:
            self.sig_mask_applied.emit(self.invalid_mask.copy())

class ATEMEditorDialog(QtWidgets.QDialog):
    """
    ATEM 坏点编辑器的模态对话框包装
    用法参考 glue_qt.dialogs.link_editor.LinkEditor
    """

    def __init__(self, data, times=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("ATEM 坏点标记编辑器")
        self.resize(1200, 800)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(5, 5, 5, 5)

        # 编辑器主体:show_action_bar=False，隐藏内部按钮
        self.editor = ATEMEditorModule(show_action_bar=False)
        self.editor.set_data(data, times)
        layout.addWidget(self.editor)

        # 底部按钮栏 统一按钮栏
        btn_layout = QtWidgets.QHBoxLayout()
        btn_layout.addStretch()
        
        # 保存到文件（不关闭对话框，只是保存）
        btn_save = QtWidgets.QPushButton("💾 保存到文件")
        btn_save.clicked.connect(self._on_save)
        btn_layout.addWidget(btn_save)
        # 确定：接受结果并关闭
        btn_ok = QtWidgets.QPushButton("确定")
        btn_ok.setDefault(True)
        btn_ok.clicked.connect(self.accept)
        btn_layout.addWidget(btn_ok)
        # 取消：放弃修改
        btn_cancel = QtWidgets.QPushButton("取消")
        btn_cancel.clicked.connect(self.reject)
        btn_layout.addWidget(btn_cancel)

        layout.addLayout(btn_layout)

        # 连接 editor 的信号，让 Dialog 也能响（可选）
        self.editor.sig_mask_saved.connect(self._on_mask_saved)

    def _on_save(self):
        self.editor.save_invalid_mask()

    def _on_mask_saved(self, path, mask):
        """文件保存成功后，在状态栏显示提示（可选）"""
        QtWidgets.QMessageBox.information(self, "保存成功", f"掩码已保存到:\n{path}")

    def get_invalid_mask(self):
        return self.editor.get_invalid_mask()

    @classmethod
    def edit_mask(cls, data, times=None, parent=None):
        """
        类方法，一键弹出编辑器并返回结果。
        返回 (accepted, mask) 元组。
        """
        dialog = cls(data, times=times, parent=parent)
        result = dialog.exec()
        if result == QtWidgets.QDialog.DialogCode.Accepted:
            return True, dialog.get_invalid_mask()
        else:
            return False, None


class ATEMMultiMomentEditor(QtWidgets.QWidget):
    """
    多磁矩 ATEM 数据编辑器
    复用 ATEMEditorModule 作为单磁矩编辑器
    """

    # 全局信号
    sig_all_saved = QtCore.pyqtSignal(list)      # 参数: [mask0, mask1, ...]
    sig_all_applied = QtCore.pyqtSignal(list)    # 参数: [mask0, mask1, ...]

    def __init__(self, parent=None, show_action_bar=True):
        super().__init__(parent)
        self._show_action_bar = show_action_bar
        self.editors = []          # 存放每个磁矩的 ATEMEditorModule
        self._labels = []          # 每个磁矩的标签
        self._setup_ui()

    def _setup_ui(self):
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        # ===== 顶部：磁矩选择 Tab =====
        self.tabs = QtWidgets.QTabWidget()
        layout.addWidget(self.tabs)

        # 对比视图 Tab（初始化时为空，等 set_data 后填充）
        self.compare_tab = QtWidgets.QWidget()
        self._setup_compare_tab()
        self.tabs.addTab(self.compare_tab, "📊 跨磁矩对比")

        # ===== 底部：全局操作栏 =====
        if self._show_action_bar:
            self._setup_action_bar(layout)

    def _setup_compare_tab(self):
        """初始化跨磁矩对比视图（简单版：每个通道的坏点统计柱状图）"""
        c_layout = QtWidgets.QVBoxLayout(self.compare_tab)
        
        # 可以用 pyqtgraph 画每个磁矩各通道的坏点数量对比
        self.compare_plot = pg.PlotWidget()
        self.compare_plot.setBackground('w')
        self.compare_plot.setLabel('bottom', '通道索引')
        self.compare_plot.setLabel('left', '坏点数量')
        c_layout.addWidget(self.compare_plot)
        
        # 刷新按钮
        btn_refresh = QtWidgets.QPushButton("🔄 刷新统计")
        btn_refresh.clicked.connect(self._refresh_compare)
        c_layout.addWidget(btn_refresh)

    def _setup_action_bar(self, parent_layout):
        action_bar = QtWidgets.QHBoxLayout()
        action_bar.addStretch()

        # 保存当前磁矩
        btn_save_current = QtWidgets.QPushButton("💾 保存当前磁矩掩码")
        btn_save_current.clicked.connect(self.save_current_mask)
        action_bar.addWidget(btn_save_current)

        # 保存全部磁矩到一个 npz
        btn_save_all = QtWidgets.QPushButton("💾 保存全部磁矩掩码")
        btn_save_all.clicked.connect(self.save_all_masks)
        action_bar.addWidget(btn_save_all)

        # 同步标记：把当前磁矩的坏点同步到其他磁矩（同测点同通道）
        btn_sync = QtWidgets.QPushButton("🔄 同步当前标记到全部")
        btn_sync.setToolTip("将当前磁矩 tab 中的坏点掩码同步应用到其他所有磁矩")
        btn_sync.clicked.connect(self._sync_current_to_all)
        action_bar.addWidget(btn_sync)

        btn_apply = QtWidgets.QPushButton("✅ 应用")
        btn_apply.clicked.connect(self.apply_all)
        action_bar.addWidget(btn_apply)

        parent_layout.addLayout(action_bar)

    # ==================== 数据接口 ====================

    def set_data(self, data_list, times_list, labels=None):
        """
        设置多磁矩数据
        
        Parameters
        ----------
        data_list : list[np.ndarray]
            [data0, data1, ...]，每个元素形状 (nRec, nCh_i)
        times_list : list[np.ndarray]
            [times0, times1, ...]，每个元素形状 (nCh_i,)
        labels : list[str], optional
            每个磁矩的标签，如 ['大磁矩(LM)', '小磁矩(SM)']
        """
        n = len(data_list)
        assert n == len(times_list), "data_list 和 times_list 长度必须一致"

        self._labels = labels or [f"磁矩-{i}" for i in range(n)]
        
        # 清除旧的编辑器（除了最后一个对比 tab）
        while self.tabs.count() > 1:
            w = self.tabs.widget(0)
            self.tabs.removeTab(0)
            if isinstance(w, ATEMEditorModule):
                w.deleteLater()
        self.editors.clear()

        # 为每个磁矩创建一个 ATEMEditorModule，show_action_bar=False
        for i, (data, times, label) in enumerate(zip(data_list, times_list, self._labels)):
            editor = ATEMEditorModule(show_action_bar=False)
            editor.set_data(data, times)
            # 把 editor 插入到对比 tab 之前
            self.tabs.insertTab(i, editor, label)
            self.editors.append(editor)

        # 默认选中第一个磁矩
        if n > 0:
            self.tabs.setCurrentIndex(0)

        self._refresh_compare()

    def get_invalid_masks(self):
        """返回所有磁矩的 invalid_mask 列表"""
        return [ed.get_invalid_mask() for ed in self.editors]

    def get_current_editor(self):
        """获取当前选中的磁矩编辑器"""
        idx = self.tabs.currentIndex()
        if 0 <= idx < len(self.editors):
            return self.editors[idx]
        return None

    # ==================== 操作 ====================

    def save_current_mask(self):
        """保存当前磁矩的掩码"""
        editor = self.get_current_editor()
        if editor:
            editor.save_invalid_mask()

    def save_all_masks(self, path=None):
        """
        保存所有磁矩的掩码到一个 .npz 文件
        结构：{'mask_0': ..., 'mask_1': ..., 'labels': [...]}
        """
        masks = self.get_invalid_masks()
        if not masks:
            QtWidgets.QMessageBox.warning(self, "警告", "没有可保存的数据")
            return None

        if path is None:
            path, _ = QtWidgets.QFileDialog.getSaveFileName(
                self, "保存全部磁矩掩码", "all_moment_masks.npz",
                "NumPy 压缩 (*.npz)"
            )
            if not path:
                return None

        try:
            save_dict = {}
            for i, (mask, label) in enumerate(zip(masks, self._labels)):
                key = f"mask_{i}"
                save_dict[key] = mask
            save_dict['labels'] = np.array(self._labels, dtype=object)
            np.savez(path, **save_dict)

            self.sig_all_saved.emit(masks)
            QtWidgets.QMessageBox.information(self, "保存成功", f"已保存到:\n{path}")
            return path

        except Exception as e:
            QtWidgets.QMessageBox.critical(self, "保存失败", str(e))
            return None

    def _sync_current_to_all(self):
        """
        同步标记：把当前磁矩的坏点掩码应用到其他磁矩。
        注意：只同步形状匹配的部分（同 nRec, 同 nCh）
        """
        current = self.get_current_editor()
        if current is None or current.invalid_mask is None:
            return

        src_mask = current.invalid_mask
        n_synced = 0

        for editor in self.editors:
            if editor is current:
                continue
            if editor.invalid_mask is None:
                continue
            # 取交集形状
            sh = tuple(min(a, b) for a, b in zip(src_mask.shape, editor.invalid_mask.shape))
            if sh[0] == 0 or sh[1] == 0:
                continue
            editor.invalid_mask[:sh[0], :sh[1]] |= src_mask[:sh[0], :sh[1]]
            editor.plot_tab.invalid_mask = editor.invalid_mask
            editor.plot_tab.refresh()
            n_synced += 1

        if n_synced > 0:
            QtWidgets.QMessageBox.information(
                self, "同步完成", f"已将当前标记同步到 {n_synced} 个其他磁矩"
            )
            self._refresh_compare()

    def apply_all(self):
        """发射应用信号，返回所有磁矩的掩码"""
        masks = self.get_invalid_masks()
        self.sig_all_applied.emit(masks)

    def _refresh_compare(self):
        """刷新跨磁矩对比视图的柱状图"""
        self.compare_plot.clear()
        masks = self.get_invalid_masks()
        if not masks:
            return

        # 为每个磁矩画一组柱状图，x=通道，y=坏点数量
        x_offset = 0
        bar_width = 0.35
        colors = [pg.intColor(i, len(masks)) for i in range(len(masks))]

        for i, (mask, label) in enumerate(zip(masks, self._labels)):
            if mask is None:
                continue
            n_bad_per_ch = mask.sum(axis=0)  # 每个通道的坏点数
            nCh = len(n_bad_per_ch)
            x = np.arange(nCh) + x_offset
            # 用 BarGraphItem 画柱状图
            bg = pg.BarGraphItem(
                x=x, height=n_bad_per_ch, width=bar_width,
                brush=pg.mkBrush(color=colors[i], alpha=150),
                pen=pg.mkPen(color=colors[i], width=1)
            )
            self.compare_plot.addItem(bg)
            x_offset += bar_width + 0.02

        # 调整 x 范围
        max_ch = max((m.shape[1] for m in masks if m is not None), default=0)
        self.compare_plot.setRange(xRange=[-0.5, max_ch + 0.5])

class ATEMMultiMomentDialog(QtWidgets.QDialog):
    """
    多磁矩编辑器对话框
    """

    def __init__(self, data_list, times_list, labels=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("ATEM 多磁矩坏点标记编辑器")
        self.resize(1400, 900)

        layout = QtWidgets.QVBoxLayout(self)

        # 主体编辑器，隐藏操作栏
        self.editor = ATEMMultiMomentEditor(show_action_bar=False)
        self.editor.set_data(data_list, times_list, labels)
        layout.addWidget(self.editor)

        # 底部对话框按钮
        btn_bar = QtWidgets.QHBoxLayout()
        btn_bar.addStretch()

        btn_save_current = QtWidgets.QPushButton("💾 保存当前")
        btn_save_current.clicked.connect(self.editor.save_current_mask)
        btn_bar.addWidget(btn_save_current)

        btn_save_all = QtWidgets.QPushButton("💾 保存全部")
        btn_save_all.clicked.connect(lambda: self.editor.save_all_masks())
        btn_bar.addWidget(btn_save_all)

        btn_ok = QtWidgets.QPushButton("确定")
        btn_ok.setDefault(True)
        btn_ok.clicked.connect(self.accept)
        btn_bar.addWidget(btn_ok)

        btn_cancel = QtWidgets.QPushButton("取消")
        btn_cancel.clicked.connect(self.reject)
        btn_bar.addWidget(btn_cancel)

        layout.addLayout(btn_bar)

    def get_invalid_masks(self):
        return self.editor.get_invalid_masks()

    @classmethod
    def edit_masks(cls, data_list, times_list, labels=None, parent=None):
        """
        类方法，一键弹窗。
        返回 (accepted, [mask0, mask1, ...])
        """
        dialog = cls(data_list, times_list, labels=labels, parent=parent)
        result = dialog.exec()
        if result == QtWidgets.QDialog.DialogCode.Accepted:
            return True, dialog.get_invalid_masks()
        return False, None

def edit_invalid_mask(data, times=None, labels=None, parent=None):
    """
    统一入口：自动判断单磁矩或多磁矩，弹出对应编辑器。
    
    Parameters
    ----------
    data : np.ndarray | list[np.ndarray]
        单磁矩：形状 (nRec, nCh) 的 ndarray
        多磁矩：[data0, data1, ...] 列表
    times : np.ndarray | list[np.ndarray], optional
        对应的时间数组或时间数组列表
    labels : list[str], optional
        多磁矩时的标签，如 ['大磁矩', '小磁矩']
    parent : QWidget, optional
        父窗口
    
    Returns
    -------
    (accepted, result)
        单磁矩: result 是 mask (ndarray)
        多磁矩: result 是 [mask0, mask1, ...] (list)
    """
    if isinstance(data, list):
        return ATEMMultiMomentDialog.edit_masks(data, times, labels, parent)
    else:
        return ATEMEditorDialog.edit_mask(data, times, parent)
    
# ==================== 用法示例 ====================
if __name__ == "__main__":
    import sys

    np.random.seed(42)
    nRec, nCh = 500, 12
    # 时间窗口：从 1e-5 s 到 1e-2 s（对数均匀分布）
    times = np.logspace(-5, -2, nCh)
    
    # 模拟衰减：exp(-t/τ)，τ 随测点变化
    x = np.arange(nRec)[:, None]
    tau = 1e-3 + 0.5e-3 * np.sin(x / 50)  # 衰变常数随测点变化
    
    # 关键：衰减曲线，早期道大，晚期道小
    data = np.exp(-times[None, :] / tau) * 1e-3  # 幅值 1e-3 起步
    
    # 加噪声
    data *= (1 + np.random.normal(0, 0.05, (nRec, nCh)))
    
    # 异常值（注意：现在是在 1e-3 量级上乘以 100，变成 1e-1）
    # data[100, 3] *= 100      # 从 ~1e-3 变成 ~1e-1
    # data[250, 7] *= 0.01     # 从 ~1e-6 变成 ~1e-8
    # data[400, 10] = -1e-12   # 负值，测试 abs 处理


    app = QtWidgets.QApplication(sys.argv)
    signal_enabled = False
    if signal_enabled:
        # 作为模态对话框使用
        accepted, mask = ATEMEditorDialog.edit_mask(data, times)
        if accepted:
            print(f"用户确认的坏点掩码：{mask.shape},异常点数量：{np.count_nonzero(mask)}")

        # 作为嵌入组件使用
        # module = ATEMEditorModule()
        # module.set_data(data, times)
        # module.sig_mask_applied.connect(lambda mask: print("用户点击应用：", mask.shape))
        # module.sig_mask_saved.connect(lambda path, mask: print(f"已保存到 {path}"))
    else:
        # 假设你有大磁矩和小磁矩两组数据
        hm_data = np.random.randn(500, 20)   # 大磁矩：20个通道
        lm_data = np.random.randn(500, 12)   # 小磁矩：12个通道
        lm_data += data*100
        hm_times = np.logspace(-5, -2, 20)
        lm_times = np.logspace(-5, -2, 12)

        Am_data = np.random.randn(500, 20)   # 大磁矩：20个通道
        Bm_data = np.random.randn(500, 12)   # 小磁矩：12个通道
        Am_times = np.logspace(-5, -2, 20)
        Bm_times = np.logspace(-5, -2, 12)
        print(f"hm.max: {hm_data.max()}, lm.max: {lm_data.max()}")

        # ===== 方式1：模态对话框（推荐用于独立质检流程）=====
        accepted, masks = ATEMMultiMomentDialog.edit_masks(
            [hm_data, lm_data],
            [hm_times, lm_times],
            labels=['大磁矩(HM)', '小磁矩(LM)']
        )
        if accepted:
            lm_mask, sm_mask = masks
            print(f"大磁矩坏点数: {lm_mask.sum()}, 小磁矩坏点数: {sm_mask.sum()}")

        # ===== 方式2：嵌入主窗口（推荐用于集成到大型处理软件）=====
        # editor = ATEMMultiMomentEditor(show_action_bar=True)
        # editor.set_data(
        #     [hm_data, lm_data],
        #     [hm_times, lm_times],
        #     labels=['大磁矩(LM)', '小磁矩(SM)']
        # )
        # app.setCentralWidget(editor)

        # # 获取结果
        # masks = editor.get_invalid_masks()  # 随时读取
        # # 或连接信号
        # editor.sig_all_applied.connect(lambda masks: print("应用:", [m.sum() for m in masks]))