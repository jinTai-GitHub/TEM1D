import pyqtgraph as pg
import numpy as np
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QSplitter,
    QTreeView, QPushButton, QVBoxLayout, 
    QWidget, QFileDialog, QLabel, QHBoxLayout, QDialog,
    QListWidget, QListWidgetItem,QMessageBox, QInputDialog
)
from pyqtgraph import GradientWidget
import numpy as np
import pyqtgraph as pg
from pyqtgraph import PColorMeshItem, ColorBarItem
from scipy.ndimage import gaussian_filter
def plot_sci_style(plot_widget, hm_times, hm_datas, lm_times, lm_datas, point_index):
    """
    SCI 论文风格的双对数时间序列图
    """
    # 清除旧内容
    plot_widget.clear()
    # ========== 1. 基础配置 ==========
    plot_widget.setBackground('w')  # 纯白背景
    # 抗锯齿（必须设置，否则线条有锯齿）
    plot_widget.setAntialiasing(True)
    # 边距设置 [左, 上, 右, 下]（单位：像素，给标签留出空间）
    plot_widget.setContentsMargins(10, 10, 10, 10)
    # ========== 2. 坐标轴样式（SCI 标准） ==========
    # 坐标轴颜色（深灰，比纯黑柔和）
    axis_color = pg.mkPen(color='#333333', width=1.2)
    grid_color = pg.mkPen(color='#CCCCCC', width=0.5, style=pg.QtCore.Qt.PenStyle.DotLine)
    # 字体
    tick_font = pg.QtGui.QFont("Arial", 10)
    label_font = pg.QtGui.QFont("Arial", 11, pg.QtGui.QFont.Weight.Bold)
    # 设置坐标轴
    for axis_name in ['bottom', 'left']:
        ax = plot_widget.getAxis(axis_name)
        ax.setPen(axis_color)
        ax.setTextPen(axis_color)
        ax.setTickPen(axis_color)
        ax.setStyle(tickLength=5, tickFont=tick_font)  # 刻度字体在这里设置
    
    # 网格线
    plot_widget.showGrid(x=True, y=True, alpha=0.4)
    
    # ========== 3. 数据处理（对数坐标安全） ==========
    # 确保数据为正（对数坐标要求）
    hm_times = np.array(hm_times)
    hm_datas = np.array(hm_datas)
    lm_times = np.array(lm_times)
    lm_datas = np.array(lm_datas)
    # 移除零或负值（如果有的话）
    hm_mask = (hm_times > 0) & (hm_datas != 0)
    lm_mask = (lm_times > 0) & (lm_datas != 0)
    hm_t, hm_d = hm_times[hm_mask], hm_datas[hm_mask]
    lm_t, lm_d = lm_times[lm_mask], lm_datas[lm_mask]
    

    # 必须先创建图例，再绘图（某些版本要求）

    # # ========== 4. 绘图（专业配色） ==========
    curve_hm = plot_widget.plot(
        hm_t, hm_d, 
        pen=pg.mkPen(color='#D62728', width=2.5),
        symbol='o', symbolSize=7,
        symbolBrush='#D62728', symbolPen='w',
    )
    
    curve_lm = plot_widget.plot(
        lm_t, lm_d,
        pen=pg.mkPen(color='#1F77B4', width=2.5, style=pg.QtCore.Qt.PenStyle.DashLine),
        symbol='s', symbolSize=7,
        symbolBrush='#1F77B4', symbolPen='w',
    )
    
    # ========== 5. 图例 ==========
    # 设置图例(自动适配位置，透明度)
    legend = plot_widget.addLegend(size=(100, 60), offset=(-10, 10))
    legend.setBrush(pg.mkBrush(color=(255, 255, 255, 200)))
    legend.setPen(pg.mkPen(color='#666666', width=1))
    legend.addItem(curve_hm, 'High Moment')
    legend.addItem(curve_lm, 'Low Moment')
    # 图例字体
    legend_label_style = {'color': '#333333', 'size': '11px', 'bold': True}
    for item in legend.items:
        item[1].setText(item[1].text, **legend_label_style)
    
    # ========== 6. 标签和标题 ==========
    # 轴标签（带单位，斜体表示物理量）
    plot_widget.setLabel('bottom', 'Time', units='s', **{
        'color': '#000000', 'font-size': '16px', 'font-weight': 'regular', 'font-family': 'Times New Roman'
    })
    plot_widget.setLabel('left', 'dB/dt', units='nT/s', **{
        'color': '#000000', 'font-size': '16px', 'font-weight': 'regular', 'font-family':  'Times New Roman'
    })
    # 禁止自动切换单位
    axis_bottom = plot_widget.getAxis('bottom')
    axis_left = plot_widget.getAxis('left')
    axis_bottom.enableAutoSIPrefix(False)
    axis_left.enableAutoSIPrefix(False)
    axis_bottom.setTickSpacing(major=10, minor=1)  # 每10个单位一个主刻度
    # 标题（简洁，无衬线字体）
    plot_widget.setTitle(f"Point #{point_index} Transient Response", 
                        color='#000000', size='13px', bold=True)
    
    # ========== 7. 对数坐标设置 ==========
    plot_widget.setLogMode(x=True, y=True)
    plot_widget.enableAutoRange()  # 自动调整，对数安全
    
    # 禁用自动缩放按钮（保持专业外观）
    # plot_widget.hideButtons()
    # 启用鼠标交互但限制范围（防止缩放到无意义区域）
    plot_widget.setMouseEnabled(x=True, y=True)

def plot_sci_arrs(plot_widget, xArrs, yArrs, labels, colors, title, **kwargs):
    """
    SCI 论文风格的双对数时间序列图
    """
    # 清除旧内容
    plot_widget.clear()
    # ========== 1. 基础配置 ==========
    plot_widget.setBackground('w')  # 纯白背景
    # 抗锯齿（必须设置，否则线条有锯齿）
    plot_widget.setAntialiasing(True)
    # 边距设置 [左, 上, 右, 下]（单位：像素，给标签留出空间）
    plot_widget.setContentsMargins(10, 10, 10, 10)
    # ========== 2. 坐标轴样式（SCI 标准） ==========
    # 坐标轴颜色（深灰，比纯黑柔和）
    axis_color = pg.mkPen(color='#333333', width=1.2)
    grid_color = pg.mkPen(color='#CCCCCC', width=0.5, style=pg.QtCore.Qt.PenStyle.DotLine)
    # 字体
    tick_font = pg.QtGui.QFont("Arial", 10)
    label_font = pg.QtGui.QFont("Arial", 11, pg.QtGui.QFont.Weight.Bold)
    # 设置坐标轴
    for axis_name in ['bottom', 'left']:
        ax = plot_widget.getAxis(axis_name)
        ax.setPen(axis_color)
        ax.setTextPen(axis_color)
        ax.setTickPen(axis_color)
        ax.setStyle(tickLength=5, tickFont=tick_font)  # 刻度字体在这里设置
    
    # 网格线
    plot_widget.showGrid(x=True, y=True, alpha=0.4)
    
    # ========== 3. 数据处理（对数坐标安全） ==========
    # ========== 4. 绘图（专业配色） ==========
    # ========== 5. 图例 ==========
    # 设置图例(自动适配位置，透明度) # 必须先创建图例，再绘图（某些版本要求）
    # 在创建新图例之前清除旧的
    legend = plot_widget.addLegend(size=(100, 60), offset=(-10, 10))
    legend.setBrush(pg.mkBrush(color=(255, 255, 255, 200)))
    legend.setPen(pg.mkPen(color='#666666', width=1))
    curves=[]
    MASK_VALUE = 999999.99
    for xplt,yplt,label,color in zip(xArrs,yArrs,labels,colors):
        # 确保数据为正（对数坐标要求）
        xplt = np.array(xplt)
        yplt = np.abs(np.array(yplt))
        # 移除零或负值（如果有的话）
        hm_mask = (xplt > 0) & (xplt != 0) & (yplt != MASK_VALUE)
        xplt_, yplt_ = xplt[hm_mask], yplt[hm_mask]
        curve = plot_widget.plot(
            xplt_, yplt_, 
            pen=pg.mkPen(color=color, width=2.5),
            symbol='o', symbolSize=7,
            symbolBrush=color, symbolPen='w',
            name=label
        )
        curves.append(curve)
    # 图例字体
    legend_label_style = {'color': '#333333', 'size': '11px', 'bold': True}
    for item in legend.items:
        item[1].setText(item[1].text, **legend_label_style)
    
    # ========== 6. 标签和标题 ==========
    # 轴标签（带单位，斜体表示物理量）
    plot_widget.setLabel('bottom', 'Time', units='s', **{
        'color': '#000000', 'font-size': '16px', 'font-weight': 'regular', 'font-family': 'Times New Roman'
    })
    plot_widget.setLabel('left', 'dB/dt', units='nT/s', **{
        'color': '#000000', 'font-size': '16px', 'font-weight': 'regular', 'font-family':  'Times New Roman'
    })
    # 禁止自动切换单位
    axis_bottom = plot_widget.getAxis('bottom')
    axis_left = plot_widget.getAxis('left')
    axis_bottom.enableAutoSIPrefix(False)
    axis_left.enableAutoSIPrefix(False)
    axis_bottom.setTickSpacing(major=10, minor=1)  # 每10个单位一个主刻度
    # 标题（简洁，无衬线字体）
    plot_widget.setTitle(title, color='#000000', size='13px', bold=True)
    
    # ========== 7. 对数坐标设置 ==========
    plot_widget.setLogMode(x=True, y=True)
    plot_widget.enableAutoRange()  # 自动调整，对数安全
    
    # 禁用自动缩放按钮（保持专业外观）
    # plot_widget.hideButtons()
    # 启用鼠标交互但限制范围（防止缩放到无意义区域）
    plot_widget.setMouseEnabled(x=True, y=True)


def dataSmooth(terine, xCoord, thickness, datas):
    """
    对数据进行地形平滑
    terine: 地形高程数组 shape (n,)
    xCoord: 测线X坐标数组 shape (n,)
    thickness: 模型层厚数组 shape (m-1,), 最后一层为无限厚度，所以没有
    datas: 数据数组 shape (n, m)
    """
    # 将每层分成两层，厚度为原来的一半
    appedded_thickness = np.r_[thickness, thickness[-1]] #取最后一层厚度为倒数第二层
    half_thickness = appedded_thickness / 2.0
    # 拼接两个厚度数组
    new_thickness = np.empty((len(half_thickness)*2,))
    new_thickness[::2] = half_thickness
    new_thickness[1::2] = half_thickness
    #数据量也需要翻倍, Z方向上插值
    datas_doubleZ = np.empty((datas.shape[0], datas.shape[1]*2))
    datas_doubleZ[:,1::2] = datas
    datas_doubleZ[:,0] = datas[:,0] #第一列不变
    #插值平滑一下
    datas_doubleZ[:,2::2] = (datas[:,1:] + datas[:,:-1]) / 2.0

    #将数据变成 biggerGrid(n+1， m+1),提升绘图是准确性
    plt_x = np.zeros(datas_doubleZ.shape)
    plt_y = np.zeros(datas_doubleZ.shape)

    plt_y[:,0] = terine #从地形开始一层一层往下复制坐标
    for idThick in range(1, len(new_thickness)):
        plt_y[:,idThick] = plt_y[:,idThick-1] - new_thickness[idThick-1]

    big_gridx = np.zeros((plt_x.shape[0]+1, plt_x.shape[1]+1))
    big_gridy = np.zeros((plt_x.shape[0]+1, plt_x.shape[1]+1))
    big_gridx[0,: ] = xCoord[0]-0.5*(xCoord[1]-xCoord[0])
    big_gridx[-1,: ] = xCoord[-1]+0.5*(xCoord[-1]-xCoord[-2])
    for idPt in range(len(xCoord)-1):
        big_gridx[idPt+1,:] = xCoord[idPt]+0.5*(xCoord[idPt+1]-xCoord[idPt])
    big_gridy[1:-1, 0] = 0.5*terine[1:]+0.5*terine[:-1]
    big_gridy[0,    0] = terine[0] + 0.5*(terine[1]-terine[0])
    big_gridy[-1,   0] = terine[-1]- 0.5*(terine[-1]-terine[-2])
    for idDep in range(len(new_thickness)):
        big_gridy[:,idDep+1] = big_gridy[:,idDep] - new_thickness[idDep]

    return big_gridx, big_gridy, datas_doubleZ

import numpy as np
import pyqtgraph as pg
from matplotlib import cm
from scipy.ndimage import gaussian_filter

def plot_sci_mods(win,loc_2d, thicknesses, mod_headers, x_header, terrines, pdFrame):
    """
    在 pyqtgraph GraphicsLayoutWidget 中绘制带地形的模型参数二维图。
    loc_2d: 二维测点的位置
    thicknesses: 模型层厚数组 shape (m-1,), 最后一层为无限厚度，所以没有
    """
    # 提取数据
    xCoords = pdFrame[x_header].values
    terine = pdFrame[terrines].values
    rhosValues = pdFrame[mod_headers].values  # (n_pts, n_layers)
    # 调用地形平滑与网格加密（假设已定义 dataSmooth）
    big_gridx, big_gridy, rhos_smooth = dataSmooth(terine, xCoords, thicknesses[:-1], rhosValues)
    smoothed_data = gaussian_filter(rhos_smooth, sigma=2)
    log_rho = np.log10(smoothed_data)    # 取对数用于颜色映射 (0-3.5 对应 1-3000 欧姆米)
    log_rho = np.clip(log_rho, 0, 3.5)  # 限制范围防止超出色标
    big_gridx_shift = big_gridx - np.min(big_gridx) # 使 x 坐标从 0 开始
    rec_x = np.r_[loc_2d[0] ]- np.min(big_gridx)
    rec_y = np.r_[loc_2d[1] ]

    antialiasing = False
    cmap         = pg.colormap.get('turbo')
    levels       = (0,3.5) # Will be overwritten unless enableAutoLevels is set to False
    edgecolors   = None
    edgecolors = {'color':'gray', 'width':1} # May be uncommented to see edgecolor effect    

    # 假设 win 是一个 GraphicsLayoutWidget
    win.clear()
    label_bottom = pg.LabelItem("水平距离 (m)", size="12pt")
    label_left = pg.LabelItem("高程 (m)", size="12pt", angle=270)
    win.addItem(label_bottom, row=1, col=1)  # 放在 plot 下方 1行1列
    win.addItem(label_left, row=0, col=0)  # 放在 plot 左侧 0行0列

    plot_item = win.addPlot(0,1,1,1, title="电阻率剖面", enableMenu=False) # 0行1列

    #设置到第一个画幅
    img_item = pg.PColorMeshItem(edgecolors=edgecolors, antialiasing=antialiasing, colorMap=cmap, levels=levels, enableAutoLevels=False)

    rec_loc= pg.ScatterPlotItem(x=rec_x, y=rec_y, symbol='t',  # 三角形
            size=12,brush=pg.mkBrush('red'),pen=pg.mkPen('black', width=2),
            anchor=(0.5, 0),
            # 旋转180度变成倒三角
            rotation=180)
    rec_label = pg.TextItem(text="测点", color='black', anchor=(0.5, 1.05))
    rec_label.setPos(rec_x[0], rec_y[0])
    plot_item.addItem(rec_label)
    
    plot_item.addItem(img_item)
    plot_item.addItem(rec_loc)
    img_item.setData(big_gridx_shift, big_gridy, log_rho)
    # 如果你想设置其他比例，比如 Y 轴单位长度是 X 轴的 2 倍（Y 方向拉长）
    plot_item.setAspectLocked(lock=True, ratio=0.5)  # ratio = dx/dy
    plot_item.setMouseEnabled( x=True, y=True)
    # plot_item.disableAutoRange() 
    # plot_item.hideButtons()
    plot_item.setRange(xRange=(big_gridx.min(), big_gridx.max()), 
                 yRange=(big_gridy.min()-20, big_gridy.max() + 20), padding=0)
    plot_item.showAxes(True, showValues=(True, False, False, True) )
    plot_item.showGrid(x=True, y=True, alpha=0.3)
    plot_item.autoRange()

    # 添加颜色条到第二个画幅
    colorbar_item = ColorBarItem(values=(0, 3.5), colorMap='turbo', label="电阻率( lg(Ω⋅m) )", interactive=True,)
    # colorbar_item.setImageItem(img_item, insert_in=win)
    colorbar_item.setImageItem( [img_item] )
    win.addItem(colorbar_item, 0,2,1,1)


if __name__ == "__main__":
    # ========== 使用示例（放在你的 show_time_series_window 中） ==========
    def show_time_series_window(self, point_index, x, y, z):
        """弹出窗口显示该测点的时间序列 - SCI风格"""
        time_series = self.current_view_data_obj.get_time_series(point_index)
        if time_series is None:
            QMessageBox.warning(self, "无数据", "该测点没有时间序列数据")
            return
        
        (hm_times, hm_datas), (lm_times, lm_datas) = time_series
        
        dialog = QDialog(self)
        dialog.setWindowTitle(f"测点 #{point_index} 时间序列")
        dialog.resize(700, 500)  # 论文插图常用比例（3.5:2.5英寸 @ 200dpi）
        
        layout = QVBoxLayout(dialog)
        
        # 信息标签（简洁，使用等宽字体显示数值）
        info_text = f"<code>Point:</code> {point_index} | <code>X:</code> {x:.1f} m | <code>Y:</code> {y:.1f} m | <code>Z:</code> {z:.1f} m"
        info_label = QLabel(info_text)
        info_label.setStyleSheet("font-family: Consolas, Monaco, monospace; font-size: 10pt; color: #555;")
        layout.addWidget(info_label)
        
        # 绘图
        plot = pg.PlotWidget()
        plot_sci_style(plot, hm_times, hm_datas, lm_times, lm_datas, point_index)
        layout.addWidget(plot)
        
        # 导出按钮（方便保存为论文插图）
        btn_layout = QHBoxLayout()
        export_btn = QPushButton("📷 导出图片 (300dpi)")
        export_btn.clicked.connect(lambda: export_plot(plot, f"point_{point_index}"))
        btn_layout.addWidget(export_btn)
        btn_layout.addStretch()
        
        close_btn = QPushButton("关闭")
        close_btn.clicked.connect(dialog.close)
        btn_layout.addWidget(close_btn)
        
        layout.addLayout(btn_layout)
        dialog.exec()


    def export_plot(plot_widget, filename):
        """导出高分辨率图片（用于论文）"""
        from PyQt6.QtGui import QImage, QPainter, QColor
        
        # 创建高分辨率图片（300dpi，宽度7英寸 = 2100像素）
        img = QImage(2100, 1500, QImage.Format.Format_ARGB32)
        img.fill(QColor(255, 255, 255))  # 白底
        
        painter = QPainter(img)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        
        # 渲染控件到图片
        plot_widget.render(painter)
        painter.end()
        
        # 保存
        filepath = f"{filename}.png"
        img.save(filepath, quality=95)
        QMessageBox.information(None, "导出成功", f"已保存: {filepath}\n尺寸: 2100×1500 px (300dpi, 7×5 inch)")