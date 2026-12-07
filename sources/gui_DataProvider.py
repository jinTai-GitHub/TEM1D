from abc import ABC, abstractmethod
from typing import List, Tuple, Optional, Any
import pandas as pd
import numpy as np
from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QWidget,
    QTabWidget, QLabel, QPushButton, QTableWidget,
    QTableWidgetItem,QSpinBox
)
from PyQt6.QtCore import Qt
import pyqtgraph as pg
import gui_figures

class DataProvider(ABC):
    """数据提供者接口 - 必须实现以下方法"""
    
    @abstractmethod
    def get_current(self) -> dict:
        """
        获取当前测点的完整数据
        Returns: {
            'point_id': int/str,
            'coords': (x, y, z),
            'curves': {
                'x_list': [[...], [...]],  # 多组x
                'y_list': [[...], [...]],  # 多组y
                'labels': ['obs_HM', 'recon_HM', ...],
                'colors': [...]  # 可选
            },
            'model': {
                'z_arr': [...],      # 深度界面
                'param_arr': [...],  # 参数值
                'param_name': 'Resistivity'
            },
            'info': {
                'columns': [...],    # 列名
                'data_row': [...]    # 对应数值
            }
        }
        """
        pass
    
    @abstractmethod
    def next(self, n: int = 1) -> bool:
        """向后移动n个测点，返回是否成功"""
        pass
    
    @abstractmethod
    def prev(self, n: int = 1) -> bool:
        """向前移动n个测点，返回是否成功"""
        pass
    
    @abstractmethod
    def has_next(self) -> bool:
        """检查是否还有下一个"""
        pass
    
    @abstractmethod
    def has_prev(self) -> bool:
        """检查是否还有上一个"""
        pass
    
    @abstractmethod
    def get_position(self) -> Tuple[int, int]:
        """返回(当前索引, 总数)"""
        pass
    
    @abstractmethod
    def jump_to(self, index: int) -> bool:
        """跳转到指定索引"""
        pass


class DataFrameProvider(DataProvider):
    """基于pandas DataFrame的数据提供者"""
    
    def __init__(self, df: pd.DataFrame,
                 current_idx: int = 0, 
                 curves_extractor=None, 
                 model_extractor=None,
                 info_extractor=None):
        """
        Args:
            df: 包含所有测点数据的DataFrame
            curves_extractor: 函数，从一行数据中提取曲线数据
            model_extractor: 函数，从一行数据中提取模型数据
            info_extractor: 函数，从一行数据中提取信息数据
        """
        self.df = df
        self.current_idx = current_idx
        self.curves_extractor = curves_extractor or self._default_curves
        self.model_extractor = model_extractor or self._default_model
        self.info_extractor = info_extractor or self._default_info
    
    def _default_curves(self, row):
        """默认曲线提取：假设列名包含时间序列数据"""
        # 示例：提取所有包含'time'或'data'的列作为曲线
        x_cols = [c for c in row.index if 'time' in str(c).lower()]
        y_cols = [c for c in row.index if 'data' in str(c).lower() or 'bz' in str(c).lower()]
        
        return {
            'x_list': [[float(row[c])] for c in x_cols],  # 简化示例
            'y_list': [[float(row[c])] for c in y_cols],
            'labels': y_cols,
            'colors': None
        }
    
    def _default_model(self, row):
        """默认模型提取"""
        return {
            'z_arr': [0, 10, 20, 30],
            'param_arr': [100, 200, 300],
            'param_name': 'Resistivity'
        }
    
    def _default_info(self, row):
        """默认信息提取"""
        return {
            'columns': list(row.index),
            'data_row': list(row.values)
        }
    
    def get_current(self) -> dict:
        if self.current_idx >= len(self.df):
            return None        
        return {
            'point_id': self.current_idx,
            'curves': self.curves_extractor(self.current_idx),
            'model': self.model_extractor(self.current_idx),
            'info': self.info_extractor(self.current_idx)
        }
    
    def next(self, n: int = 1) -> bool:
        if self.current_idx + n < len(self.df):
            self.current_idx += n
            return True
        return False
    
    def prev(self, n: int = 1) -> bool:
        if self.current_idx - n >= 0:
            self.current_idx -= n
            return True
        return False
    
    def has_next(self) -> bool:
        return self.current_idx < len(self.df) - 1
    
    def has_prev(self) -> bool:
        return self.current_idx > 0
    
    def get_position(self) -> Tuple[int, int]:
        return (self.current_idx, len(self.df))
    
    def jump_to(self, index: int) -> bool:
        if 0 <= index < len(self.df):
            self.current_idx = index
            return True
        return False
    
    def get_data(self):
        return self.df

class PointDetailDialog(QDialog):
    """测点详情窗口 - 使用数据提供者模式"""
    
    def __init__(self, data_provider: DataProvider, title="测点详情", parent=None):
        super().__init__(parent)
        self.provider = data_provider
        self.setWindowTitle(title)
        self.resize(900, 700)
        self.setup_ui()
        self.refresh_display()
    
    def setup_ui(self):
        layout = QVBoxLayout(self)
        
        # === 顶部导航栏 ===
        nav_layout = QHBoxLayout()
        
        self.prev_btn = QPushButton("◀ 上一个")
        self.next_btn = QPushButton("下一个 ▶")
        self.pos_label = QLabel("1 / 100")
        
        # 跳转输入
        self.jump_spin = QSpinBox()
        self.jump_spin.setMinimum(1)
        self.jump_spin.setMaximum(99999)
        self.jump_btn = QPushButton("跳转")
        
        nav_layout.addWidget(self.prev_btn)
        nav_layout.addWidget(self.pos_label)
        nav_layout.addWidget(self.next_btn)
        nav_layout.addSpacing(20)
        nav_layout.addWidget(QLabel("跳转到:"))
        nav_layout.addWidget(self.jump_spin)
        nav_layout.addWidget(self.jump_btn)
        nav_layout.addStretch()
        
        layout.addLayout(nav_layout)
        
        # === 页签 ===
        self.tabs = QTabWidget()
        self.tab_data = self._create_data_tab()
        self.tab_model = self._create_mod2d_tab()
        self.tab_info = self._create_info_tab()
        
        self.tabs.addTab(self.tab_data, "📊 数据对比")
        self.tabs.addTab(self.tab_model, "📐 反演模型")
        self.tabs.addTab(self.tab_info, "📋 测点信息")
        
        layout.addWidget(self.tabs, stretch=1)
        
        # === 连接信号 ===
        self.prev_btn.clicked.connect(self.go_prev)
        self.next_btn.clicked.connect(self.go_next)
        self.jump_btn.clicked.connect(self.go_jump)
        
        # 键盘快捷键
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
    
    def keyPressEvent(self, event):
        """键盘导航"""
        if event.key() == Qt.Key.Key_Left:
            self.go_prev()
        elif event.key() == Qt.Key.Key_Right:
            self.go_next()
        elif event.key() == Qt.Key.Key_Escape:
            self.close()
        else:
            super().keyPressEvent(event)
    
    # === 导航功能 ===
    def go_prev(self):
        if self.provider.prev(1):
            self.refresh_display()
        else:
            # 可选：提示已经是第一个
            pass
    
    def go_next(self):
        if self.provider.next(1):
            self.refresh_display()
        else:
            # 可选：提示已经是最后一个
            pass
    
    def go_jump(self):
        target = self.jump_spin.value() - 1  # 转为0-based索引
        if self.provider.jump_to(target):
            self.refresh_display()
    
    def refresh_display(self):
        """刷新所有显示"""
        data = self.provider.get_current()
        if not data:
            return
        
        # 更新窗口标题
        self.setWindowTitle(f"测点 #{data['point_id']} 详情")
        
        # 更新导航按钮状态
        self.prev_btn.setEnabled(self.provider.has_prev())
        self.next_btn.setEnabled(self.provider.has_next())
        
        # 更新位置标签
        current, total = self.provider.get_position()
        self.pos_label.setText(f"{current + 1} / {total}")
        self.jump_spin.setValue(current + 1)
        self.jump_spin.setMaximum(total)
        
        # 更新三页数据
        self._update_data_tab(data['curves'])
        self._update_mod2d_tab(data['model'])
        self._update_info_tab(data['info'])
    
    # === 第1页：数据对比 ===
    def _create_data_tab(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        self.data_plot = pg.PlotWidget()
        self.data_plot.setBackground('w')
        self.data_plot.setLogMode(x=True, y=True)
        self.data_plot.showGrid(x=True, y=True, alpha=0.3)
        self.data_plot.setLabel('bottom', 'Time', units='s')
        self.data_plot.setLabel('left', 'Response')
        
        layout.addWidget(self.data_plot)
        
        self.legend_layout = QHBoxLayout()
        self.legend_layout.addStretch()
        layout.addLayout(self.legend_layout)
        
        return widget
    
    def _update_data_tab(self, curves_data: dict):
        """更新曲线"""
        self.data_plot.clear()
        # 清除旧图例
        while self.legend_layout.count():
            item = self.legend_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        x_list = curves_data['x_list']
        y_list = curves_data['y_list']
        labels = curves_data['labels']
        colors = curves_data.get('colors', ['#D62728', '#1F77B4', '#2CA02C', '#FF7F0E'])
        gui_figures.plot_sci_arrs(self.data_plot,
                            xArrs=x_list, 
                            yArrs=y_list,
                            labels=labels,
                            colors=colors,
                            title = f"测点 #{self.provider.get_current()['point_id']} 瞬变电磁响应",
                        )
    
    # === 第2页：层状模型 ===
    def _create_model_tab(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        self.model_plot = pg.PlotWidget()
        self.model_plot.setBackground('w')
        self.model_plot.setLabel('bottom', 'Parameter')
        self.model_plot.setLabel('left', 'Depth', units='m')
        self.model_plot.invertY(True)
        
        layout.addWidget(self.model_plot)
        
        self.model_stats = QLabel("")
        layout.addWidget(self.model_stats)
        
        return widget
    
    def _update_model_tab(self, model_data: dict):
        """更新模型"""
        self.model_plot.clear()
        
        z_arr = model_data['z_arr']
        param_arr = model_data['param_arr']
        param_name = model_data.get('param_name', 'Value')
        
        # 构建阶梯图
        z_arr = np.r_[z_arr, z_arr[-1]]
        x_plot = []
        z_plot = []
        for i, param in enumerate(param_arr):
            x_plot.extend([param, param])
            z_plot.extend([z_arr[i], z_arr[i+1]])
        
        pen = pg.mkPen("#27282A", width=4)
        self.model_plot.plot(x_plot, z_plot, pen=pen)
            
        # 对数坐标（如果范围大）
        if max(param_arr) / min(param_arr) > 100:
            self.model_plot.setLogMode(x=True, y=False)
        
        self.model_plot.setLabel('bottom', param_name)
        self.model_stats.setText(f"层数: {len(param_arr)}")
    

    def _create_mod2d_tab(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(0, 0, 0, 0)  # 去除边距，最大化绘图区域
        # 使用 GraphicsLayoutWidget 替代 PlotWidget
        self.graphics_layout = pg.GraphicsLayoutWidget()
        self.graphics_layout.setBackground('w')  # 白色背景

        # 添加 PlotItem（相当于原来的 PlotWidget 的核心部分）
        self.model_plot = self.graphics_layout
        # 预留位置给颜色条（第0行第1列），先不创建，等绘图时再添加
        self.colorbar_item = None  # 稍后创建
        layout.addWidget(self.graphics_layout)
        # 底部状态栏
        self.model_stats = QLabel("")
        layout.addWidget(self.model_stats)
        return widget


    def _update_mod2d_tab(self, model_data: dict):
        self.model_plot.clear()
        pdFrame = self.provider.get_data()
        columns = pdFrame.columns
        mod_columns = [col for col in columns if 'mod_' in col]
        thicknesses_str = [col.split(',')[1] for col in mod_columns]
        thicknesses = [float(t.split('(')[1].split(')')[0]) for t in thicknesses_str]
        thicknesses = np.r_[thicknesses]
        x_header = 'utmy,(m)'
        galts = pdFrame['galt,(m)'].values
        ralts = pdFrame['Ralt,(m)'].values
        distance_airplane_to_coils = 36
        terrines = galts - ralts - distance_airplane_to_coils
        terrines_header = 'terrines'
        terrines_pd = pd.DataFrame({terrines_header: terrines})
        concat_DataFrame = pd.concat([pdFrame, terrines_pd], axis=1)

        index = self.provider.get_current()['point_id']
        rec_x = pdFrame[x_header].values[index]
        rec_z = galts[index]
        loc_2d = np.array([rec_x, rec_z])

        pcmi = gui_figures.plot_sci_mods(self.model_plot, loc_2d, thicknesses, 
                                         mod_columns, x_header, terrines_header, concat_DataFrame)
    # === 第3页：测点信息 ===
    def _create_info_tab(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        # 坐标显示
        coord_layout = QHBoxLayout()
        self.coord_x = QLabel("X: --")
        self.coord_y = QLabel("Y: --")
        self.coord_z = QLabel("Z: --")
        for lbl in [self.coord_x, self.coord_y, self.coord_z]:
            lbl.setStyleSheet("font-weight: bold; font-size: 12px;")
            coord_layout.addWidget(lbl)
        coord_layout.addStretch()
        layout.addLayout(coord_layout)
        
        # 信息表格
        self.info_table = QTableWidget()
        self.info_table.setColumnCount(2)
        self.info_table.setHorizontalHeaderLabels(["属性", "数值"])
        self.info_table.horizontalHeader().setStretchLastSection(True)
        self.info_table.verticalHeader().setVisible(False)
        
        layout.addWidget(self.info_table)
        return widget
    
    def _update_info_tab(self, info_data: dict):
        """更新信息"""

        # 更新表格
        columns = info_data['columns']
        data_row = info_data['data_row']
        
        # 过滤坐标列
        skip = {''}
        items = [(c, v) for c, v in zip(columns, data_row) if c not in skip]
        
        self.info_table.setRowCount(len(items))
        for i, (col, val) in enumerate(items):
            item_name = QTableWidgetItem(str(col))
            item_name.setFlags(item_name.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.info_table.setItem(i, 0, item_name)
            
            if isinstance(val, float):
                val_str = f"{val:.6f}" if abs(val) < 0.001 else f"{val:.3f}"
            else:
                val_str = str(val)
            
            item_val = QTableWidgetItem(val_str)
            item_val.setFlags(item_val.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.info_table.setItem(i, 1, item_val)
    
    def export(self):
        """导出当前测点"""
        pass

if __name__ == '__main__':
    pass