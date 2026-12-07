import numpy as np
import pandas as pd
from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QWidget,
    QTabWidget, QLabel, QPushButton, QTableWidget,
    QTableWidgetItem, QFormLayout, QSplitter
)
from PyQt6.QtCore import Qt
import pyqtgraph as pg


class PointDetailDialog(QDialog):
    """测点详情 - 简洁三页签设计"""
    
    def __init__(self, title="测点详情", parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(800, 600)
        
        self.setup_ui()
    
    def setup_ui(self):
        layout = QVBoxLayout(self)
        
        # 页签控件
        self.tabs = QTabWidget()
        
        # 三页
        self.tab_data = self._create_data_tab()
        self.tab_model = self._create_model_tab()
        self.tab_info = self._create_info_tab()
        
        self.tabs.addTab(self.tab_data, "数据对比")
        self.tabs.addTab(self.tab_model, "一维模型")
        self.tabs.addTab(self.tab_info, "测点信息")
        
        layout.addWidget(self.tabs)
        
        # 底部按钮
        btn_layout = QHBoxLayout()
        btn_layout.addStretch()
        btn_layout.addWidget(QPushButton("导出", clicked=self.export))
        btn_layout.addWidget(QPushButton("关闭", clicked=self.close))
        layout.addLayout(btn_layout)
    
    # ========== 第1页：数据对比（支持多组曲线） ==========
    def _create_data_tab(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        # PyQtGraph 绘图区
        self.data_plot = pg.PlotWidget()
        self.data_plot.setBackground('w')
        self.data_plot.setLogMode(x=True, y=True)  # 双对数
        self.data_plot.showGrid(x=True, y=True, alpha=0.3)
        self.data_plot.setLabel('bottom', 'Time', units='s')
        self.data_plot.setLabel('left', 'Response')
        
        layout.addWidget(self.data_plot)
        
        # 图例说明区（动态生成）
        self.legend_layout = QHBoxLayout()
        self.legend_layout.addStretch()
        layout.addLayout(self.legend_layout)
        
        return widget
    
    def update_data_curves(self, x_list, y_list, labels, colors=None):
        """
        更新数据对比图
        Args:
            x_list: [xArr1, xArr2, ...]  多个x数组
            y_list: [yArr1, yArr2, ...]  多个y数组  
            labels: ['obs_HM', 'obs_LM', 'pred_HM', ...]  对应标签
            colors: 可选，自定义颜色列表
        """
        self.data_plot.clear()
        
        if not colors:
            colors = ['#D62728', '#1F77B4', '#2CA02C', '#FF7F0E', '#9467BD']
        
        # 清空旧图例
        while self.legend_layout.count():
            item = self.legend_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        
        # 绘制每组数据
        for i, (x, y, label) in enumerate(zip(x_list, y_list, labels)):
            color = colors[i % len(colors)]
            
            # 判断是观测点（散点）还是重建曲线（线）
            if 'obs' in label.lower() or 'meas' in label.lower():
                # 观测数据用散点
                self.data_plot.plot(x, y, pen=None, symbol='o', 
                                   symbolSize=5, symbolBrush=color, name=label)
            else:
                # 重建数据用线
                pen = pg.mkPen(color=color, width=2, 
                              style=pg.QtCore.Qt.PenStyle.SolidLine)
                self.data_plot.plot(x, y, pen=pen, name=label)
            
            # 添加图例项
            legend_label = QLabel(f'<span style="color:{color};">●</span> {label}')
            self.legend_layout.insertWidget(self.legend_layout.count()-1, legend_label)
    
    # ========== 第2页：一维层状模型 ==========
    def _create_model_tab(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        # 模型绘图
        self.model_plot = pg.PlotWidget()
        self.model_plot.setBackground('w')
        self.model_plot.setLabel('bottom', 'Resistivity', units='Ω·m')
        self.model_plot.setLabel('left', 'Depth', units='m')
        self.model_plot.invertY(True)  # 深度向下
        
        layout.addWidget(self.model_plot)
        
        # 模型统计信息
        self.model_stats = QLabel("")
        layout.addWidget(self.model_stats)
        
        return widget
    
    def update_model(self, z_arr, param_arr, param_name='Resistivity'):
        """
        更新层状模型图
        Args:
            z_arr: 深度数组（层界面深度，如 [0, 5, 15, 35, ...]）
            param_arr: 参数数组（每层一个值，如 [100, 200, 500, ...]）
            param_name: 参数名称（显示在x轴标签）
        """
        self.model_plot.clear()
        self.model_plot.setLabel('bottom', param_name, units='Ω·m' if '电阻' in param_name else '')
        
        # 构建阶梯图数据（层状模型）
        # z_arr: [z0, z1, z2, ... zn]  n个界面
        # param_arr: [p0, p1, ... p(n-1)]  n-1层
        x_plot = []
        z_plot = []
        
        for i, param in enumerate(param_arr):
            # 每层参数对应两个深度点（顶部和底部）
            x_plot.extend([param, param])
            z_plot.extend([z_arr[i], z_arr[i+1]])
        
        # 绘制阶梯线
        pen = pg.mkPen('#2196F3', width=2)
        self.model_plot.plot(x_plot, z_plot, pen=pen)
        
        # 填充区域（可选）
        fill = pg.FillBetweenItem(
            pg.PlotDataItem(x_plot, z_plot),
            pg.PlotDataItem([0]*len(z_plot), z_plot),
            brush=pg.mkBrush('#2196F3', alpha=30)
        )
        self.model_plot.addItem(fill)
        
        # 设置对数坐标（如果参数范围大）
        if max(param_arr) / min(param_arr) > 100:
            self.model_plot.setLogMode(x=True, y=False)
        
        # 更新统计
        avg_val = np.mean(param_arr)
        self.model_stats.setText(f"层数: {len(param_arr)} | 平均{param_name}: {avg_val:.2f}")
    
    # ========== 第3页：测点信息（表格形式） ==========
    def _create_info_tab(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        # 坐标信息（突出显示）
        coord_group = QWidget()
        coord_layout = QHBoxLayout(coord_group)
        self.coord_labels = {
            'X': QLabel("X: --"),
            'Y': QLabel("Y: --"),
            'Z': QLabel("Z: --")
        }
        for label in self.coord_labels.values():
            label.setStyleSheet("font-weight: bold; font-size: 12px;")
            coord_layout.addWidget(label)
        coord_layout.addStretch()
        layout.addWidget(coord_group)
        
        # 详细信息表格
        self.info_table = QTableWidget()
        self.info_table.setColumnCount(2)
        self.info_table.setHorizontalHeaderLabels(["属性", "数值"])
        self.info_table.horizontalHeader().setStretchLastSection(True)
        self.info_table.verticalHeader().setVisible(False)
        
        layout.addWidget(self.info_table)
        
        return widget
    
    def update_info(self, columns, data_row):
        """
        更新测点信息
        Args:
            columns: 列名列表 ['X', 'Y', 'Z', 'RMS', 'Iteration', ...]
            data_row: 对应的数据值 [123.4, 567.8, 30.2, 0.05, 12, ...]
        """
        # 更新坐标显示（如果存在XYZ）
        for key in ['X', 'Y', 'Z', 'x', 'y', 'z']:
            if key in columns:
                idx = columns.index(key)
                val = data_row[idx]
                label_key = key.upper()
                if label_key in self.coord_labels:
                    self.coord_labels[label_key].setText(f"{label_key}: {val:.2f}")
        
        # 填充表格（排除已在顶部显示的坐标）
        skip_cols = ['X', 'Y', 'Z', 'x', 'y', 'z', 'Index', 'index']
        display_items = [(c, v) for c, v in zip(columns, data_row) 
                        if c not in skip_cols]
        
        self.info_table.setRowCount(len(display_items))
        
        for i, (col, val) in enumerate(display_items):
            # 属性名
            item_name = QTableWidgetItem(str(col))
            item_name.setFlags(item_name.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.info_table.setItem(i, 0, item_name)
            
            # 数值（格式化）
            if isinstance(val, float):
                val_str = f"{val:.6f}" if abs(val) < 0.001 else f"{val:.3f}"
            else:
                val_str = str(val)
            
            item_val = QTableWidgetItem(val_str)
            item_val.setFlags(item_val.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.info_table.setItem(i, 1, item_val)
    
    # ========== 导出功能 ==========
    def export(self):
        """导出当前测点全部数据"""
        # 实现导出逻辑
        pass


# ========== 使用示例 ==========
if __name__ == "__main__":
    from PyQt6.QtWidgets import QApplication
    import sys
    
    app = QApplication(sys.argv)
    
    # 创建对话框
    dialog = PointDetailDialog(title="测点 #123 详情")
    
    # 第1页：多组数据（HM观测、LM观测、HM重建、LM重建）
    dialog.update_data_curves(
        x_list=[
            np.logspace(-4, -2, 20),  # HM时间
            np.logspace(-5, -3, 20),  # LM时间  
            np.logspace(-4, -2, 50),  # HM重建（更密）
            np.logspace(-5, -3, 50)   # LM重建
        ],
        y_list=[
            np.random.rand(20) * 100,      # obs HM
            np.random.rand(20) * 50,       # obs LM
            np.random.rand(50) * 95,       # pred HM
            np.random.rand(50) * 48        # pred LM
        ],
        labels=['obs_HM', 'obs_LM', 'recon_HM', 'recon_LM'],
        colors=['#D62728', '#FF7F0E', '#1F77B4', '#2CA02C']
    )
    
    # 第2页：层状模型（深度界面 + 各层电阻率）
    dialog.update_model(
        z_arr=[0, 5, 15, 35, 75, 150],           # 6个界面 = 5层
        param_arr=[100, 250, 500, 200, 1000],    # 5层电阻率
        param_name='Resistivity'
    )
    
    # 第3页：测点信息
    dialog.update_info(
        columns=['Index', 'X', 'Y', 'Z', 'RMS', 'Iterations', 'Final_Lambda'],
        data_row=[123, 100.5, 200.3, 30.2, 0.085, 12, 0.001]
    )
    
    dialog.exec()