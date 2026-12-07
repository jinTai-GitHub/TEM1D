import sys,os
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QSplitter,
    QTreeView, QPushButton, QVBoxLayout, 
    QWidget, QFileDialog, QLabel, QHBoxLayout, QDialog,
    QListWidget, QListWidgetItem,QMessageBox, QInputDialog, QStackedWidget
)
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFileSystemModel, QAction
import pyqtgraph as pg
from pyqtgraph.graphicsItems.GradientEditorItem import GradientEditorItem
import numpy as np
import pandas as pd
import matplotlib
import json
import shutil# 复制文件
#import my libs
from gui_utls import z_to_color
from gui_exceptions import *
from gui_workspace import *
from gui_figures import *
import gui_addDialog
import gui_inversion_dialog,gui_inversion_manager
import gui_PointDetailDialog
import gui_DataProvider, gui_mapWidget, gui_modules
class MainWindow(QMainWindow):
    MODULES_DIR = os.path.join(os.path.dirname(__file__), 'modules')
    def __init__(self, root_path=os.path.join(os.path.dirname(__file__), 'workspace')):
        self.root_path = root_path #获取当前脚本所在,工区根目录
        super().__init__()
        self.setWindowTitle("ATEM-GUI") # 设置窗口标题
        self.resize(1200, 800) # 设置窗口大小
        # ... 其他初始化 ...
        self.module_manager = gui_inversion_manager.InversionManager(self.MODULES_DIR)
        self.create_menu_bar() # 创建菜单栏
        # 当前加载的数据
        self.current_data = None
        self.workspace = None
        self.setup_ui()
        
        # 检查工区文件夹是否存在, 存在则直接加载工区
        if not os.path.exists(self.root_path):
            os.makedirs(self.root_path)
        else:
            print(f"检测到输入工区根目录(root_path): {self.root_path}, 开始加载工区..")
            self.open_workspace_by_path(self.root_path)

    def create_menu_bar(self):
        """创建菜单栏"""
        # 创建菜单栏
        menu_bar = self.menuBar()
        # 创建菜单项
        file_menu = menu_bar.addMenu("文件(&F)")
        
        # ========== 打开工区 ==========
        open_action = QAction("打开工区(&O)...", self)
        open_action.setShortcut("Ctrl+O")
        open_action.triggered.connect(self.open_workspace)
        file_menu.addAction(open_action)
        # ========== 创建工区 ==========
        create_action = QAction("创建工区(&N)...", self)
        create_action.triggered.connect(self.create_workspace)
        file_menu.addAction(create_action)

        # ========== 添加原始数据到工区 ==========
        add_raw_data_action = QAction("添加原始数据(&R)...", self)
        add_raw_data_action.triggered.connect(self.add_data_to_workspace)
        file_menu.addAction(add_raw_data_action)

        # ========== 退出 ==========
        file_menu.addSeparator()
        exit_action = QAction("退出(&Q)", self)
        exit_action.setShortcut("Ctrl+Q")
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)

        # 创建数据处理菜单栏目
        data_menu = menu_bar.addMenu("数据处理(&D)")

        # 创建菜单项
        self.create_data_menu(data_menu)

        # 创建数据处理菜单栏目
        data_menu = menu_bar.addMenu("反演(&I)")
        # 创建菜单项
        self.create_data_menu(data_menu)

    def create_data_menu(self, menu):
        """创建数据处理菜单栏目"""
        run_action = QAction("运行数据处理模块(&R)...", self)
        run_action.setShortcut("Ctrl+R")
        run_action.triggered.connect(self.open_inversion_dialog)
        menu.addAction(run_action)

        # 遍历模块并创建菜单
        modules = self.module_manager.get_module_list()
        for (module_id, module_name, description) in modules:
            # 创建菜单项
            action = QAction(module_name, self)
            action.triggered.connect(lambda: self.open_inversion_dialog(module_id))
            menu.addAction(action)

    def open_inversion_dialog(self, module_id=None):
        """打开反演对话框"""
        if not self.workspace:
            QMessageBox.warning(self, "错误", "请先打开工区")
            return
        dialog = gui_inversion_dialog.InversionDialog(self.workspace, self.module_manager, self)
        dialog.run_finished.connect(self.on_inversion_finished)
        dialog.exec()
        # 更新GUI显示
        self.update_file_list(self.workspace.get_file_list())

    def on_inversion_finished(self, success, message):
        """数据处理完成后的处理"""
        if success:
            # 刷新文件列表（显示新结果）
            self.update_file_list(self.workspace.get_file_list())
            self.statusBar().showMessage("数据处理完成: " + message)
    
    def open_workspace(self):
        """菜单：文件 → 打开工区"""
        folder = QFileDialog.getExistingDirectory(
            self, "选择工区文件夹", "", QFileDialog.Option.ShowDirsOnly
        )
        if not folder:
            return  # 用户取消
        self.open_workspace_by_path(folder)
        # 更新GUI显示
        self.update_file_list(self.workspace.get_file_list())

    def open_workspace_by_path(self, inPath):
        """打开指定路径的工区"""
        try:
            # 尝试打开工区（可能抛出异常）
            self.workspace = Workspace(inPath, create=False)
            # 成功后的操作
            self.update_file_list(self.workspace.get_file_list())
            self.statusBar().showMessage(f"成功打开工区: {self.workspace.name}")
        except WorkspaceNotFoundError as e:
            # 特定错误：缺少 workspace.json
            QMessageBox.critical(
                self, "无效的工区", str(e)  # 显示自定义的错误信息
            )
            self.statusBar().showMessage("打开工区失败：缺少 workspace.json")
        except WorkspaceCorruptedError as e:
            # 特定错误：文件损坏
            QMessageBox.warning(
                self, "工区损坏", f"{e}\n\n请检查 workspace.json 是否正确。"
            )
        except Exception as e:
            # 其他未知错误（保险起见）
            QMessageBox.critical(
                self, "未知错误", f"打开工区时发生错误:\n{str(e)}"
            )
            import traceback
            traceback.print_exc()  # 打印详细错误到控制台

    def create_workspace(self):
        """创建新工区（新建文件夹并打开）"""
        dialog = gui_addDialog.AddItemDialog(
            parent=self,
            dialog_title="创建新工区",
            window_title="选择工区存放位置",
            mode=gui_addDialog.AddItemDialog.MODE_FOLDER,
            name_label="工区名称:",
            name_placeholder="如: 测区2026",
            default_path=os.path.expanduser("~/Documents"),
            default_name="新工区",
        )
        
        if dialog.exec() == QDialog.DialogCode.Accepted:
            folder_path, workspace_name = dialog.get_result()
            # 创建文件夹...
            new_path = os.path.join(folder_path, workspace_name)
            try:
                os.makedirs(new_path, exist_ok=False)  # exist_ok=False 防止覆盖
                self.root_path = new_path
                self.workspace = Workspace(new_path, create=True)
                self.update_file_list(self.workspace.get_file_list())
                self.statusBar().showMessage(f"成功创建工区: {self.workspace.name}")
            except FileExistsError:
                QMessageBox.warning(self, "错误", "该文件夹已存在！")
            except Exception as e:
                QMessageBox.critical(self, "错误", f"创建失败: {str(e)}")
        # 更新GUI显示
        self.update_file_list(self.workspace.get_file_list())

    def add_data_to_workspace(self):
        """添加数据文件"""
        dialog = gui_addDialog.AddItemDialog(
            parent=self,
            dialog_title="添加数据到工区",
            window_title="选择ATEM数据文件",
            mode=gui_addDialog.AddItemDialog.MODE_FILE,
            name_label="数据名称:",
            name_placeholder="如:测线T06-0815",
            file_filter="ATEM数据 (*.txt);;文本文件 (*.txt *.csv);;所有文件 (*)",
            default_path= self.workspace.path if self.workspace else "",
            default_name="新数据",
        )
        if dialog.exec() != QDialog.DialogCode.Accepted:
            # 更新GUI显示
            self.update_file_list(self.workspace.get_file_list())
            return
        file_path, display_name = dialog.get_result()

        # 第2步：检查/配置时间参数
        # 如果workspace没有时间参数，或者用户想修改，弹出配置窗口
        need_config = (
            not self.workspace.hm_times and 
            not self.workspace.lm_times
        )
        
        if need_config:
            # 首次导入，必须配置
            config_dialog = gui_addDialog.TimeConfigDialog(
                parent=self,
                workspace=self.workspace
            )
            
            if config_dialog.exec() != QDialog.DialogCode.Accepted:
                QMessageBox.information(self, "取消", "未配置时间参数，导入已取消")
                return
            
            # 保存到workspace
            config = config_dialog.get_config()
            self.workspace.update_times('hm', config['hm_times'])
            self.workspace.update_columns('hm', config['hm_columns'])
            self.workspace.update_times('lm', config['lm_times'])
            self.workspace.update_columns('lm', config['lm_columns'])
            
            QMessageBox.information(
                self, "配置已保存", 
                f"已配置 HM({len(config['hm_times'])}点) 和 "
                f"LM({len(config['lm_times'])}点) 时间参数"
            )
        else:
            # 已有配置，询问是否查看/修改（可选）
            reply = QMessageBox.question(
                self, "使用时间参数",
                f"当前工区已配置:\n"
                f"HM: {len(self.workspace.hm_times)}个时间点\n"
                f"LM: {len(self.workspace.lm_times)}个时间点\n\n"
                f"是否使用现有配置？\n"
                f"（选否可重新配置）",
                QMessageBox.StandardButton.Yes | 
                QMessageBox.StandardButton.No |
                QMessageBox.StandardButton.Cancel
            )
            
            if reply == QMessageBox.StandardButton.Cancel:
                return
            elif reply == QMessageBox.StandardButton.No:
                # 重新配置
                config_dialog = gui_addDialog.TimeConfigDialog(
                    parent=self,
                    workspace=self.workspace
                )
                if config_dialog.exec() == QDialog.DialogCode.Accepted:
                    config = config_dialog.get_config()
                    self.workspace.update_times('hm', config['hm_times'])
                    self.workspace.update_columns('hm', config['hm_columns'])
                    self.workspace.update_times('lm', config['lm_times'])
                    self.workspace.update_columns('lm', config['lm_columns'])
            elif reply == QMessageBox.StandardButton.Yes:
                config_dialog = gui_addDialog.TimeConfigDialog(
                    parent=self,
                    workspace=self.workspace,
                    default_data={
                        'hm_times': self.workspace.hm_times,
                        'lm_times': self.workspace.lm_times,
                        'hm_columns': self.workspace.hm_columns,
                        'lm_columns': self.workspace.lm_columns
                    }
                )
                if config_dialog.exec() == QDialog.DialogCode.Accepted:
                    config = config_dialog.get_config()
                    self.workspace.update_times('hm', config['hm_times'])
                    self.workspace.update_columns('hm', config['hm_columns'])
                    self.workspace.update_times('lm', config['lm_times'])
                    self.workspace.update_columns('lm', config['lm_columns'])
            
        # 已经拿到了足够的数据来调用 add_raw_data()
        try:# 添加到工区
            self.workspace.add_raw_data(file_path, 
                                        display_name, auto_save=True)
            self.update_file_list(self.workspace.get_file_list())
            self.statusBar().showMessage(f"已添加: {display_name}")
        except Exception as e:
            QMessageBox.critical(self, "错误", str(e))
        # 更新GUI显示
        self.update_file_list(self.workspace.get_file_list())
    
    def setup_ui(self):
        """设置界面：左右布局"""
        # 创建分割器（左窄右宽）
        splitter = QSplitter(Qt.Orientation.Horizontal)
        # ========== 左侧：工区面板 ==========
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        
        # 工区标签
        # left_layout.addWidget(QLabel("=== 工区文件 ==="))
        self.workspace_label = QLabel("未打开工区")
        left_layout.addWidget(self.workspace_label)
        
        # 文件列表控件（关键！）
        self.file_list_widget = QListWidget()
        self.file_list_widget.itemClicked.connect(self.on_file_selected_with_map)  # 单击事件
        left_layout.addWidget(self.file_list_widget)
        
        # 信息标签
        self.info_label = QLabel("请选择文件")
        left_layout.addWidget(self.info_label)
        
        # 当前文件显示
        self.file_label = QLabel("未加载文件")
        self.file_label.setWordWrap(True)
        left_layout.addWidget(self.file_label)
        
        # # ========== 右侧：绘图区 ==========
        # self.plot_widget = pg.PlotWidget()
        # self.plot_widget.setBackground('w')  # 白色背景
        # self.plot_widget.showGrid(x=True, y=True, alpha=0.3)
        # self.plot_widget.setLabel('bottom', 'Time (ms)')
        # self.plot_widget.setLabel('left', 'Amplitude')
        
        # # 组装分割器
        # splitter.addWidget(left_panel)
        # splitter.addWidget(self.plot_widget)
        # splitter.setSizes([250, 750])  # 左250，右750
        
        # # 设置主窗口
        # self.setCentralWidget(splitter)
        
        # # 状态栏
        # self.statusBar().showMessage("就绪 - 请加载数据文件")

        # ========== 右侧：堆叠窗口（绘图 + 地图） ==========
        self.right_stack = QStackedWidget()

        # 0: 原来的 pyqtgraph 绘图页
        self.plot_widget = pg.PlotWidget()
        self.plot_widget.setBackground('w')
        self.plot_widget.showGrid(x=True, y=True, alpha=0.3)
        self.plot_widget.setLabel('bottom', 'Time (ms)')
        self.plot_widget.setLabel('left', 'Amplitude')
        self.right_stack.addWidget(self.plot_widget)

        # 1: 地图页
        self.map_widget = gui_mapWidget.MapWidget()
        self.map_widget.on_point_clicked_callback = self.on_map_point_clicked

        self.right_stack.addWidget(self.map_widget)

        # 组装
        splitter.addWidget(left_panel)
        splitter.addWidget(self.right_stack)
        splitter.setSizes([250, 750])

        self.setCentralWidget(splitter)
        self.statusBar().showMessage("就绪 - 请加载数据文件")

    def update_file_list(self, file_list):
        """
        更新左侧文件列表显示
        file_list: ['data1.txt (loaded)', 'data2.txt (error)', ...]
        """
        self.file_list_widget.clear()  # 清空旧列表
        
        for item_text in file_list:
            # 创建列表项
            item = QListWidgetItem(item_text)
            
            # 根据状态设置颜色（可选）
            if "(error)" in item_text:
                item.setForeground(Qt.GlobalColor.red)
            elif "(loaded)" in item_text:
                item.setForeground(Qt.GlobalColor.darkGreen)
            
            self.file_list_widget.addItem(item)
        # 更新工区标签
        if self.workspace:
            self.workspace_label.setText(f"工区: {self.workspace.name}")
            self.statusBar().showMessage(f"已加载 {len(file_list)} 个文件")

    def on_file_selected(self, item):
        """点击文件列表 - 绘制可交互的散点图"""
        # 获取纯文件名（去掉状态后缀）
        display_text = item.text()
        filename = display_text.split(" (")[0]  # 'data1.txt (loaded)' → 'data1.txt'
        # 从工区获取数据对象
        data_obj = self.workspace.get_data(filename) # data_obj: ATEMData对象
        if data_obj is None:
            self.statusBar().showMessage(f"找不到: {filename}")
            return
        if data_obj.status == "error":
            self.statusBar().showMessage(f"该文件加载失败: {data_obj.error_msg}")
            return
        # 保存引用供后续使用(点击图中的元素，继续交互)
        self.current_view_data_obj = data_obj  
        # 获取数据并绘图
        datas, figType = data_obj.get_for_plot()  # datas: (X, Y, Z) 三列数据

        if figType == "scatter":
            lons, lats, X, Y, Z = datas
            self.plot_widget.clear()
            # 创建彩色散点图,创建可交互的散点图
            brushes = z_to_color(Z, cmap='RdBu_r')  # 或 'jet', 'plasma', 'coolwarm'
            self.scatter_plot = pg.ScatterPlotItem(
                x=X, 
                y=Y,
                pen=None,  # 无边框
                brush = brushes,  # 每个点不同颜色！
                size=8,
                hoverable=True,
                data=list(zip(Z, range(len(Z))))  # 绑定 (Z值, 索引) 供点击使用
            )
            # 添加颜色条（可选）
            self.add_colorbar(Z, cmap='RdBu_r')
            # 连接点击事件
            self.scatter_plot.sigClicked.connect(self.on_point_clicked)
            self.plot_widget.addItem(self.scatter_plot)
            self.plot_widget.setLabel('bottom', 'X (m)')
            self.plot_widget.setLabel('left', 'Y (m)')
            self.plot_widget.setTitle(f"{filename} - 测点分布 (点击点查看详情)")

            #固定xy比例
            self.plot_widget.setAspectLocked(True)
            # 更新信息
            self.info_label.setText(f"当前: {filename}\n测点数: {len(X)}")
            self.statusBar().showMessage(f"已显示: {filename}")


    def on_file_selected_with_map(self, item):
        """点击文件列表 - 绘制可交互的散点图"""
        # 获取纯文件名（去掉状态后缀）
        display_text = item.text()
        filename = display_text.split(" (")[0]  # 'data1.txt (loaded)' → 'data1.txt'
        # 从工区获取数据对象
        data_obj = self.workspace.get_data(filename) # data_obj: ATEMData对象
        if data_obj is None:
            self.statusBar().showMessage(f"找不到: {filename}")
            return
        if data_obj.status == "error":
            self.statusBar().showMessage(f"该文件加载失败: {data_obj.error_msg}")
            return
        # 保存引用供后续使用(点击图中的元素，继续交互)
        self.current_view_data_obj = data_obj  
        # 获取数据并绘图
        datas, figType = data_obj.get_for_plot()  # datas: (X, Y, Z) 三列数据
        if figType == "scatter":
            #尝试调用带地图的绘制手段
            self.right_stack.setCurrentIndex(1)   # 切到地图页
            lons, lats, X, Y, Z = datas
            values =Z
            colors = gui_mapWidget.values_to_hex(Z, cmap='RdBu_r')

            points = []
            for i in range(len(lons)):
                # 跳过无效坐标（如果有）
                if not (np.isfinite(lons[i]) and np.isfinite(lats[i])):
                    continue
                points.append({
                    'id': i,
                    'lat': float(lats[i]),
                    'lon': float(lons[i]),
                    'x': float(X[i]) if X is not None else None,
                    'y': float(Y[i]) if Y is not None else None,
                    'z': float(Z[i]) if Z is not None else None,
                    'value': float(values[i]) if values is not None else None,
                    'color': colors[i],
                    'filename': filename
                })

            self.map_widget.load_points(points)
            self.info_label.setText(f"当前: {filename}\n测点数: {len(points)}")
            self.statusBar().showMessage(f"地图模式: {filename}")
            return

    def add_colorbar(self, Z, cmap='viridis', width=20):
        """在右侧添加颜色条"""
        # 创建颜色条图像
        colorbar = pg.ImageItem()
        Z_norm = (Z - Z.min()) / (Z.max() - Z.min() + 1e-10)
        # 生成渐变色带
        gradient = np.linspace(0, 1, 256).reshape(256, 1)
        colors = matplotlib.colormaps[cmap](gradient[:, 0])[:, :3] * 255
        # 简化的颜色条 - 用 PlotWidget 的右侧
        # 或者直接用 QLabel 显示数值范围
        self.plot_widget.setTitle(f"测点分布 (Z: {Z.min():.2f} ~ {Z.max():.2f})")

    def on_point_clicked(self, plot_item, points):
        """
        散点被点击时触发
        plot_item: ScatterPlotItem 对象
        points: 被点击的点列表（可能多个重叠）
        """
        if not points.any():
            return
        point = points[0]
        z, index = point.data()  # 解绑 (Z值, 索引)
        x = point.pos().x()
        y = point.pos().y()
        
        info_text = f"测点 #{index} | X: {x:.2f} | Y: {y:.2f} | Z: {z:.2f}"
        self.statusBar().showMessage(info_text)
        
        # 弹出时间序列窗口
        if self.current_view_data_obj.inverted:
            self.show_detail_window(index, x, y, z)
        else:
            self.show_time_series_window(index, x, y, z)        

    def on_map_point_clicked(self, pt_data: dict):
        """地图上的点被点击时触发"""
        # 绝对诊断：先打印，再弹窗（如果这两样都没出现，说明函数根本没被调用）
        self.statusBar().showMessage(f"on_map_point_clicked: {pt_data}")
        idx = pt_data.get('id')
        data_obj = getattr(self, 'current_view_data_obj', None)
        if data_obj is None:
            self.statusBar().showMessage(f"找不到数据data_obj")
            return

        # 从你的 ATEMData 对象里取第 idx 号测点数据
        info_lines = [f"测点 ID: {idx}"]
        
        # 示例：根据你的 ATEMData 实际字段调整
        if hasattr(data_obj, 'x') and data_obj.x is not None:
            info_lines.append(f"X: {data_obj.x[idx]:.1f} m")
        if hasattr(data_obj, 'y') and data_obj.y is not None:
            info_lines.append(f"Y: {data_obj.y[idx]:.1f} m")
        if hasattr(data_obj, 'elev') and data_obj.elev is not None:
            info_lines.append(f"Z: {data_obj.elev[idx]:.1f} m")
        if hasattr(data_obj, 'values') and data_obj.values is not None:
            info_lines.append(f"值: {data_obj.values[idx]:.4e}")
        if hasattr(data_obj, 'lons') and data_obj.lons is not None:
            info_lines.append(f"经度: {data_obj.lons[idx]:.6f}")
        if hasattr(data_obj, 'lats') and data_obj.lats is not None:
            info_lines.append(f"纬度: {data_obj.lats[idx]:.6f}")

        self.info_label.setText("\n".join(info_lines))
        self.statusBar().showMessage(f"选中测点 {idx}")

        # 从数据对象提取第 idx 号测点的信息
        # （根据你的 ATEMData 实际字段名调整，这里假设和原来 scatter 一致）
        x = data_obj.x[idx] if hasattr(data_obj, 'x') and data_obj.x is not None else 0.0
        y = data_obj.y[idx] if hasattr(data_obj, 'y') and data_obj.y is not None else 0.0
        # z 是原来用于颜色映射的显示值（你 get_for_plot 返回的第三列 Z）
        z = data_obj.values[idx] if hasattr(data_obj, 'values') and data_obj.values is not None else 0.0

        # 状态栏（和原来 on_point_clicked 完全一致）
        info_text = f"测点 #{idx} | X: {x:.2f} | Y: {y:.2f} | Z: {z:.2f}"
        self.statusBar().showMessage(info_text)

        # 复用原来的窗口弹出逻辑
        if hasattr(data_obj, 'inverted') and data_obj.inverted:
            self.show_detail_window(idx, x, y, z)
        else:
            self.show_time_series_window(idx, x, y, z)


    def show_time_series_window(self, point_index, x, y, z):
        """弹出窗口显示该测点的时间序列"""
        # 从数据对象获取时间序列
        (hm_times, hm_datas), (lm_times, lm_datas) = self.current_view_data_obj.get_time_series(point_index)
        if hm_times.shape[0]==0 and lm_times.shape[0]==0:
            QMessageBox.warning(self, "无数据", "该测点没有时间序列数据")
            return
        dialog = QDialog(self)
        dialog.setWindowTitle(f"测点 #{point_index} 时间序列")
        dialog.resize(700, 500)  # 论文插图常用比例（ 3.5 : 2.5英寸 @ 200dpi ）
        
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

    def show_detail_window(self, point_index, x, y, z):
        """
        显示反演结果的详细信息
        """
        df,curves_extractor,model_extractor,info_extractor = self.current_view_data_obj.getDataFrameProvider()
        provider = gui_DataProvider.DataFrameProvider(df,
                    current_idx=point_index, 
                    curves_extractor=curves_extractor,
                    model_extractor=model_extractor,
                    info_extractor=info_extractor)
        # 显示对话框（自动支持导航）
        print(f"显示测点 #{point_index} 详细信息..........")
        dialog = gui_DataProvider.PointDetailDialog(provider, title="TEM测点查看器")
        dialog.exec()


if __name__ == "__main__":
    # 创建工作区文件夹
    root_path = os.path.dirname(os.path.abspath(__file__))
    proj_root = os.path.dirname(root_path)
    print(f"项目根目录(proj_root): {proj_root}")
    workspace = os.path.join(proj_root, "datas", "新工区1")
    # 创建应用并运行
    app = QApplication(sys.argv)
    window = MainWindow(workspace)
    window.show()
    
    sys.exit(app.exec())