#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gui_main_pyside6.py
===================
ATEM 数据处理软件 - PySide6 主窗口（新版架构）

设计特点
--------
1. **Project 数据管理**: 基于 DAG 的项目系统，非破坏性编辑，每一步处理都有记录。
2. **DockWidget 布局**: 左/右/下方面板均可拖拽、浮动、隐藏，用户可自定义界面。
3. **TabWidget 中央区**: 多文档界面（MDI），同时打开多个数据视图。
4. **模块化**: 地图（MapModule）、编辑器（ATEMEditorModule）、属性面板均为独立组件。
5. **PySide6**: 完全替代 PyQt6，开源无商业限制。
6. **信号驱动**: 面板之间通过 Signal 通信，降低耦合。

界面布局
--------
    ┌─────────────────────────────────────────────────────┐
    │  菜单栏 (文件 / 编辑 / 视图 / 数据处理 / 帮助)         │
    ├──────────┬────────────────────────────┬─────────────┤
    │          │                            │             │
    │ Project  │     中央工作区 (TabWidget)  │  Properties │
    │ Panel    │     - 地图                  │  Panel      │
    │ (左)     │     - 数据编辑器            │  (右)       │
    │          │     - 测点详情              │             │
    │          │                            │             │
    ├──────────┴────────────────────────────┴─────────────┤
    │  状态栏                                               │
    └─────────────────────────────────────────────────────┘
"""

import os
import sys
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional

from PySide6 import QtWidgets, QtCore, QtGui
from PySide6.QtCore import Qt, Signal
import modules  # 这会执行 modules/__init__.py，自动注册所有函数
# ---------------------------------------------------------------------------
# 项目数据管理（纯 Python，不依赖 GUI）
# ---------------------------------------------------------------------------
from models.project import Project, DataNode, PROJECT_FILENAME

# ---------------------------------------------------------------------------
# GUI 模块（PySide6 版本）
# ---------------------------------------------------------------------------
from views.gui_mapWidget_pyside6 import MapModule, values_to_hex
from views.gui_dataEditor_pyside6 import ATEMEditorModule
from views.gui_DataProvider_pyside6 import DataFrameProvider, PointDetailDialog
from views.gui_module_manager_pyside6 import ModuleManager
from views.gui_module_dialog_pyside6 import ModuleParamDialog, ModuleSelectionDialog
from gui_theme_manager import ThemeManager


# =============================================================================
# 常量
# =============================================================================

APP_NAME = "ATEM-GUI Pro"
APP_VERSION = "2.0.0"
ORG_NAME = "ATEMLab"

# 节点类型 -> 显示文本/颜色
NODE_TYPE_LABELS = {
    "raw":         ("[原始]",  "#4CAF50"),  # 绿色
    "mask_editor": ("[去噪]",  "#FF9800"),  # 橙色
    "invert_1d":   ("[反演]",  "#2196F3"),  # 蓝色
    "export":      ("[导出]",  "#9E9E9E"),  # 灰色
}


# =============================================================================
# ProjectTreePanel: 左侧项目树面板
# =============================================================================

class ProjectTreePanel(QtWidgets.QDockWidget):
    """
    左侧项目树面板，以树形结构展示 Project 的 DAG。

    展示方式
    --------
    每个顶层节点对应一个原始数据（根节点），其下按处理链展开后代节点。
    这样用户可以直观看到 "这条测线经过了哪些处理"。

    信号
    ----
    sig_node_selected : Signal(str)
        单击节点时发射，参数为 node_id。
    sig_node_opened : Signal(str)
        双击节点时发射，参数为 node_id。
    sig_node_deleted : Signal(str)
        节点被删除时发射。
    """
    sig_node_selected = Signal(str)
    sig_node_opened = Signal(str)
    sig_node_deleted = Signal(str)

    def __init__(self, parent=None):
        super().__init__("项目浏览器", parent)
        self._project: Optional[Project] = None
        self._setup_ui()

    def _setup_ui(self):
        # DockWidget 特性：可浮动、可移动
        self.setFeatures(
            QtWidgets.QDockWidget.DockWidgetFloatable |
            QtWidgets.QDockWidget.DockWidgetMovable
        )

        # 主容器
        container = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(container)
        layout.setContentsMargins(5, 5, 5, 5)
        layout.setSpacing(5)

        # --- 工具栏 ---
        toolbar = QtWidgets.QHBoxLayout()
        btn_refresh = QtWidgets.QPushButton("刷新")
        btn_refresh.setToolTip("刷新项目树")
        btn_refresh.clicked.connect(self.refresh)
        toolbar.addWidget(btn_refresh)
        toolbar.addStretch()
        layout.addLayout(toolbar)

        # --- 树形控件 ---
        self.tree = QtWidgets.QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.setColumnCount(1)
        self.tree.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.tree.itemClicked.connect(self._on_item_clicked)
        self.tree.itemDoubleClicked.connect(self._on_item_double_clicked)
        self.tree.setContextMenuPolicy(Qt.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self._on_context_menu)
        layout.addWidget(self.tree)

        self.setWidget(container)

    # ------------------------------------------------------------------
    # 公共接口
    # ------------------------------------------------------------------

    def set_project(self, project: Project):
        """绑定项目并刷新树形显示。"""
        self._project = project
        self.refresh()

    def refresh(self):
        """根据当前 Project 的 DAG 重建树形结构。"""
        self.tree.clear()
        if self._project is None:
            return

        roots = self._project.get_roots()
        for root in roots:
            root_item = self._create_tree_item(root)
            self.tree.addTopLevelItem(root_item)
            self._add_descendants(root_item, root.id)
            root_item.setExpanded(True)

        if not roots:
            item = QtWidgets.QTreeWidgetItem(self.tree)
            item.setText(0, "（空项目 - 请导入原始数据）")
            item.setFlags(item.flags() & ~Qt.ItemIsSelectable)

    # ------------------------------------------------------------------
    # 内部方法
    # ------------------------------------------------------------------

    def _create_tree_item(self, node: DataNode) -> QtWidgets.QTreeWidgetItem:
        """为一个 DataNode 创建 QTreeWidgetItem。"""
        item = QtWidgets.QTreeWidgetItem()

        label, color = NODE_TYPE_LABELS.get(node.node_type, (f"[{node.node_type}]", "#666"))
        status = "" if node.is_ready else " (未就绪)"

        item.setText(0, f"{node.display_name} {label}{status}")
        item.setData(0, Qt.UserRole, node.id)
        item.setToolTip(0, f"ID: {node.id}\n类型: {node.node_type}\n文件: {node.source_file}")

        # 类型颜色
        item.setForeground(0, QtGui.QBrush(QtGui.QColor(color)))

        # 未就绪置灰
        if not node.is_ready:
            item.setForeground(0, QtGui.QBrush(QtGui.QColor("#9E9E9E")))

        return item

    def _add_descendants(self, parent_item: QtWidgets.QTreeWidgetItem, parent_id: str):
        """递归添加子节点到树中。"""
        if self._project is None:
            return
        children = self._project._dag.get_children(parent_id)
        for child_id in children:
            child_node = self._project.get_node(child_id)
            child_item = self._create_tree_item(child_node)
            parent_item.addChild(child_item)
            self._add_descendants(child_item, child_id)

    def _on_item_clicked(self, item: QtWidgets.QTreeWidgetItem, column: int):
        node_id = item.data(0, Qt.UserRole)
        print(f"点击节点 {node_id}")
        if node_id:
            self.sig_node_selected.emit(node_id)

    def _on_item_double_clicked(self, item: QtWidgets.QTreeWidgetItem, column: int):
        node_id = item.data(0, Qt.UserRole)
        print(f"双击节点 {node_id}")
        if node_id:
            self.sig_node_opened.emit(node_id)

    def _on_context_menu(self, position):
        """右键上下文菜单。"""
        item = self.tree.itemAt(position)
        if item is None:
            return
        node_id = item.data(0, Qt.UserRole)
        if not node_id:
            return

        menu = QtWidgets.QMenu(self)

        act_open = menu.addAction("打开")
        act_open.triggered.connect(lambda: self.sig_node_opened.emit(node_id))

        menu.addSeparator()

        act_export = menu.addAction("导出...")
        act_export.triggered.connect(lambda: self._export_node(node_id))

        act_rename = menu.addAction("重命名...")
        act_rename.triggered.connect(lambda: self._rename_node(item, node_id))

        menu.addSeparator()

        act_delete = menu.addAction("删除")
        act_delete.triggered.connect(lambda: self._delete_node(node_id))

        menu.exec(self.tree.viewport().mapToGlobal(position))

    def _export_node(self, node_id: str):
        if self._project is None:
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "导出数据", f"{node_id}.npz", "NumPy (*.npz);;All Files (*)")
        if path:
            try:
                data = self._project.get_node_data(node_id)
                np.savez(path, **data)
                QtWidgets.QMessageBox.information(self, "导出成功", f"已保存到:\n{path}")
            except Exception as e:
                QtWidgets.QMessageBox.critical(self, "导出失败", str(e))

    def _rename_node(self, item: QtWidgets.QTreeWidgetItem, node_id: str):
        if self._project is None:
            return
        node = self._project.get_node(node_id)
        new_name, ok = QtWidgets.QInputDialog.getText(
            self, "重命名", "新名称:", text=node.display_name)
        if ok and new_name:
            node.display_name = new_name
            self._project.save()
            self.refresh()

    def _delete_node(self, node_id: str):
        if self._project is None:
            return
        node = self._project.get_node(node_id)
        reply = QtWidgets.QMessageBox.question(
            self, "确认删除",
            f"确定要删除节点 '{node.display_name}' 吗？\n"
            f"这将同时删除所有后代节点及关联文件！",
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No)
        if reply == QtWidgets.QMessageBox.Yes:
            removed = self._project.remove_node(node_id, cascade=True, delete_files=True)
            self.sig_node_deleted.emit(node_id)
            self.refresh()
            QtWidgets.QMessageBox.information(
                self, "删除完成", f"已删除 {len(removed)} 个节点")


# =============================================================================
# PropertiesPanel: 右侧属性面板
# =============================================================================

class PropertiesPanel(QtWidgets.QDockWidget):
    """
    右侧属性面板，显示当前选中节点的详细信息和可执行操作。

    信号
    ----
    sig_run_processor : Signal(str, str, dict)
        请求运行处理器，参数为 (node_id, processor_name, params)。
    """
    sig_run_processor = Signal(str, str, dict)

    def __init__(self, parent=None):
        super().__init__("属性", parent)
        self._project: Optional[Project] = None
        self._current_node_id: Optional[str] = None
        self._setup_ui()

    def _setup_ui(self):
        self.setFeatures(
            QtWidgets.QDockWidget.DockWidgetFloatable |
            QtWidgets.QDockWidget.DockWidgetMovable)

        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        container = QtWidgets.QWidget()
        container.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)
        layout = QtWidgets.QVBoxLayout(container)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)
        layout.setAlignment(Qt.AlignTop)

        # --- 基本信息 ---
        self.group_info = QtWidgets.QGroupBox("节点信息")
        self.group_info.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Preferred)
        info_layout = QtWidgets.QFormLayout(self.group_info)
        info_layout.setRowWrapPolicy(QtWidgets.QFormLayout.WrapLongRows)
        info_layout.setFieldGrowthPolicy(QtWidgets.QFormLayout.ExpandingFieldsGrow)
        info_layout.setLabelAlignment(Qt.AlignLeft)
        info_layout.setFormAlignment(Qt.AlignLeft)
        self.lbl_id = QtWidgets.QLabel("-")
        self.lbl_type = QtWidgets.QLabel("-")
        self.lbl_name = QtWidgets.QLabel("-")
        self.lbl_created = QtWidgets.QLabel("-")
        self.lbl_ready = QtWidgets.QLabel("-")
        self.lbl_file = QtWidgets.QLabel("-")
        self.lbl_file.setWordWrap(True)
        self.lbl_file.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Preferred)
        info_layout.addRow("ID:", self.lbl_id)
        info_layout.addRow("类型:", self.lbl_type)
        info_layout.addRow("名称:", self.lbl_name)
        info_layout.addRow("创建时间:", self.lbl_created)
        info_layout.addRow("状态:", self.lbl_ready)
        info_layout.addRow("文件:", self.lbl_file)
        layout.addWidget(self.group_info)

        # --- 参数表格 ---
        self.group_params = QtWidgets.QGroupBox("处理参数")
        self.group_params.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Preferred)
        params_layout = QtWidgets.QVBoxLayout(self.group_params)
        self.table_params = QtWidgets.QTableWidget()
        self.table_params.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)
        self.table_params.setColumnCount(2)
        self.table_params.setHorizontalHeaderLabels(["参数", "值"])
        self.table_params.horizontalHeader().setStretchLastSection(True)
        self.table_params.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        self.table_params.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table_params.setWordWrap(True)
        self.table_params.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        params_layout.addWidget(self.table_params)
        layout.addWidget(self.group_params)

        # --- 元数据表格 ---
        self.group_meta = QtWidgets.QGroupBox("数据摘要")
        self.group_meta.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Preferred)
        meta_layout = QtWidgets.QVBoxLayout(self.group_meta)
        self.table_meta = QtWidgets.QTableWidget()
        self.table_meta.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)
        self.table_meta.setColumnCount(2)
        self.table_meta.setHorizontalHeaderLabels(["属性", "值"])
        self.table_meta.horizontalHeader().setStretchLastSection(True)
        self.table_meta.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        self.table_meta.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table_meta.setWordWrap(True)
        self.table_meta.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        meta_layout.addWidget(self.table_meta)
        layout.addWidget(self.group_meta)

        # --- 操作按钮 ---
        self.group_actions = QtWidgets.QGroupBox("操作")
        self.group_actions.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Preferred)
        actions_layout = QtWidgets.QVBoxLayout(self.group_actions)

        self.btn_open = QtWidgets.QPushButton("打开数据")
        self.btn_open.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        self.btn_open.clicked.connect(self._on_open)
        actions_layout.addWidget(self.btn_open)

        self.btn_run_module = QtWidgets.QPushButton("▶ 运行模块...")
        self.btn_run_module.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        self.btn_run_module.clicked.connect(lambda: self._run_processor(None))
        actions_layout.addWidget(self.btn_run_module)

        self.btn_denoise = QtWidgets.QPushButton("去噪处理")
        self.btn_denoise.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        self.btn_denoise.clicked.connect(lambda: self._run_processor("mask_editor"))
        actions_layout.addWidget(self.btn_denoise)

        self.btn_invert = QtWidgets.QPushButton("一维反演")
        self.btn_invert.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        self.btn_invert.clicked.connect(lambda: self._run_processor("invert_1d"))
        actions_layout.addWidget(self.btn_invert)

        self.btn_export = QtWidgets.QPushButton("导出数据")
        self.btn_export.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        self.btn_export.clicked.connect(self._on_export)
        actions_layout.addWidget(self.btn_export)

        layout.addWidget(self.group_actions)
        layout.addStretch()

        scroll.setWidget(container)
        self.setWidget(scroll)
        self._clear()

    # ------------------------------------------------------------------
    # 公共接口
    # ------------------------------------------------------------------

    def set_project(self, project: Project):
        """绑定项目。"""
        self._project = project

    def show_node(self, node_id: str):
        """显示指定节点的属性信息。"""
        if self._project is None or node_id not in self._project.nodes:
            self._clear()
            return

        self._current_node_id = node_id
        node = self._project.get_node(node_id)

        self.lbl_id.setText(node.id)
        self.lbl_type.setText(node.node_type)
        self.lbl_name.setText(node.display_name)
        self.lbl_created.setText(node.created_at)
        self.lbl_file.setText(node.source_file)

        self.lbl_ready.setText("已就绪" if node.is_ready else "未就绪")
        self.lbl_ready.setStyleSheet(
            "color: #4CAF50; font-weight: bold;" if node.is_ready
            else "color: #F44336; font-weight: bold;")

        # 参数
        self._fill_table(self.table_params, node.params)
        # 元数据
        self._fill_table(self.table_meta, node.metadata)

        # 按钮状态
        self.btn_open.setEnabled(node.is_ready)
        self.btn_run_module.setEnabled(node.is_ready)
        self.btn_denoise.setEnabled(node.is_ready)
        self.btn_invert.setEnabled(node.is_ready)
        self.btn_export.setEnabled(node.is_ready)

    def _clear(self):
        self._current_node_id = None
        self.lbl_id.setText("-")
        self.lbl_type.setText("-")
        self.lbl_name.setText("-")
        self.lbl_created.setText("-")
        self.lbl_ready.setText("-")
        self.lbl_file.setText("-")
        self.lbl_ready.setStyleSheet("")
        self.table_params.setRowCount(0)
        self.table_meta.setRowCount(0)
        for btn in (self.btn_open, self.btn_run_module, self.btn_denoise, self.btn_invert, self.btn_export):
            btn.setEnabled(False)

    @staticmethod
    def _fill_table(table: QtWidgets.QTableWidget, data: dict):
        """填充键值表格，内容过长时自动换行。"""
        table.setRowCount(len(data))
        for i, (k, v) in enumerate(data.items()):
            item_key = QtWidgets.QTableWidgetItem(str(k))
            item_val = QtWidgets.QTableWidgetItem(str(v))
            item_key.setTextAlignment(Qt.AlignTop | Qt.AlignLeft)
            item_val.setTextAlignment(Qt.AlignTop | Qt.AlignLeft)
            item_key.setFlags(item_key.flags() & ~Qt.ItemIsEditable)
            item_val.setFlags(item_val.flags() & ~Qt.ItemIsEditable)
            table.setItem(i, 0, item_key)
            table.setItem(i, 1, item_val)
        table.resizeRowsToContents()

    # ------------------------------------------------------------------
    # 槽函数
    # ------------------------------------------------------------------

    def _on_open(self):
        """通知主窗口打开当前节点（通过信号或父窗口）。"""
        pass  # 主窗口通过 sig_node_opened 处理

    def _run_processor(self, processor: str):
        if self._current_node_id and self._project:
            self.sig_run_processor.emit(self._current_node_id, processor, {})

    def _on_export(self):
        if self._current_node_id and self._project:
            path, _ = QtWidgets.QFileDialog.getSaveFileName(
                self, "导出数据", f"{self._current_node_id}.npz", "NumPy (*.npz)")
            if path:
                try:
                    data = self._project.get_node_data(self._current_node_id)
                    np.savez(path, **data)
                    QtWidgets.QMessageBox.information(self, "导出成功", f"已保存到:\n{path}")
                except Exception as e:
                    QtWidgets.QMessageBox.critical(self, "导出失败", str(e))


# =============================================================================
# CentralWorkspace: 中央多标签页工作区
# =============================================================================

class CentralWorkspace(QtWidgets.QTabWidget):
    """
    中央多标签页工作区。

    管理所有打开的编辑器/查看器，避免重复打开同一节点。
    每个标签页对应一个 DataNode，关闭时自动释放资源。
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setTabsClosable(True)
        self.setMovable(True)
        self.tabCloseRequested.connect(self._on_tab_close)

        # node_id -> widget 映射（用于查重和定位）
        self._node_widgets: Dict[str, QtWidgets.QWidget] = {}

    def open_map(self, node_id: str, points: List[dict],
                 title: str = "地图",
                 on_point_clicked=None):
        """
        打开或切换到地图标签页。

        Parameters
        ----------
        node_id : str
            数据节点 ID，用于避免重复打开。
        points : list[dict]
            地图点数据，格式见 MapModule.set_data。
        title : str
            标签页标题。
        on_point_clicked : callable, optional
            测点点击回调函数，签名: on_point_clicked(pt_data: dict) -> None。
            若已存在标签页且提供了新回调，会重新绑定信号。
        """
        if node_id in self._node_widgets:
            widget = self._node_widgets[node_id]
            self.setCurrentWidget(widget)
            # 如果提供了新的点击回调，重新绑定
            if on_point_clicked is not None:
                widget.sig_point_clicked.disconnect()
                widget.sig_point_clicked.connect(on_point_clicked)
            return

        map_module = MapModule()
        map_module.set_data(points)
        if on_point_clicked is not None:
            map_module.sig_point_clicked.connect(on_point_clicked)

        idx = self.addTab(map_module, title)
        self.setTabToolTip(idx, f"Node: {node_id}")
        self._node_widgets[node_id] = map_module
        self.setCurrentIndex(idx)

    def open_editor(self, node_id: str, data: np.ndarray,
                    times: np.ndarray = None, title: str = "编辑器"):
        """
        打开或切换到数据编辑器标签页。

        Parameters
        ----------
        node_id : str
            数据节点 ID。
        data : np.ndarray
            数据数组，形状 (nRec, nCh)。
        times : np.ndarray, optional
            时间通道数组。
        title : str
            标签页标题。
        """
        if node_id in self._node_widgets:
            widget = self._node_widgets[node_id]
            self.setCurrentWidget(widget)
            return

        editor = ATEMEditorModule()
        editor.set_data(data, times)

        idx = self.addTab(editor, title)
        self.setTabToolTip(idx, f"Node: {node_id}")
        self._node_widgets[node_id] = editor
        self.setCurrentIndex(idx)

    def _on_tab_close(self, index: int):
        """关闭标签页时清理映射。"""
        widget = self.widget(index)
        # 反向查找 node_id
        for nid, w in list(self._node_widgets.items()):
            if w is widget:
                del self._node_widgets[nid]
                break
        self.removeTab(index)

    def close_node_tab(self, node_id: str):
        """关闭指定节点的标签页（通常由删除节点触发）。"""
        if node_id in self._node_widgets:
            widget = self._node_widgets[node_id]
            idx = self.indexOf(widget)
            if idx >= 0:
                self._on_tab_close(idx)


# =============================================================================
# MainWindow: 主窗口
# =============================================================================

class MainWindow(QtWidgets.QMainWindow):
    """
    ATEM-GUI Pro 主窗口（PySide6 版本）。

    采用 Facade 模式：GUI 层通过 MainWindow 与数据层（Project）交互，
    不直接操作文件系统或 DAG。

    组件通信
    --------
    - ProjectTreePanel.sig_node_selected -> MainWindow._on_node_selected
      -> PropertiesPanel.show_node()
    - ProjectTreePanel.sig_node_opened -> MainWindow._on_node_opened
      -> CentralWorkspace.open_map() / open_editor()
    - PropertiesPanel.sig_run_processor -> MainWindow._on_run_processor
      -> Project.create_process() -> ProjectTreePanel.refresh()
    """

    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"{APP_NAME} v{APP_VERSION}")
        self.resize(1400, 900)

        # 当前项目
        self._project: Optional[Project] = None

        # 模块管理器（扫描 sources/modules/*.json）
        modules_dir = os.path.join(os.path.dirname(__file__), "modules")
        self._module_manager = ModuleManager(modules_dir=modules_dir)

        # 设置（窗口位置、面板状态等）
        self._settings = QtCore.QSettings(ORG_NAME, APP_NAME)
        self._load_window_state()

        # 构建 UI
        self._setup_ui()
        self._setup_menu()
        self._setup_toolbar()
        self._setup_statusbar()

    # ------------------------------------------------------------------
    # UI 构建
    # ------------------------------------------------------------------

    def _setup_ui(self):
        """构建 DockWidget + 中央区布局。"""
        # 中央工作区
        self.workspace = CentralWorkspace()
        self.setCentralWidget(self.workspace)

        # 左侧：项目浏览器
        self.project_panel = ProjectTreePanel()
        self.project_panel.sig_node_selected.connect(self._on_node_selected)
        self.project_panel.sig_node_opened.connect(self._on_node_opened)
        self.project_panel.sig_node_deleted.connect(self._on_node_deleted)
        self.addDockWidget(Qt.LeftDockWidgetArea, self.project_panel)

        # 左侧：属性面板（与项目浏览器堆叠）
        self.properties_panel = PropertiesPanel()
        self.properties_panel.sig_run_processor.connect(self._on_run_processor)
        self.addDockWidget(Qt.LeftDockWidgetArea, self.properties_panel)
        self.tabifyDockWidget(self.project_panel, self.properties_panel)

        # 加载保存的主题
        self._theme_manager = ThemeManager(QtWidgets.QApplication.instance())
        self._theme_manager.load_saved_theme()

    def _setup_menu(self):
        """构建菜单栏。"""
        menubar = self.menuBar()
        menubar.clear()  # 防止重复添加（主题切换时重绘）

        # --- 文件 ---
        file_menu = menubar.addMenu("文件(&F)")

        act_new = QtGui.QAction("新建项目(&N)", self)
        act_new.setShortcut(QtGui.QKeySequence.New)
        act_new.triggered.connect(self._on_new_project)
        file_menu.addAction(act_new)

        act_open = QtGui.QAction("打开项目(&O)", self)
        act_open.setShortcut(QtGui.QKeySequence.Open)
        act_open.triggered.connect(self._on_open_project)
        file_menu.addAction(act_open)

        act_save = QtGui.QAction("保存项目(&S)", self)
        act_save.setShortcut(QtGui.QKeySequence.Save)
        act_save.triggered.connect(self._on_save_project)
        file_menu.addAction(act_save)

        file_menu.addSeparator()

        act_import = QtGui.QAction("导入原始数据(&I)", self)
        act_import.triggered.connect(self._on_import_data)
        file_menu.addAction(act_import)

        file_menu.addSeparator()

        act_exit = QtGui.QAction("退出(&Q)", self)
        act_exit.setShortcut(QtGui.QKeySequence.Quit)
        act_exit.triggered.connect(self.close)
        file_menu.addAction(act_exit)

        # --- 视图 ---
        view_menu = menubar.addMenu("视图(&V)")
        view_menu.addAction(self.project_panel.toggleViewAction())
        view_menu.addAction(self.properties_panel.toggleViewAction())

        view_menu.addSeparator()

        # 主题切换子菜单
        theme_menu = view_menu.addMenu("主题(&T)")
        for theme_id, theme_name in self._theme_manager.get_theme_list():
            act_theme = QtGui.QAction(theme_name, self)
            act_theme.setCheckable(True)
            act_theme.setChecked(theme_id == self._theme_manager.get_current_theme())
            act_theme.triggered.connect(
                lambda checked, tid=theme_id: self._on_theme_changed(tid))
            theme_menu.addAction(act_theme)

        act_toggle_theme = QtGui.QAction("切换明暗主题", self)
        act_toggle_theme.setShortcut("Ctrl+Shift+T")
        act_toggle_theme.triggered.connect(self._on_toggle_theme)
        view_menu.addAction(act_toggle_theme)

        # --- 数据处理 ---
        proc_menu = menubar.addMenu("数据处理(&D)")

        act_denoise = QtGui.QAction("去噪处理", self)
        act_denoise.triggered.connect(
            lambda: self._run_processor_on_current("mask_editor"))
        proc_menu.addAction(act_denoise)

        act_invert = QtGui.QAction("一维反演", self)
        act_invert.triggered.connect(
            lambda: self._run_processor_on_current("invert_1d"))
        proc_menu.addAction(act_invert)

        proc_menu.addSeparator()

        act_run_module = QtGui.QAction("运行模块...", self)
        act_run_module.triggered.connect(
            lambda: self._run_processor_on_current(None))
        proc_menu.addAction(act_run_module)

        # --- 帮助 ---
        help_menu = menubar.addMenu("帮助(&H)")
        act_about = QtGui.QAction("关于", self)
        act_about.triggered.connect(self._on_about)
        help_menu.addAction(act_about)

    def _on_theme_changed(self, theme_id: str):
        """切换主题。"""
        self._theme_manager.load_theme(theme_id)
        # 刷新菜单勾选状态
        self._setup_menu()

    def _on_toggle_theme(self):
        """快捷切换明暗主题。"""
        self._theme_manager.switch_theme()
        self._setup_menu()

    def _setup_toolbar(self):
        """构建顶部工具栏。"""
        toolbar = self.addToolBar("主工具栏")
        toolbar.setMovable(False)

        for text, slot in [("新建", self._on_new_project),
                           ("打开", self._on_open_project),
                           ("保存", self._on_save_project)]:
            btn = QtWidgets.QPushButton(text)
            btn.clicked.connect(slot)
            toolbar.addWidget(btn)

        toolbar.addSeparator()

        btn_import = QtWidgets.QPushButton("导入数据")
        btn_import.clicked.connect(self._on_import_data)
        toolbar.addWidget(btn_import)

    def _setup_statusbar(self):
        """构建状态栏。"""
        self.statusbar = self.statusBar()
        self.statusbar.showMessage("就绪 - 请创建或打开一个项目")

    # ------------------------------------------------------------------
    # 项目生命周期
    # ------------------------------------------------------------------

    def _on_new_project(self):
        """新建项目对话框。"""
        folder = QtWidgets.QFileDialog.getExistingDirectory(
            self, "选择项目存放位置", str(Path.home()))
        if not folder:
            return

        name, ok = QtWidgets.QInputDialog.getText(
            self, "新建项目", "项目名称:", text="新工区")
        if not ok or not name:
            return

        project_path = os.path.join(folder, name)
        try:
            self._project = Project.create(project_path, name=name)
            self._bind_project()
            self.statusbar.showMessage(f"新建项目: {name}", 5000)
        except FileExistsError:
            QtWidgets.QMessageBox.warning(
                self, "项目已存在",
                f"目录 '{project_path}' 中已有项目文件。\n"
                f"请选择其他位置或使用 '打开项目'。")
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, "错误", str(e))

    def _on_open_project(self):
        """打开已有项目。"""
        folder = QtWidgets.QFileDialog.getExistingDirectory(
            self, "选择项目文件夹", str(Path.home()))
        if not folder:
            return

        try:
            self._project = Project.load(folder)
            self._bind_project()
            self.statusbar.showMessage(f"打开项目: {self._project.name}", 5000)
        except FileNotFoundError:
            reply = QtWidgets.QMessageBox.question(
                self, "无效的项目",
                f"该目录没有 {PROJECT_FILENAME}。\n是否在此创建新项目？",
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No)
            if reply == QtWidgets.QMessageBox.Yes:
                try:
                    name = Path(folder).name
                    self._project = Project.create(folder, name=name)
                    self._bind_project()
                except Exception as e:
                    QtWidgets.QMessageBox.critical(self, "错误", str(e))
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, "错误", str(e))

    def _on_save_project(self):
        """手动保存项目。"""
        if self._project is None:
            QtWidgets.QMessageBox.warning(self, "警告", "当前没有打开的项目")
            return
        self._project.save()
        self.statusbar.showMessage("项目已保存", 3000)

    def _bind_project(self):
        """将当前 Project 绑定到所有子面板。"""
        self.project_panel.set_project(self._project)
        self.properties_panel.set_project(self._project)
        self.setWindowTitle(f"{APP_NAME} v{APP_VERSION} - {self._project.name}")

    # ------------------------------------------------------------------
    # 数据导入
    # ------------------------------------------------------------------

    def _on_import_data(self):
        """导入原始数据文件。"""
        if self._project is None:
            QtWidgets.QMessageBox.warning(self, "警告", "请先创建或打开一个项目")
            return

        files, _ = QtWidgets.QFileDialog.getOpenFileNames(
            self, "选择原始数据文件(data.txt)", str(Path.home()),
            "ATEM数据 (*.txt);;文本文件 (*.txt *.csv);;所有文件 (*)")
        datas_info_Path,_ = QtWidgets.QFileDialog.getOpenFileName(
            self, "选择原始数据的信息配置文件(data_info.json)", str(Path.home()),
            "data_info (*.json);;所有文件 (*)"
        )
        datas_info = {}
        import json
        if datas_info_Path:
            with open(datas_info_Path, 'r') as f:
                datas_info = json.load(f)
            f.close()

        if not files:
            return

        for file_path in files:
            name = Path(file_path).stem
            # 处理重名
            existing = [n.display_name for n in self._project.get_roots()]
            base_name, counter = name, 1
            while name in existing:
                name = f"{base_name}_{counter}"
                counter += 1

            try:
                node = self._project.add_raw_data(
                    file_path, name, copy=True,
                    datas_info=datas_info,
                    metadata={"source_filename": Path(file_path).name})
                self.statusbar.showMessage(f"已导入: {name}", 3000)
            except Exception as e:
                QtWidgets.QMessageBox.critical(
                    self, "导入失败", f"文件: {file_path}\n错误: {e}")

        self.project_panel.refresh()

    # ------------------------------------------------------------------
    # 节点交互
    # ------------------------------------------------------------------

    def _on_node_selected(self, node_id: str):
        """项目树中单击选中节点 -> 更新属性面板。"""
        self.properties_panel.show_node(node_id)

    def _on_node_opened(self, node_id: str):
        """项目树中双击打开节点 -> 在中央区打开对应视图。"""
        if self._project is None:
            return

        node = self._project.get_node(node_id)
        self.properties_panel.show_node(node_id)

        # 根据节点类型分发到不同视图(都一样的视图(地图 + 点击弹窗查看测点详情))
        self._open_raw_node(node)

    def _open_raw_node(self, node: DataNode):
        """
        打开原始数据节点：地图视图 + 点击弹窗查看测点详情。
        """
        import pandas as pd

        df: pd.DataFrame = None
        try:
            df = self._project.get_node_data(node.id)
            if not isinstance(df, pd.DataFrame):
                raise TypeError("原始数据节点应返回 pd.DataFrame")
            # 提取坐标列（适配 ATEM 降维后的列名格式）
            lon_col = next((c for c in df.columns if 'lon' in c.lower()), None)
            lat_col = next((c for c in df.columns if 'lat' in c.lower()), None)
            galt_col = next((c for c in df.columns if 'galt' in c.lower()), None)
            utmx_col = next((c for c in df.columns if 'utmx' in c.lower()), None)
            utmy_col = next((c for c in df.columns if 'utmy' in c.lower()), None)

            lons = df[lon_col].values if lon_col else np.arange(len(df))
            lats = df[lat_col].values if lat_col else np.arange(len(df))
            values = df[galt_col].values if galt_col else np.zeros(len(df))
            utmx = df[utmx_col].values if utmx_col else np.zeros(len(df))
            utmy = df[utmy_col].values if utmy_col else np.zeros(len(df))
            colors = values_to_hex(values, cmap='RdBu_r')
        except Exception as e:
            QtWidgets.QMessageBox.critical(
                self, "错误", f"无法加载原始数据：{e}\n生成模拟测点用于地图演示")
            n_points = 200
            np.random.seed(hash(node.id) % 2**32)
            lons = 116.3 + np.random.randn(n_points) * 0.05
            lats = 39.9 + np.random.randn(n_points) * 0.05
            utmx = np.random.randn(n_points) * 10000
            utmy = np.random.randn(n_points) * 10000
            values = np.random.randn(n_points)
            colors = values_to_hex(values, cmap='RdBu_r')
            df = None

        points = []
        for i in range(len(lons)):
            points.append({
                'id': i,
                'lat': float(lats[i]),
                'lon': float(lons[i]),
                'utmx': float(utmx[i]) if utmx is not None else 0.0,
                'utmy': float(utmy[i]) if utmy is not None else 0.0,
                'value': float(values[i]) if values is not None else 0.0,
                'color': colors[i] if i < len(colors) else '#999999'
            })

        # 绑定地图点击 -> 测点详情弹窗
        def on_map_click(pt_data: dict):
            self._on_map_point_clicked(node.id, pt_data, df)

        self.workspace.open_map(
            node.id, points,
            title=f"{node.display_name} (地图)",
            on_point_clicked=on_map_click)

    def _on_map_point_clicked(self, node_id: str, pt_data: dict,
                              df: pd.DataFrame = None):
        """
        地图上的测点被点击时，弹出 PointDetailDialog 显示详情。
        
        Parameters
        ----------
        node_id : str
            数据节点 ID。
        pt_data : dict
            地图传来的测点数据，包含 id, lat, lon 等。
        df : pd.DataFrame, optional
            已加载的 DataFrame。若未提供，会重新加载。
        """
        import pandas as pd

        point_index = pt_data.get('id', 0)

        # 若未传入 df，重新加载
        if df is None:
            try:
                df = self._project.get_node_data(node_id)
            except Exception as e:
                QtWidgets.QMessageBox.warning(self, "加载失败", str(e))
                return

        if not isinstance(df, pd.DataFrame):
            QtWidgets.QMessageBox.warning(
                self, "类型错误", "该节点数据不是 DataFrame，无法查看测点详情")
            return

        # 从 DataNode 获取 datas_info
        node = self._project.get_node(node_id)
        datas_info = node.metadata.get("datas_info", {})
        hm_times = datas_info.get("hm_times", [])
        lm_times = datas_info.get("lm_times", [])
        hm_columns = datas_info.get("hm_columns", [])
        lm_columns = datas_info.get("lm_columns", [])
        rehm_columns = node.metadata.get("rehm_columns", [])
        relm_columns = node.metadata.get("relm_columns", [])
        mods_columns = node.metadata.get("mods_columns", [])
        mods_thicknesses = node.metadata.get("mods_thicknesses", [])

        # 构造 curves_extractor（参考 ATEMData.curves_extractor）
        def curves_extractor(idx: int) -> dict:
            row = df.iloc[idx]
            x_list = []
            y_list = []
            labels = []
            colors = []

            # HM 数据
            if hm_times and hm_columns:
                try:
                    hm_vals = [float(row.get(c, np.nan)) for c in hm_columns]
                    x_list.append(list(hm_times))
                    y_list.append(hm_vals)
                    labels.append("HM观测数据")
                    colors.append('#D62728')
                    # 若有反演数据，提供重建数据
                    if rehm_columns:
                        print(f"有rehm_columns重建数据.")
                        rehm_vals = [float(row.get(c, np.nan)) for c in rehm_columns]
                        x_list.append(list(hm_times))
                        y_list.append(rehm_vals)
                        labels.append("HM重建数据")
                        colors.append('#FF7F0E')
                except Exception:
                    pass

            # LM 数据
            if lm_times and lm_columns:
                try:
                    lm_vals = [float(row.get(c, np.nan)) for c in lm_columns]
                    x_list.append(list(lm_times))
                    y_list.append(lm_vals)
                    labels.append("LM观测数据")
                    colors.append('#1F77B4')
                    # 若有反演数据，提供重建数据
                    if relm_columns:
                        print(f"有relm_columns重建数据.")
                        relm_vals = [float(row.get(c, np.nan)) for c in relm_columns]
                        x_list.append(list(lm_times))
                        y_list.append(relm_vals)
                        labels.append("LM重建数据")
                        colors.append('#2CA02C')
                except Exception:
                    pass
            
            return {
                'x_list': x_list,
                'y_list': y_list,
                'labels': labels,
                'colors': colors
            }

        # 构造 model_extractor（原始数据通常无反演模型）
        def model_extractor(idx: int) -> dict:
            row = df.iloc[idx]
            if not mods_columns:
                return None

            try:
                mods_thickness = mods_thicknesses
                mods = [float(row.get(c, np.nan)) for c in mods_columns]
                param_name = 'Resistivity'
            except Exception:
                return None

            return {'z_arr': mods_thickness,
                    'param_arr': mods, 
                    'param_name': param_name}

        # 构造 info_extractor
        def info_extractor(idx: int) -> dict:
            row = df.iloc[idx]
            return {
                'columns': list(df.columns),
                'data_row': [row.get(c, None) for c in df.columns]
            }

        # 创建 Provider 和 Dialog
        try:
            provider = DataFrameProvider(
                df=df,
                current_idx=point_index,
                curves_extractor=curves_extractor,
                model_extractor=model_extractor,
                info_extractor=info_extractor
            )
            dialog = PointDetailDialog(
                provider,
                title=f"测点 #{point_index} 详情 - {node.display_name}",
                parent=self
            )
            dialog.exec()
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, "弹窗失败", str(e))
            import traceback
            traceback.print_exc()

    def _open_processed_node(self, node: DataNode):
        """打开处理后的节点：数据编辑器视图。"""
        try:
            data = self._project.get_node_data(node.id)
            arr = data.get("data", np.zeros((100, 20)))

            # 提取时间通道（优先从 metadata，否则按列数生成）
            n_ch = arr.shape[1] if arr.ndim > 1 else 1
            times = node.metadata.get("times")
            if times is None:
                times = np.logspace(-5, -2, n_ch)
            else:
                times = np.asarray(times)

            self.workspace.open_editor(
                node.id, arr, times,
                title=f"{node.display_name} (编辑)")
        except Exception as e:
            QtWidgets.QMessageBox.warning(
                self, "打开失败", f"无法打开节点数据:\n{e}")

    def _open_inverted_node(self, node: DataNode):
        """打开反演结果：待实现专用查看器。"""
        QtWidgets.QMessageBox.information(
            self, "待实现",
            "反演结果查看器将在后续版本实现。\n"
            "当前可通过 '导出数据' 按钮导出结果文件。")

    def _on_node_deleted(self, node_id: str):
        """节点被删除后，关闭对应的标签页。"""
        self.workspace.close_node_tab(node_id)
        self.properties_panel._clear()

    # ------------------------------------------------------------------
    # 处理器运行
    # ------------------------------------------------------------------

    def _on_run_processor(self, node_id: str, processor: str, params: dict):
        """属性面板请求运行处理器。"""
        self._run_processor_on_current(processor, node_id)

    def _run_processor_on_current(self, processor: str = None, node_id: str = None):
        """
        在指定节点上运行处理模块，创建新节点。

        新架构流程（JSON 参数驱动）：
        1. 确定目标 DataNode
        2. 若未指定 processor，弹出 ModuleSelectionDialog 让用户选择
        3. 弹出 ModuleParamDialog（根据 JSON 自动生成参数控件）
        4. 调用 ModuleManager.run_module() 执行注册的 Python 函数
        5. 函数返回 pd.DataFrame，保存为新 DataNode

        兼容旧调用：若传入 "mask_editor"/"invert_1d" 等旧处理器名，
        但无对应 JSON 模块，则提示用户通过新模块系统运行。
        """
        import pandas as pd

        if self._project is None:
            return

        if node_id is None:
            node_id = self.properties_panel._current_node_id

        if node_id is None:
            QtWidgets.QMessageBox.warning(self, "警告", "请先选择一个数据节点")
            return

        node = self._project.get_node(node_id)
        if not node.is_ready:
            QtWidgets.QMessageBox.warning(self, "警告", "该节点数据尚未就绪")
            return

        # ---------- 步骤 1：确定 processor（模块 ID） ----------
        if processor is None:
            # 弹出模块选择对话框
            module_list = self._module_manager.get_module_list()
            if not module_list:
                QtWidgets.QMessageBox.information(
                    self, "无可用模块",
                    f"未在模块目录找到 JSON 配置文件。\n"
                    f"目录: {self._module_manager.modules_dir}\n\n"
                    f"请将模块配置文件 (*.json) 放入该目录后重试。")
                return

            sel_dialog = ModuleSelectionDialog(module_list, parent=self)
            if sel_dialog.exec() != QtWidgets.QDialog.Accepted:
                return
            processor = sel_dialog.get_selected_id()
            if not processor:
                return

        # 检查模块是否存在
        module = self._module_manager.get_module(processor)
        if module is None:
            # 旧处理器（如 mask_editor / invert_1d）没有对应 JSON，提示用户
            QtWidgets.QMessageBox.information(
                self, "模块未配置",
                f"处理器 '{processor}' 暂无对应的 JSON 模块配置。\n\n"
                f"请为其实现：\n"
                f"  1. 在 {self._module_manager.modules_dir}/ 下创建 {processor}.json\n"
                f"  2. 用 @register(\"{processor}\") 注册处理函数\n\n"
                f"详见文档：gui_module_manager_pyside6.py")
            return

        # ---------- 步骤 2：读取输入数据 ----------
        try:
            df = self._project.get_node_data(node_id)
            if not isinstance(df, pd.DataFrame):
                QtWidgets.QMessageBox.warning(
                    self, "数据类型不支持",
                    "当前模块系统仅支持 DataFrame 类型的输入数据。\n"
                    f"实际类型: {type(df).__name__}")
                return
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, "读取数据失败", str(e))
            return

        datas_info = node.metadata.get("datas_info", {})

        # ---------- 步骤 3：弹出参数对话框 ----------
        dialog = ModuleParamDialog(
            module.config,
            parent=self,
            title_prefix="参数配置 - ",
            input_node_name=node.display_name,
        )
        if dialog.exec() != QtWidgets.QDialog.Accepted:
            return

        user_params = dialog.get_params()

        # ---------- 步骤 4：执行处理（带进度回调） ----------
        self.statusbar.showMessage(f"正在运行: {module.module_name}...")

        def progress_callback(progress: float, msg: str):
            pct = int(progress * 100)
            self.statusbar.showMessage(f"[{pct}%] {msg}")
            QtWidgets.QApplication.processEvents()

        try:
            result_df = self._module_manager.run_module(
                processor,
                df=df,
                datas_info=datas_info,
                params=user_params,
                callBack=progress_callback,
            )

            if result_df is None:
                QtWidgets.QMessageBox.information(
                    self, "处理完成",
                    f"模块 '{module.module_name}' 执行完成，但未返回数据。")
                return

            # ---------- 步骤 5：保存结果为新 DataNode ----------
            if isinstance(result_df, dict):
                # 多输出模式（如 split_lines）：为每个 key 创建一个节点
                created_nodes = []
                for key, sub_df in result_df.items():
                    sub_node = self._project.create_process(
                        parent_ids=node_id,
                        processor=processor,
                        params={**user_params, "_output_key": key},
                        display_name=f"{node.display_name}_L{key}",
                    )
                    self._project.save_node_data(
                        sub_node.id, sub_df,
                        metadata={"datas_info": datas_info.copy()}
                    )
                    created_nodes.append(sub_node)

                self.project_panel.refresh()
                self.statusbar.showMessage(
                    f"处理完成: 已创建 {len(created_nodes)} 个节点", 5000)

                # 自动打开第一个新节点
                if created_nodes:
                    self._on_node_opened(created_nodes[0].id)

            else:
                # 单输出模式：创建单个节点
                # 支持 (DataFrame, extra_info_dict) 元组返回
                extra_info = {}
                if isinstance(result_df, tuple):
                    result_df, extra_info = result_df

                new_node = self._project.create_process(
                    parent_ids=node_id,
                    processor=processor,
                    params=user_params,
                    display_name=f"{node.display_name}_{processor}",
                )

                # 合并 metadata：datas_info + 函数返回的额外信息
                metadata = {"datas_info": datas_info.copy()}
                metadata.update(extra_info)

                self._project.save_node_data(
                    new_node.id, result_df,
                    metadata=metadata
                )

                self.project_panel.refresh()
                self.statusbar.showMessage(
                    f"处理完成: {new_node.display_name}", 5000)

                # 自动打开新节点
                self._on_node_opened(new_node.id)

        except Exception as e:
            QtWidgets.QMessageBox.critical(
                self, "处理失败",
                f"模块: {module.module_name}\n错误: {e}")
            import traceback
            traceback.print_exc()

    # ------------------------------------------------------------------
    # 杂项
    # ------------------------------------------------------------------

    def _on_about(self):
        QtWidgets.QMessageBox.about(
            self, f"关于 {APP_NAME}",
            f"<h2>{APP_NAME}</h2>"
            f"<p><b>版本:</b> {APP_VERSION}</p>"
            f"<p>航空瞬变电磁数据处理软件</p>"
            f"<p>基于 PySide6 + DAG 项目管理系统</p>")

    def _load_window_state(self):
        """恢复窗口位置和面板状态。"""
        geometry = self._settings.value("geometry")
        if geometry:
            self.restoreGeometry(geometry)
        state = self._settings.value("windowState")
        if state:
            self.restoreState(state)

    def closeEvent(self, event: QtGui.QCloseEvent):
        """退出前保存窗口状态。"""
        self._settings.setValue("geometry", self.saveGeometry())
        self._settings.setValue("windowState", self.saveState())
        event.accept()


# =============================================================================
# 入口
# =============================================================================

def main():
    """应用程序入口。"""
    # 强制 pyqtgraph 使用 PySide6
    os.environ["PYQTGRAPH_QT_LIB"] = "PySide6"

    app = QtWidgets.QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setOrganizationName(ORG_NAME)

    # 可选：加载全局样式表
    # app.setStyleSheet("""
    #     QMainWindow { background: #f5f5f5; }
    #     QDockWidget::title { background: #e0e0e0; padding: 6px; }
    # """)

    window = MainWindow()
    window.show()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
