"""
gui_module_dialog_pyside6.py
根据 JSON 参数描述自动生成 PySide6 参数调整对话框。

核心特性：
1. 自动过滤 input_data / ATEMData 类型参数（由框架注入）
2. 支持 int/float/bool/str/array/dict/path 等多种参数类型
3. 数组编辑器支持增删改，字典编辑器支持键值对编辑
4. 路径选择器自动区分文件/文件夹
5. 参数描述和更多说明以 tooltip 形式展示

使用方式：
    from views.gui_module_manager_pyside6 import get_manager
    from views.gui_module_dialog_pyside6 import ModuleParamDialog

    manager = get_manager()
    module = manager.get_module("atem_inversion1D_v2")
    dialog = ModuleParamDialog(module.config)
    if dialog.exec() == QDialog.Accepted:
        params = dialog.get_params()
"""

from typing import Dict, List, Any, Optional
from PySide6 import QtWidgets, QtCore


# ============================================================
# 子控件：数组编辑器
# ============================================================
class ArrayEditorWidget(QtWidgets.QWidget):
    """数组编辑器：支持添加/删除/编辑元素，每种元素类型一致"""

    def __init__(self, item_type: str = "float", parent=None):
        super().__init__(parent)
        self.item_type = item_type
        self._setup_ui()

    def _setup_ui(self):
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        # 列表显示
        self.list_widget = QtWidgets.QListWidget()
        self.list_widget.setMaximumHeight(120)
        layout.addWidget(self.list_widget)

        # 按钮栏
        btn_layout = QtWidgets.QHBoxLayout()
        self.add_btn = QtWidgets.QPushButton("+")
        self.del_btn = QtWidgets.QPushButton("-")
        self.clear_btn = QtWidgets.QPushButton("清空")
        btn_layout.addWidget(self.add_btn)
        btn_layout.addWidget(self.del_btn)
        btn_layout.addWidget(self.clear_btn)
        btn_layout.addStretch()
        layout.addLayout(btn_layout)

        self.add_btn.clicked.connect(self._add_item)
        self.del_btn.clicked.connect(self._del_item)
        self.clear_btn.clicked.connect(self._clear_items)

    def _add_item(self):
        defaults = {"int": "0", "float": "0.0", "str": ""}
        item = QtWidgets.QListWidgetItem(defaults.get(self.item_type, "0"))
        item.setFlags(item.flags() | QtCore.Qt.ItemFlag.ItemIsEditable)
        self.list_widget.addItem(item)
        self.list_widget.editItem(item)

    def _del_item(self):
        row = self.list_widget.currentRow()
        if row >= 0:
            self.list_widget.takeItem(row)

    def _clear_items(self):
        self.list_widget.clear()

    def set_value(self, value: list):
        self.list_widget.clear()
        for v in value:
            item = QtWidgets.QListWidgetItem(str(v))
            item.setFlags(item.flags() | QtCore.Qt.ItemFlag.ItemIsEditable)
            self.list_widget.addItem(item)

    def get_value(self) -> list:
        result = []
        for i in range(self.list_widget.count()):
            text = self.list_widget.item(i).text()
            try:
                if self.item_type == "int":
                    result.append(int(text))
                elif self.item_type == "float":
                    result.append(float(text))
                else:
                    result.append(text)
            except ValueError:
                result.append(text)
        return result


# ============================================================
# 子控件：字典编辑器
# ============================================================
class DictEditorWidget(QtWidgets.QWidget):
    """字典编辑器：键值对表格"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._setup_ui()

    def _setup_ui(self):
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        self.table = QtWidgets.QTableWidget()
        self.table.setColumnCount(2)
        self.table.setHorizontalHeaderLabels(["键", "值"])
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setMaximumHeight(120)
        layout.addWidget(self.table)

        btn_layout = QtWidgets.QHBoxLayout()
        self.add_btn = QtWidgets.QPushButton("+")
        self.del_btn = QtWidgets.QPushButton("-")
        btn_layout.addWidget(self.add_btn)
        btn_layout.addWidget(self.del_btn)
        btn_layout.addStretch()
        layout.addLayout(btn_layout)

        self.add_btn.clicked.connect(self._add_row)
        self.del_btn.clicked.connect(self._del_row)

    def _add_row(self):
        row = self.table.rowCount()
        self.table.insertRow(row)
        self.table.setItem(row, 0, QtWidgets.QTableWidgetItem(""))
        self.table.setItem(row, 1, QtWidgets.QTableWidgetItem(""))

    def _del_row(self):
        row = self.table.currentRow()
        if row >= 0:
            self.table.removeRow(row)

    def set_value(self, value: dict):
        self.table.setRowCount(0)
        for k, v in value.items():
            row = self.table.rowCount()
            self.table.insertRow(row)
            self.table.setItem(row, 0, QtWidgets.QTableWidgetItem(str(k)))
            self.table.setItem(row, 1, QtWidgets.QTableWidgetItem(str(v)))

    def get_value(self) -> dict:
        result = {}
        for row in range(self.table.rowCount()):
            key_item = self.table.item(row, 0)
            val_item = self.table.item(row, 1)
            if key_item and val_item:
                key = key_item.text()
                val = val_item.text()
                # 尝试解析数值
                try:
                    val = int(val)
                except ValueError:
                    try:
                        val = float(val)
                    except ValueError:
                        pass
                result[key] = val
        return result


# ============================================================
# 子控件：路径选择器
# ============================================================
class PathSelectorWidget(QtWidgets.QWidget):
    """路径选择器（文件或文件夹），含文本框 + 浏览按钮"""

    def __init__(self, path_type: str = "file", parent=None):
        super().__init__(parent)
        self.path_type = path_type
        self._setup_ui()

    def _setup_ui(self):
        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        self.line_edit = QtWidgets.QLineEdit()
        layout.addWidget(self.line_edit, stretch=1)

        self.browse_btn = QtWidgets.QPushButton("浏览...")
        self.browse_btn.setMaximumWidth(60)
        self.browse_btn.clicked.connect(self._browse)
        layout.addWidget(self.browse_btn)

    def _browse(self):
        if self.path_type == "folder":
            path = QtWidgets.QFileDialog.getExistingDirectory(self, "选择文件夹")
        else:
            path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "选择文件")
        if path:
            self.line_edit.setText(path)

    def set_value(self, value: str):
        self.line_edit.setText(str(value) if value is not None else "")

    def get_value(self) -> str:
        return self.line_edit.text()


# ============================================================
# 主对话框：参数编辑
# ============================================================
class ModuleParamDialog(QtWidgets.QDialog):
    """
    根据 JSON 参数描述自动生成参数调整对话框。
    自动过滤 input_data 和 ATEMData 类型的参数。
    """

    def __init__(
        self,
        module_config: dict,
        parent=None,
        title_prefix: str = "",
        input_node_name: str = "",
    ):
        super().__init__(parent)
        self.module_config = module_config
        self.module_name = module_config.get("module_name", "未命名模块")
        self.module_id = module_config.get("module_id", "unknown")
        self.all_parameters = module_config.get("parameters", {})

        # 过滤掉 input_data 和 ATEMData 类型
        self.ui_parameters = {
            k: v
            for k, v in self.all_parameters.items()
            if k != "input_data" and v.get("type") != "ATEMData"
        }

        self.param_widgets: Dict[str, QtWidgets.QWidget] = {}
        self._setup_ui(title_prefix, input_node_name)

    def _setup_ui(self, title_prefix: str, input_node_name: str):
        title = (
            f"{title_prefix}{self.module_name}"
            if title_prefix
            else self.module_name
        )
        self.setWindowTitle(title)
        self.setMinimumWidth(520)
        self.setMinimumHeight(350)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setSpacing(10)

        # ===== 模块信息头 =====
        header = QtWidgets.QGroupBox("模块信息")
        header_layout = QtWidgets.QVBoxLayout(header)
        header_layout.setSpacing(4)

        name_label = QtWidgets.QLabel(
            f"<b>{self.module_name}</b> "
            f"<span style='color:gray'>(v{self.module_config.get('version', '1.0')})</span>"
        )
        name_label.setStyleSheet("font-size: 14px;")
        header_layout.addWidget(name_label)

        desc = self.module_config.get("description", "")
        if desc:
            header_layout.addWidget(QtWidgets.QLabel(desc))

        author = self.module_config.get("author", "")
        if author:
            header_layout.addWidget(
                QtWidgets.QLabel(f"<span style='color:gray'>作者: {author}</span>")
            )

        if input_node_name:
            header_layout.addWidget(
                QtWidgets.QLabel(
                    f"<span style='color:blue'>输入数据节点: {input_node_name}</span>"
                )
            )

        layout.addWidget(header)

        # ===== 参数表单（可滚动区域） =====
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)

        form_container = QtWidgets.QWidget()
        form_layout = QtWidgets.QFormLayout(form_container)
        form_layout.setLabelAlignment(QtCore.Qt.AlignmentFlag.AlignRight)
        form_layout.setFieldGrowthPolicy(
            QtWidgets.QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow
        )
        form_layout.setSpacing(8)
        form_layout.setVerticalSpacing(10)

        for name, config in self.ui_parameters.items():
            widget = self._create_param_widget(name, config)
            self.param_widgets[name] = widget

            # 标签：描述 + 参数名
            label_text = config.get("description", name)
            unit = config.get("unit", "")
            if unit:
                label_text += f" [{unit}]"

            label = QtWidgets.QLabel(label_text)
            tooltip_parts = [f"参数名: {name}"]
            more_info = config.get("more_info", "")
            if more_info:
                tooltip_parts.append(more_info)
            default_val = config.get("value")
            if default_val is not None:
                tooltip_parts.append(f"默认值: {default_val}")
            label.setToolTip("\n".join(tooltip_parts))

            form_layout.addRow(label, widget)

        scroll.setWidget(form_container)
        layout.addWidget(scroll, stretch=1)

        # ===== 按钮 =====
        btn_layout = QtWidgets.QHBoxLayout()
        btn_layout.addStretch()

        self.btn_run = QtWidgets.QPushButton("运行")
        self.btn_run.setDefault(True)
        self.btn_run.setStyleSheet(
            "QPushButton { padding: 6px 24px; font-weight: bold; font-size: 13px; }"
        )
        self.btn_cancel = QtWidgets.QPushButton("取消")

        self.btn_run.clicked.connect(self.accept)
        self.btn_cancel.clicked.connect(self.reject)

        btn_layout.addWidget(self.btn_run)
        btn_layout.addWidget(self.btn_cancel)
        layout.addLayout(btn_layout)

    def _create_param_widget(self, name: str, config: dict) -> QtWidgets.QWidget:
        ptype = config.get("type", "str")
        default_value = config.get("value")

        # ---- int ----
        if ptype == "int":
            spin = QtWidgets.QSpinBox()
            spin.setRange(config.get("min", -999999), config.get("max", 999999))
            if default_value is not None:
                spin.setValue(default_value)
            return spin

        # ---- float ----
        elif ptype == "float":
            spin = QtWidgets.QDoubleSpinBox()
            spin.setRange(config.get("min", -1e12), config.get("max", 1e12))
            spin.setDecimals(config.get("decimals", 2))
            if default_value is not None:
                spin.setValue(default_value)
            return spin

        # ---- bool ----
        elif ptype == "bool":
            cb = QtWidgets.QCheckBox()
            if default_value is not None:
                cb.setChecked(default_value)
            return cb

        # ---- array ----
        elif ptype == "array":
            editor = ArrayEditorWidget(item_type=config.get("item_type", "float"))
            if isinstance(default_value, list):
                editor.set_value(default_value)
            return editor

        # ---- dict ----
        elif ptype == "dict":
            editor = DictEditorWidget()
            if isinstance(default_value, dict):
                editor.set_value(default_value)
            return editor

        # ---- str with path ----
        elif ptype == "str" and config.get("is_path"):
            path_type = config.get("path_type", "file")
            selector = PathSelectorWidget(path_type=path_type)
            if default_value is not None:
                selector.set_value(default_value)
            return selector

        # ---- str (default) ----
        else:
            line = QtWidgets.QLineEdit()
            if default_value is not None:
                line.setText(str(default_value))
            return line

    def get_params(self) -> Dict[str, Any]:
        """收集所有参数值，返回参数字典"""
        result = {}
        for name, widget in self.param_widgets.items():
            result[name] = self._get_widget_value(widget)
        return result

    def _get_widget_value(self, widget: QtWidgets.QWidget) -> Any:
        if isinstance(widget, QtWidgets.QSpinBox):
            return widget.value()
        elif isinstance(widget, QtWidgets.QDoubleSpinBox):
            return widget.value()
        elif isinstance(widget, QtWidgets.QCheckBox):
            return widget.isChecked()
        elif isinstance(widget, QtWidgets.QLineEdit):
            text = widget.text()
            # 尝试解析为 Python 对象
            try:
                return eval(text)
            except Exception:
                return text
        elif isinstance(widget, ArrayEditorWidget):
            return widget.get_value()
        elif isinstance(widget, DictEditorWidget):
            return widget.get_value()
        elif isinstance(widget, PathSelectorWidget):
            return widget.get_value()
        else:
            # 兜底：尝试找子控件中的 QLineEdit
            line = widget.findChild(QtWidgets.QLineEdit)
            if line:
                return line.text()
            return None


# ============================================================
# 模块选择对话框
# ============================================================
class ModuleSelectionDialog(QtWidgets.QDialog):
    """模块选择对话框（从所有可用模块中选择一个）"""

    def __init__(self, module_list: List[tuple], parent=None):
        """
        module_list: [(module_id, module_name, description), ...]
        """
        super().__init__(parent)
        self.module_list = module_list
        self.selected_id: Optional[str] = None
        self._setup_ui()

    def _setup_ui(self):
        self.setWindowTitle("选择处理模块")
        self.setMinimumSize(450, 350)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setSpacing(8)

        # 搜索框
        search_layout = QtWidgets.QHBoxLayout()
        search_layout.addWidget(QtWidgets.QLabel("搜索:"))
        self.search_edit = QtWidgets.QLineEdit()
        self.search_edit.setPlaceholderText("输入模块名称搜索...")
        self.search_edit.textChanged.connect(self._filter_list)
        search_layout.addWidget(self.search_edit)
        layout.addLayout(search_layout)

        # 模块列表
        self.list_widget = QtWidgets.QListWidget()
        for module_id, name, desc in self.module_list:
            item = QtWidgets.QListWidgetItem(name)
            item.setData(QtCore.Qt.ItemDataRole.UserRole, module_id)
            item.setToolTip(desc or "")
            self.list_widget.addItem(item)

        self.list_widget.itemDoubleClicked.connect(self._on_double_click)
        self.list_widget.itemSelectionChanged.connect(self._on_selection_changed)
        layout.addWidget(self.list_widget, stretch=1)

        # 描述标签
        self.desc_label = QtWidgets.QLabel("请选择一个模块")
        self.desc_label.setWordWrap(True)
        self.desc_label.setStyleSheet("color: gray; padding: 4px;")
        layout.addWidget(self.desc_label)

        # 按钮
        btn_layout = QtWidgets.QHBoxLayout()
        btn_layout.addStretch()
        self.btn_ok = QtWidgets.QPushButton("确定")
        self.btn_cancel = QtWidgets.QPushButton("取消")
        self.btn_ok.setEnabled(False)
        self.btn_ok.clicked.connect(self.accept)
        self.btn_cancel.clicked.connect(self.reject)
        btn_layout.addWidget(self.btn_ok)
        btn_layout.addWidget(self.btn_cancel)
        layout.addLayout(btn_layout)

    def _filter_list(self, text: str):
        text = text.lower()
        for i in range(self.list_widget.count()):
            item = self.list_widget.item(i)
            module_id = item.data(QtCore.Qt.ItemDataRole.UserRole)
            item_text = item.text().lower()
            item.setHidden(
                text not in item_text and text not in module_id.lower()
            )

    def _on_selection_changed(self):
        items = self.list_widget.selectedItems()
        if items:
            self.selected_id = items[0].data(QtCore.Qt.ItemDataRole.UserRole)
            for module_id, name, desc in self.module_list:
                if module_id == self.selected_id:
                    self.desc_label.setText(
                        f"<b>{name}</b><br><span style='color:gray'>{desc or ''}</span>"
                    )
                    break
            self.btn_ok.setEnabled(True)
        else:
            self.btn_ok.setEnabled(False)

    def _on_double_click(self, item: QtWidgets.QListWidgetItem):
        self.selected_id = item.data(QtCore.Qt.ItemDataRole.UserRole)
        self.accept()

    def get_selected_id(self) -> Optional[str]:
        return self.selected_id
