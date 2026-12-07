import json
from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, 
    QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox,
    QCheckBox, QPushButton, QTableWidget, QTableWidgetItem,
    QDialogButtonBox, QMessageBox, QFileDialog, QScrollArea,
    QWidget, QFormLayout, QGroupBox, QTabWidget, QTextEdit,
    QProgressBar, QSplitter,QListWidget, QListWidgetItem
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal


class ArrayEditor(QWidget):
    """数组类型参数编辑器"""
    def __init__(self, param_config: dict, parent=None):
        super().__init__(parent)
        self.config = param_config
        self.item_type = param_config.get("item_type", "float")
        self.setup_ui()
        self.set_value(param_config.get("value", []))
    def setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        
        # 表格编辑
        self.table = QTableWidget()
        self.table.setColumnCount(1)
        self.table.setHorizontalHeaderLabels(["值"])
        self.table.horizontalHeader().setStretchLastSection(True)
        
        # 按钮
        btn_layout = QHBoxLayout()
        add_btn = QPushButton("+")
        add_btn.setToolTip("添加元素")
        add_btn.clicked.connect(self.add_item)
        
        del_btn = QPushButton("-")
        del_btn.setToolTip("删除选中")
        del_btn.clicked.connect(self.del_item)
        
        clear_btn = QPushButton("清空")
        clear_btn.clicked.connect(self.clear_all)
        
        btn_layout.addWidget(add_btn)
        btn_layout.addWidget(del_btn)
        btn_layout.addWidget(clear_btn)
        btn_layout.addStretch()
        
        layout.addWidget(self.table)
        layout.addLayout(btn_layout)
    
    def set_value(self, values: list):
        self.table.setRowCount(len(values))
        for i, v in enumerate(values):
            item = QTableWidgetItem(str(v))
            self.table.setItem(i, 0, item)
    
    def get_value(self) -> list:
        values = []
        for row in range(self.table.rowCount()):
            item = self.table.item(row, 0)
            if item:
                text = item.text().strip()
                if text:
                    try:
                        if self.item_type == "float":
                            values.append(float(text))
                        elif self.item_type == "int":
                            values.append(int(text))
                        else:
                            values.append(text)
                    except ValueError:
                        pass  # 忽略无效输入
        return values
    
    def add_item(self):
        row = self.table.rowCount()
        self.table.setRowCount(row + 1)
        # 默认值
        default = "0.0" if self.item_type == "float" else "0"
        self.table.setItem(row, 0, QTableWidgetItem(default))
        self.table.editItem(self.table.item(row, 0))
    
    def del_item(self):
        current = self.table.currentRow()
        if current >= 0:
            self.table.removeRow(current)
    
    def clear_all(self):
        self.table.setRowCount(0)

class NestedDictEditor(QWidget):
    """递归渲染嵌套字典（修复版）"""
    def __init__(self, data: dict, parent=None, depth=0):
        super().__init__(parent)
        self.depth = depth
        layout = QVBoxLayout(self)
        layout.setContentsMargins(depth * 20, 0, 0, 0)
        layout.setSpacing(5)
        
        self.editors = {}
        
        for key, value in data.items():
            if isinstance(value, dict):
                # 子字典：创建可折叠的组
                group = QGroupBox(f"{key}:")
                group_layout = QVBoxLayout(group)
                sub_editor = NestedDictEditor(value, depth=depth+1)
                group_layout.addWidget(sub_editor)
                self.editors[key] = sub_editor
                layout.addWidget(group)
            else:
                # 叶子节点：创建带标签的输入框
                hbox = QHBoxLayout()
                hbox.addWidget(QLabel(f"{key}:"))
                editor = self._create_editor(value)
                hbox.addWidget(editor, stretch=1)
                self.editors[key] = editor
                layout.addLayout(hbox)
    
    def get_value(self):
        """递归收集值，保持原始类型"""
        result = {}
        for key, editor in self.editors.items():
            if isinstance(editor, NestedDictEditor):
                result[key] = editor.get_value()
            else:
                result[key] = self._get_editor_value(editor)
        return result

    def _create_editor(self, value):
        """根据值的类型创建对应的编辑器"""
        if isinstance(value, bool):
            editor = QCheckBox()
            editor.setChecked(value)
            return editor
            
        elif isinstance(value, int):
            editor = QSpinBox()
            editor.setRange(-999999, 999999)
            editor.setValue(value)
            return editor
            
        elif isinstance(value, float):
            editor = QDoubleSpinBox()
            editor.setDecimals(6)
            editor.setRange(-1e20, 1e20)
            editor.setValue(value)
            return editor
            
        else:
            # 字符串或其他类型
            editor = QLineEdit()
            editor.setText(str(value))
            return editor
        
    def _get_editor_value(self, editor):
        """根据编辑器类型获取值，并转换回原始类型"""
        if isinstance(editor, QCheckBox):
            return editor.isChecked()
            
        elif isinstance(editor, QSpinBox):
            return editor.value()  # 返回 int
            
        elif isinstance(editor, QDoubleSpinBox):
            return editor.value()  # 返回 float
            
        elif isinstance(editor, QLineEdit):
            text = editor.text()
            # 尝试转换回数值类型
            try:
                if '.' in text:
                    return float(text)
                else:
                    return int(text)
            except ValueError:
                # 转换失败，保持字符串
                return text
        else:
            # 未知类型，尝试转字符串
            return str(editor)

class InversionDialog(QDialog):
    """通用任务调用对话框"""
    # 信号 
    run_finished = pyqtSignal(bool, str)  # (success, message)
    def __init__(self, workspace, inversion_manager, parent=None):
        super().__init__(parent)
        self.workspace = workspace
        self.inv_manager = inversion_manager
        self.selected_data = None
        self.selected_module = None
        self.param_editors = {}  # {param_name: editor_widget}
        self.setWindowTitle("任务模块调用")
        self.resize(900, 700)
        self.setup_ui()
    
    def setup_ui(self):
        layout = QVBoxLayout(self)
        
        # === 步骤1: 选择模块（最顶层）===
        module_group = QGroupBox("步骤1: 选择处理模块")
        module_layout = QVBoxLayout(module_group)
        
        # 模块选择
        select_layout = QHBoxLayout()
        select_layout.addWidget(QLabel("模块:"))
        
        self.module_combo = QComboBox()
        self.module_combo.setMinimumWidth(350)
        self.populate_modules()
        self.module_combo.currentIndexChanged.connect(self.on_module_changed) #切换模块时，动态生成参数编辑界面
        select_layout.addWidget(self.module_combo, stretch=1)
        
        module_layout.addLayout(select_layout)
        
        # 模块描述（独立一行，更清晰）
        self.module_desc = QLabel("请选择处理模块")
        self.module_desc.setWordWrap(True)
        self.module_desc.setStyleSheet("color: #666; padding: 5px; background: #f5f5f5; border-radius: 3px;")
        module_layout.addWidget(self.module_desc)
        
        layout.addWidget(module_group)
        
        # === 步骤2: 参数配置（动态生成，包含数据选择）===
        self.param_group = QGroupBox("步骤2: 配置参数")
        param_main_layout = QVBoxLayout(self.param_group)
        
        # 使用滚动区域容纳参数
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMinimumHeight(350)
        scroll.setMaximumHeight(500)
        
        self.param_container = QWidget()
        self.param_layout = QFormLayout(self.param_container)
        self.param_layout.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.param_layout.setSpacing(10)  # 行间距
        self.param_layout.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        
        scroll.setWidget(self.param_container)
        param_main_layout.addWidget(scroll)
        
        # 参数操作按钮（底部）
        btn_layout = QHBoxLayout()
        btn_layout.addStretch()
        
        btn_layout.addSpacing(20)
        
        reset_btn = QPushButton("恢复默认")
        reset_btn.clicked.connect(self.reset_params)
        btn_layout.addWidget(reset_btn)
        
        param_main_layout.addLayout(btn_layout)
        
        layout.addWidget(self.param_group, stretch=1)
        
        # === 步骤3: 执行 ===
        run_group = QGroupBox("步骤3: 执行任务")
        run_layout = QVBoxLayout(run_group)
        
        # 输出设置（简化）
        out_layout = QHBoxLayout()
        out_layout.addWidget(QLabel("输出到:"))
        
        self.output_path = QLineEdit()
        self.output_path.setPlaceholderText("默认: 工区目录/results/")
        out_layout.addWidget(self.output_path, stretch=1)
        
        out_browse_btn = QPushButton("浏览...")
        out_browse_btn.clicked.connect(self.select_output)
        out_layout.addWidget(out_browse_btn)
        
        run_layout.addLayout(out_layout)
        
        # 进度和日志
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setTextVisible(True)
        run_layout.addWidget(self.progress)
        
        # 折叠式日志（点击展开/收起）
        self.log_header = QPushButton("▼ 运行日志")
        self.log_header.setCheckable(True)
        self.log_header.toggled.connect(self.toggle_log)
        run_layout.addWidget(self.log_header)
        
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setMaximumHeight(0)  # 默认折叠
        self.log_text.setMinimumHeight(0)
        run_layout.addWidget(self.log_text)
        
        # 运行按钮（醒目）
        self.run_btn = QPushButton("▶ 开始运行")
        self.run_btn.setStyleSheet("""
            QPushButton {
                font-size: 16px; 
                padding: 12px;
                background-color: #4CAF50;
                color: white;
                border-radius: 5px;
            }
            QPushButton:hover { background-color: #45a049; }
            QPushButton:disabled { background-color: #cccccc; }
        """)
        self.run_btn.clicked.connect(self.run_module_task)
        run_layout.addWidget(self.run_btn)
        
        layout.addWidget(run_group)
        
        # 底部取消按钮（缩小，次要操作）
        cancel_layout = QHBoxLayout()
        cancel_layout.addStretch()
        cancel_btn = QPushButton("取消")
        cancel_btn.setFlat(True)  # 扁平样式，不突出
        cancel_btn.clicked.connect(self.reject)
        cancel_layout.addWidget(cancel_btn)
        layout.addLayout(cancel_layout)

    def toggle_log(self, checked):
        """展开/收起日志"""
        if checked:
            self.log_text.setMaximumHeight(150)
            self.log_text.setMinimumHeight(100)
            self.log_header.setText("▲ 运行日志")
        else:
            self.log_text.setMaximumHeight(0)
            self.log_text.setMinimumHeight(0)
            self.log_header.setText("▼ 运行日志")

    def populate_modules(self):
        """填充模块下拉菜单"""
        modules = self.inv_manager.get_module_list()
        for module_id, name, desc in modules:
            self.module_combo.addItem(f"{name} ({module_id})", module_id)

    def on_module_changed(self, index):
        """切换模块时，动态生成参数编辑界面"""
        module_id = self.module_combo.currentData()
        module = self.inv_manager.get_module(module_id)
        if not module:
            return
        self.selected_module = module
        # 更新描述
        self.module_desc.setText(
            f"<b>{module.module_name}</b> v{module.version}<br>"
            f"{module.description}"
        )
        
        # 清空旧参数
        while self.param_layout.rowCount() > 0:
            self.param_layout.removeRow(0)
        self.param_editors.clear()
        
        # 创建新参数编辑器
        for param_name, config in module.parameters.items():
            editor = self.create_param_editor(param_name, config)
            label_text = f"<b>{param_name}</b><br><small>{config.get('description', '')}</small>"
            self.param_layout.addRow(QLabel(label_text), editor)
            self.param_editors[param_name] = editor
    
    def create_param_editor(self, param_name: str, config: dict) -> QWidget:
        """根据配置创建对应的编辑器"""
        param_type = config.get("type")
        print(f"创建参数编辑器：{param_name} ({param_type})")
        if param_type == "int":
            spin = QSpinBox()
            spin.setRange(config.get("min", -999999), config.get("max", 999999))
            spin.setValue(config.get("value", 0))
            return spin
        elif param_type == "float":
            spin = QDoubleSpinBox()
            spin.setRange(config.get("min", -1e20), config.get("max", 1e20))
            spin.setDecimals(config.get("decimals", 6))
            spin.setValue(config.get("value", 0.0))
            # 允许科学计数法输入
            spin.setStepType(QDoubleSpinBox.StepType.AdaptiveDecimalStepType)
            return spin
        elif param_type == "bool":
            check = QCheckBox("启用")
            check.setChecked(config.get("value", False))
            return check
        elif param_type == "str":
            # 如果有选项，用下拉框
            if "options" in config:
                combo = QComboBox()
                combo.addItems(config["options"])
                combo.setCurrentText(config.get("value", ""))
                return combo
            else:
                line = QLineEdit()
                line.setText(str(config.get("value", "")))
                # 如果是路径类型
                if config.get("is_path"):
                    btn = QPushButton("浏览...")
                    btn.clicked.connect(lambda: self.browse_path(line, config.get("path_type")))
                    
                    container = QWidget()
                    hbox = QHBoxLayout(container)
                    hbox.setContentsMargins(0, 0, 0, 0)
                    hbox.addWidget(line, stretch=1)
                    hbox.addWidget(btn)
                    return container
                return line
        elif param_type == "array":
            return ArrayEditor(config)
        elif param_type == "ATEMData":
            # 从工区选择数据
            data_group = QGroupBox(f"选择: {param_name}")
            data_group.setProperty("param_type", "ATEMData")  # 标记类型
            data_group.param_name = param_name  # 存储参数名
            
            data_layout = QHBoxLayout(data_group)
            data_label = QLabel("未选择数据")
            data_label.setWordWrap(True)
            data_layout.addWidget(data_label, stretch=1)
            
            select_data_btn = QPushButton("选择数据...")
            # 关键：传递参数名给 select_data
            select_data_btn.clicked.connect(lambda checked, name=param_name: self.select_data(name))
            data_layout.addWidget(select_data_btn)
            
            # 将 label 引用存储在 group 上，方便后续更新
            data_group.data_label = data_label
            # 存储数据对象的容器
            data_group.selected_objects = []
            
            return data_group
        elif param_type == "dict":
            return NestedDictEditor(config.get("value"))
        # 默认
        print(f"未知参数类型：{param_type}, 使用 QLineEdit")
        line = QLineEdit()
        line.setText(str(config.get("value", "")))
        return line
    def select_data(self, param_name):
        """从工区选择数据文件（多选，返回数据对象列表）"""
        if not self.workspace:
            QMessageBox.warning(self, "错误", "未打开工区")
            return
        
        # 显示工区中的数据列表
        dialog = QDialog(self)
        dialog.setWindowTitle("选择数据（可多选）")
        dialog.resize(400, 300)
        layout = QVBoxLayout(dialog)
        
        # 提示标签
        hint_label = QLabel("提示：按住 Ctrl 或 Shift 键可选择多个数据")
        hint_label.setStyleSheet("color: gray; font-size: 10px;")
        layout.addWidget(hint_label)
        
        list_widget = QListWidget()
        # 设置为多选模式
        list_widget.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        
        for name in self.workspace.file_list:
            item = QListWidgetItem(name)
            # 可以在这里添加图标或颜色标识数据状态
            list_widget.addItem(item)
        
        layout.addWidget(list_widget)
        
        # 按钮布局
        btn_layout = QHBoxLayout()
        select_all_btn = QPushButton("全选")
        select_all_btn.clicked.connect(list_widget.selectAll)
        btn_layout.addWidget(select_all_btn)
        clear_btn = QPushButton("清空")
        clear_btn.clicked.connect(list_widget.clearSelection)
        btn_layout.addWidget(clear_btn)
        btn_layout.addStretch()
        ok_btn = QPushButton("确定")
        ok_btn.clicked.connect(dialog.accept)
        btn_layout.addWidget(ok_btn)
        cancel_btn = QPushButton("取消")
        cancel_btn.clicked.connect(dialog.reject)
        btn_layout.addWidget(cancel_btn)
        layout.addLayout(btn_layout)
        
        # === 根据参数名找到对应的控件并更新 ===
        if dialog.exec() == QDialog.DialogCode.Accepted:
            selected_items = list_widget.selectedItems()
            
            if not selected_items:
                QMessageBox.information(self, "提示", "未选择任何数据")
                return
            
            # 获取数据对象列表
            selected_objects = []
            selected_names = []
            
            for item in selected_items:
                name = item.text()
                data_obj = self.workspace.get_data(name)
                if data_obj:
                    selected_objects.append(data_obj)
                    selected_names.append(name)
            
            # === 关键：根据参数名找到对应的控件并更新 ===
            if param_name in self.param_editors:
                widget = self.param_editors[param_name]
                if hasattr(widget, 'data_label'):
                    # 更新显示文本
                    if len(selected_names) == 1:
                        display_text = f"已选择: {selected_names[0]}\n共 1 个数据"
                    else:
                        display_text = f"已选择 {len(selected_names)} 个数据:\n" + \
                                    ", ".join(selected_names[:3])
                        if len(selected_names) > 3:
                            display_text += f" ... 等共 {len(selected_names)} 个"
                    
                    widget.data_label.setText(display_text)
                    widget.data_label.setToolTip("\n".join(selected_names))
                    # 存储数据对象到控件上
                    widget.selected_objects = selected_objects
            
            return selected_objects
        return None
    
    def browse_path(self, line_edit: QLineEdit, path_type: str):
        """浏览选择路径"""
        if path_type == "folder":
            path = QFileDialog.getExistingDirectory(self, "选择目录")
        else:
            path, _ = QFileDialog.getOpenFileName(self, "选择文件")
        
        if path:
            line_edit.setText(path)
    
    def reset_params(self):
        """恢复默认值"""
        self.on_module_changed(self.module_combo.currentIndex())
    
    def select_output(self):
        """选择输出目录"""
        path = QFileDialog.getExistingDirectory(self, "选择输出目录", self.output_path.text())
        if path:
            self.output_path.setText(path)
    
    def get_current_params(self) -> dict:
        """收集当前所有参数值"""
        params = {}
        for param_name, editor in self.param_editors.items():
            # 检查是否为自定义数据选择器
            if hasattr(editor, 'get_value') and callable(getattr(editor, 'get_value')):
                params[param_name] = editor.get_value()
            elif isinstance(editor, QGroupBox) and hasattr(editor, 'selected_objects'):
                # 检查是否必须选择
                config = self.selected_module.config['parameters'][param_name]
                is_required = config.get('required', True)
                if not editor.selected_objects and is_required:
                    raise ValueError(f"必须选择参数: {param_name} ({config.get('description', '')})")
                params[param_name] = editor.selected_objects
            elif isinstance(editor, QSpinBox):
                params[param_name] = editor.value()
            elif isinstance(editor, QDoubleSpinBox):
                params[param_name] = editor.value()
            elif isinstance(editor, QCheckBox):
                params[param_name] = editor.isChecked()
            elif isinstance(editor, QComboBox):
                params[param_name] = editor.currentText()
            elif isinstance(editor, QLineEdit):
                params[param_name] = editor.text()
            elif isinstance(editor, ArrayEditor):
                params[param_name] = editor.get_value()
            elif isinstance(editor, QWidget) and editor.layout():
                # 路径类型（容器widget）
                line = editor.findChild(QLineEdit)
                if line:
                    params[param_name] = line.text()
            else:
                print(f"未知编辑器类型：param_name:{param_name}, editor:{type(editor)}")
        return params
    
    def run_module_task(self):
        """执行任务"""
        module_id = self.module_combo.currentData()
        params = self.get_current_params()
        print(f"执行模块 {module_id} 的任务...")
        # 添加输出路径到参数
        params["output_folder"] = self.output_path.text()
        
        # 验证
        print(f"验证模块 {module_id} 的参数...")
        module = self.inv_manager.get_module(module_id)
        ok, msg = module.validate_params(params)
        if not ok:
            QMessageBox.critical(self, "参数错误", msg)
            return
        
        # 禁用界面
        self.run_btn.setEnabled(False)
        self.run_btn.setText("运行中...")
        
        # ============================================================
        # 需要 GUI 交互的模块必须在主线程执行，不能放到 QThread 里
        # ============================================================
        if module_id in ("mask_invalid_v1",):
            self._run_module_in_main_thread(module_id, params)
            return
        
        # 获取数据路径
        data_obj = self.workspace.get_data(self.selected_data)
        data_path = data_obj.path if data_obj else None
        
        # 启动工作线程（防止界面卡死）
        self.worker = InversionWorker(
            self.inv_manager, module_id, data_path, self.workspace, params
        )
        self.worker.progress.connect(self.update_progress)
        self.worker.log.connect(self.append_log)
        self.worker.finished.connect(self.on_run_finished)
        self.worker.start()
    
    def _run_module_in_main_thread(self, module_id: str, params: dict):
        """在主线程执行需要 GUI 交互的模块"""
        try:
            def callBack(progress, msg):
                self.progress.setValue(int(progress * 100))
                self.append_log(msg)

            success = self.inv_manager.run_module(
                module_id=module_id,
                workspace=self.workspace,
                callBack=callBack,
                params=params,
            )
            self.on_run_finished(success, "任务成功完成" if success else "任务执行失败")
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.on_run_finished(False, f"错误: {str(e)}")
    
    def update_progress(self, value: int):
        self.progress.setValue(value)
    
    def append_log(self, message: str):
        self.log_text.append(message)
        # 自动滚动到底部
        scrollbar = self.log_text.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())
    
    def on_run_finished(self, success: bool, message: str):
        self.run_btn.setEnabled(True)
        self.run_btn.setText("▶ 开始任务")
        
        if success:
            QMessageBox.information(self, "完成", message)
            self.run_finished.emit(True, message)
        else:
            QMessageBox.critical(self, "失败", message)
            self.run_finished.emit(False, message)


class InversionWorker(QThread):
    """后台运行任务，防止界面卡死"""
    
    progress = pyqtSignal(int)
    log = pyqtSignal(str)
    finished = pyqtSignal(bool, str)
    
    def __init__(self, manager, module_id, data_path, workspace, params, **kwargs):
        super().__init__()
        self.manager = manager
        self.module_id = module_id
        self.data_path = data_path
        self.params = params
        self.workspace = workspace

    def run(self):
        try:
            self.log.emit(f"(Worker)开始任务: {self.module_id}")
            # 模拟进度
            for i in range(0, 101, 10):
                self.progress.emit(i)
                self.msleep(100)            
            def callBack(progress, msg):
                self.progress.emit(int(progress * 100))
                self.log.emit(msg)

            success = self.manager.run_module(
                module_id =self.module_id, 
                workspace=self.workspace,    # ← 明确指定
                callBack=callBack,             # ← 明确指定
                params=self.params, 
            )
            print(f"任务完成: {success}")
            if success:
                self.finished.emit(True, "任务成功完成")
            else:
                self.finished.emit(False, "任务执行失败")
        except Exception as e:
            self.finished.emit(False, f"错误: {str(e)}")

if __name__ == "__main__":
    print(f"filename:{__file__}")
    pass