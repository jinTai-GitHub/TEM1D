from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QMessageBox,QDialogButtonBox,
    QLabel, QLineEdit, QPushButton, QFileDialog
)
from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, 
    QLineEdit, QPushButton, QTabWidget, QWidget,
    QTableWidget, QTableWidgetItem, QMessageBox,
    QDialogButtonBox, QHeaderView
)
import os,sys
import json

class ValidationError(Exception):
    """验证错误基类"""
    pass


class AddItemDialog(QDialog):
    """
    通用添加项对话框
    支持：选择文件 或 选择文件夹 + 输入显示名称
    """
    
    # 选择模式常量
    MODE_FILE = "file"
    MODE_FOLDER = "folder"
    
    def __init__(self, parent=None, 
                 dialog_title="添加项目",
                 window_title="选择项目",
                 mode=MODE_FILE,
                 name_label="显示名称:",
                 name_placeholder="请输入名称",
                 file_filter="All Files (*)",
                 default_path="",
                 default_name="",
                 ):
        """
        Args:
            parent: 父窗口
            dialog_title: 对话框标题
            window_title: 文件选择窗口的标题
            mode: "file" 或 "folder"
            name_label: 名称输入框的标签
            name_placeholder: 名称输入框的提示文本
            file_filter: 文件过滤器（仅mode="file"时有效）
            default_path: 默认路径
            default_name: 默认名称
        """
        super().__init__(parent)
        
        self.setWindowTitle(dialog_title)
        self.resize(500, 150)
        
        self.mode = mode
        self.window_title = window_title
        self.file_filter = file_filter
        self.default_path = default_path
        self.default_name = default_name
        
        self.selected_path = ""
        
        self.setup_ui(name_label, name_placeholder)
    
    def setup_ui(self, name_label, name_placeholder):
        layout = QVBoxLayout(self)
        # 路径选择行
        path_layout = QHBoxLayout()
        self.path_label = QLabel("未选择" + ("文件" if self.mode == self.MODE_FILE else "文件夹"))
        self.path_label.setWordWrap(True)
        self.path_label.setStyleSheet("color: gray;")
        path_layout.addWidget(self.path_label, stretch=1)
        
        browse_btn = QPushButton("浏览...")
        browse_btn.clicked.connect(self.browse)
        path_layout.addWidget(browse_btn)
        
        layout.addLayout(path_layout)
        
        # 显示名称输入
        name_layout = QHBoxLayout()
        name_layout.addWidget(QLabel(name_label))
        
        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText(name_placeholder)
        name_layout.addWidget(self.name_edit, stretch=1)
        
        layout.addLayout(name_layout)
        
        # 按钮
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | 
            QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.validate_and_accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
    
    def browse(self):
        """浏览选择"""
        if self.mode == self.MODE_FILE:
            # 选择文件
            path, _ = QFileDialog.getOpenFileName(
                self, self.window_title, self.default_path, self.file_filter
            )
        else:
            # 选择文件夹
            path = QFileDialog.getExistingDirectory(
                self, self.window_title, self.default_path
            )
        if path:
            self.selected_path = path
            self.path_label.setText(path)
            self.path_label.setStyleSheet("color: black;")
            # 自动填充默认名称
            if not self.name_edit.text() and self.mode == self.MODE_FILE:
                base_name = os.path.splitext(os.path.basename(path))[0]
                self.name_edit.setText(base_name)
            else:
                self.name_edit.setText(self.default_name)
    
    def validate_and_accept(self):
        """验证后接受"""
        if not self.selected_path:
            item_type = "文件" if self.mode == self.MODE_FILE else "文件夹"
            QMessageBox.warning(self, "错误", f"请先选择{item_type}")
            return
        
        name = self.name_edit.text().strip()
        if not name:
            QMessageBox.warning(self, "错误", "请输入显示名称")
            return
        self.accept()
    
    def get_result(self):
        """获取结果: (路径, 显示名称)"""
        return self.selected_path, self.name_edit.text().strip()


class TimeConfigDialog(QDialog):
    """配置时间序列和通道名称"""
    def __init__(self, parent=None, workspace=None, default_data=None):
        """
        Args:
            workspace: 当前工区对象（用于读取已有配置）
            default_data: 预设数据（可选）
        """
        super().__init__(parent)
        self.setWindowTitle("配置数据时间参数")
        self.resize(600, 500)
        self.workspace = workspace
        self.setup_ui()

        if self.workspace:
            self.load_from_workspace()
        elif default_data:
            self.load_from_dict(default_data)

    def load_from_workspace(self):
        """从workspace加载已有配置"""
        try:
            self.hm_times = self.workspace.hm_times
            self.hm_columns = self.workspace.hm_columns
            self.lm_times = self.workspace.lm_times
            self.lm_columns = self.workspace.lm_columns
            self.reFlash_from_known()
        except Exception as e:
            print(f"加载已有配置失败: {e}")
    def load_from_dict(self, data):
        try:
            self.hm_times = data.get("hm_times", [])
            self.hm_columns = data.get("hm_columns", [])
            self.lm_times = data.get("lm_times", [])
            self.lm_columns = data.get("lm_columns", [])
            self.reFlash_from_known()
        except Exception as e:
            print(f"加载数据失败: {e}")

    def load_from_json(self):
        """从json文件加载时间数据"""
        file_path, _ = QFileDialog.getOpenFileName(self, "选择json文件", "", "JSON Files (*.json)")
        if file_path:
            with open(file_path, 'r') as f:
                data = json.load(f)
            self.load_from_dict(data)
            self.reFlash_from_known()

    def reFlash_from_known(self):
        """刷新数据, 清空数据并重新将已有的数据显示出来"""
        if self.hm_times:
            self.hm_tab["time_edit"].setText(", ".join(map(str, self.hm_times)))
        if self.hm_columns:
            self._fill_table(self.hm_tab["table"], self.hm_columns)
        if self.lm_times:
            self.lm_tab["time_edit"].setText(", ".join(map(str, self.lm_times)))
        if self.lm_columns:
            self._fill_table(self.lm_tab["table"], self.lm_columns)


    def setup_ui(self):
        layout = QVBoxLayout(self)
        # 说明标签
        info = QLabel("请配置高 Moment (HM) 和低 Moment (LM) 的时间序列和通道名称。\n"
                     "时间单位：秒(s)，通道名称与数据文件中的列对应。")
        info.setWordWrap(True)
        layout.addWidget(info)
        
        # Tab切换 HM/LM
        self.tabs = QTabWidget()
        
        # HM Tab
        self.hm_tab = self._create_param_tab("HM", "高 Moment")
        self.tabs.addTab(self.hm_tab["widget"], "高 Moment (HM)")
        
        # LM Tab  
        self.lm_tab = self._create_param_tab("LM", "低 Moment")
        self.tabs.addTab(self.lm_tab["widget"], "低 Moment (LM)")
        
        layout.addWidget(self.tabs)
        
        # 按钮
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | 
            QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.validate_and_accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
    
    def _create_param_tab(self, prefix, title):
        """创建参数设置标签页"""
        widget = QWidget()
        layout = QVBoxLayout(widget)

        #快捷按键: 从json 文件中加载全部参数
        json_btn = QPushButton("从json文件加载")
        json_btn.clicked.connect(self.load_from_json)
        layout.addWidget(json_btn)

        # 时间输入（文本框，逗号或换行分隔）
        time_label = QLabel(f"{title} 时间序列 (秒，用逗号或空格分隔):")
        layout.addWidget(time_label)
        
        time_edit = QLineEdit()
        time_edit.setPlaceholderText("如: 0.001, 0.002, 0.003, 0.005")
        layout.addWidget(time_edit)
        
        # 快捷按钮：从剪贴板粘贴
        paste_btn = QPushButton("从剪贴板粘贴时间")
        paste_btn.clicked.connect(lambda: self.paste_times(time_edit))
        layout.addWidget(paste_btn)
        
        # 通道名称表格
        channel_label = QLabel(f"{title} 通道名称 (与数据文件列对应):")
        layout.addWidget(channel_label)
        
        table = QTableWidget()
        table.setColumnCount(2)
        table.setHorizontalHeaderLabels(["序号", "通道名称"])
        table.horizontalHeader().setStretchLastSection(True)
        table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        table.setColumnWidth(0, 60)
        
        # 默认添加20行（可动态增减）
        table.setRowCount(20)
        for i in range(20):
            table.setItem(i, 0, QTableWidgetItem(str(i+1)))
            table.setItem(i, 1, QTableWidgetItem(f"{prefix.lower()}off{i+1}"))
        
        layout.addWidget(table)
        
        # 行数控制按钮
        btn_layout = QHBoxLayout()
        add_btn = QPushButton("添加行")
        add_btn.clicked.connect(lambda: self.add_row(table))
        del_btn = QPushButton("删除末行")
        del_btn.clicked.connect(lambda: self.del_row(table))
        btn_layout.addWidget(add_btn)
        btn_layout.addWidget(del_btn)
        btn_layout.addStretch()
        layout.addLayout(btn_layout)
        
        return {
            "widget": widget,
            "time_edit": time_edit,
            "table": table
        }
    
    def paste_times(self, line_edit):
        """从剪贴板粘贴时间数据"""
        from PyQt6.QtWidgets import QApplication
        clipboard = QApplication.clipboard()
        text = clipboard.text()
        # 清理格式：将换行、制表符转为逗号或空格
        cleaned = text.replace('\n', ', ').replace('\t', ', ')
        line_edit.setText(cleaned)
    
    def add_row(self, table):
        row = table.rowCount()
        table.setRowCount(row + 1)
        table.setItem(row, 0, QTableWidgetItem(str(row+1)))
        table.setItem(row, 1, QTableWidgetItem(f"ch{row+1}"))
    
    def del_row(self, table):
        if table.rowCount() > 1:
            table.removeRow(table.rowCount() - 1)
        
    def _fill_table(self, table, values):
        """填充表格数据"""
        table.setRowCount(len(values))
        for i, val in enumerate(values):
            table.setItem(i, 0, QTableWidgetItem(str(i+1)))
            table.setItem(i, 1, QTableWidgetItem(str(val)))

    def _get_table_values(self, table):
        """获取表格中的通道名称列表"""
        values = []
        for row in range(table.rowCount()):
            item = table.item(row, 1)
            if item and item.text().strip():
                values.append(item.text().strip())
        return values
    
    def validate_and_accept(self):
        """验证输入"""
        try:
            # 解析HM时间
            hm_text = self.hm_tab["time_edit"].text().strip()
            if hm_text:
                self.hm_times = [float(x.strip()) for x in hm_text.replace(',', ' ').split()]
            else:
                self.hm_times = []
            # 解析LM时间
            lm_text = self.lm_tab["time_edit"].text().strip()
            if lm_text:
                self.lm_times = [float(x.strip()) for x in lm_text.replace(',', ' ').split()]
            else:
                self.lm_times = []
            # 读取通道名称
            self.hm_columns = self._get_table_values(self.hm_tab["table"])
            self.lm_columns = self._get_table_values(self.lm_tab["table"])
            # 基本验证
            # 手动抛出 ValueError（会跳转到 except）
            if self.hm_times and len(self.hm_times) != len(self.hm_columns):
                raise ValueError(f"HM时间数量({len(self.hm_times)})与通道数量({len(self.hm_columns)})不匹配")
                
            if self.lm_times and len(self.lm_times) != len(self.lm_columns):
                raise ValueError(f"LM时间数量({len(self.lm_times)})与通道数量({len(self.lm_columns)})不匹配")
            self.accept()
        except ValueError as e:
            QMessageBox.critical(self, "格式错误", f"时间序列格式错误，请检查是否为数字: {e}")

    def get_config(self):
        """返回配置字典"""
        return {
            "hm_times": self.hm_times,
            "hm_columns": self.hm_columns,
            "lm_times": self.lm_times,
            "lm_columns": self.lm_columns
        }


if __name__ == "__main__":
    print(f"filename:{__file__}")