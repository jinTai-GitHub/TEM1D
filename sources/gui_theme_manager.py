import sys
import os
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QSplitter,
    QTreeView, QToolBar, QPushButton, QMenuBar, QMenu,
    QFileDialog, QMessageBox, QDialog, QVBoxLayout,
    QHBoxLayout, QLabel, QComboBox, QCheckBox,
    QPushButton as QBtn, QWidget, QFrame, QSpinBox,
    QDialogButtonBox, QGroupBox, QFormLayout, QFileSystemModel
)
from PySide6.QtCore import Qt, QSettings
from PySide6.QtGui import QAction
import pyqtgraph as pg


class ThemeManager:
    """主题管理器 - PySide6版本"""

    def __init__(self, app, themes_dir=None):
        self.app = app
        self.settings = QSettings("TEM1D", "DataAnalysis")

        # 定位主题目录
        if themes_dir is None:
            # 自动定位：从 sources 向上到 proj，再找 themes
            sources_dir = os.path.dirname(os.path.abspath(__file__))
            project_root = os.path.dirname(sources_dir)
            self.themes_dir = os.path.join(project_root, "themes")
            # 如果找不到，尝试同级目录（兼容性）
            if not os.path.exists(self.themes_dir):
                self.themes_dir = os.path.join(sources_dir, "themes")
        else:
            self.themes_dir = themes_dir

        self.themes = {}
        self.current_theme = None
        self.scan_themes()

    def scan_themes(self):
        """扫描主题目录"""
        self.themes = {}
        if not os.path.exists(self.themes_dir):
            return

        for filename in sorted(os.listdir(self.themes_dir)):
            if filename.endswith(".qss"):
                theme_id = filename.replace(".qss", "")
                theme_path = os.path.join(self.themes_dir, filename)
                display_name = self._get_theme_name(theme_path, theme_id)
                self.themes[theme_id] = {
                    "path": theme_path,
                    "display": display_name
                }

    def _get_theme_name(self, filepath, default):
        """从文件读取主题名称"""
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                first_line = f.readline().strip()
                if "theme:" in first_line:
                    import re
                    match = re.search(r"theme:\s*(.+?)\s*\*/", first_line)
                    if match:
                        return match.group(1)
        except:
            pass
        return default.replace("_", " ").title()

    def load_theme(self, theme_id):
        """加载主题"""
        if theme_id not in self.themes:
            return False

        try:
            with open(self.themes[theme_id]["path"], "r", encoding="utf-8") as f:
                self.app.setStyleSheet(f.read())
                self.current_theme = theme_id
                self.settings.setValue("theme/current", theme_id)
                return True
        except Exception as e:
            print(f"加载主题失败: {e}")
            return False

    def get_theme_list(self):
        """获取主题列表 [(id, display_name), ...]"""
        return [(k, v["display"]) for k, v in self.themes.items()]

    def get_current_theme(self):
        return self.current_theme

    def load_saved_theme(self, default="light_theme"):
        """加载保存的主题"""
        saved = self.settings.value("theme/current", default)
        if saved in self.themes:
            return self.load_theme(saved)
        elif self.themes:
            return self.load_theme(list(self.themes.keys())[0])
        return False

    def switch_theme(self):
        """切换明暗主题（快捷方法）"""
        if self.current_theme == "dark_theme":
            return self.load_theme("light_theme")
        else:
            return self.load_theme("dark_theme")


if __name__ == "__main__":
    app = QApplication(sys.argv)
    theme_manager = ThemeManager(app)
    theme_manager.load_saved_theme()
    print("Available themes:", theme_manager.get_theme_list())
    sys.exit(0)
