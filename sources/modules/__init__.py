"""
导入此包会自动执行所有处理模块的 @register 装饰器，
将函数注册到全局注册表。
"""
import os
import importlib

# 自动导入当前目录下所有 .py 文件（排除 __init__.py）
_current_dir = os.path.dirname(__file__)
for filename in os.listdir(_current_dir):
    if filename.endswith(".py") and filename != "__init__.py":
        module_name = f"modules.{filename[:-3]}"
        importlib.import_module(module_name)