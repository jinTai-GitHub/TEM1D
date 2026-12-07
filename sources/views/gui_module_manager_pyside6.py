"""
gui_module_manager_pyside6.py
PySide6 版本的模块管理器。
替代旧的 gui_inversion_manager.py + gui_modules.py 中耦合 Workspace 的部分。

核心改进：
1. 函数纯数据接口：func(df, datas_info, callBack=None, **params) -> result_df
2. 不再传入 workspace/ATEMData 对象
3. input_data 参数由框架自动注入，不在对话框中显示
4. 函数返回 pd.DataFrame，由调用方保存为新 DataNode

使用方式：
    from views.gui_module_manager_pyside6 import register, ModuleManager

    @register("my_processor")
    def my_processor(df, datas_info, callBack=None, **params):
        # ... 处理逻辑 ...
        return result_df

    manager = ModuleManager()
    result = manager.run_module("my_processor", df, datas_info, params)
"""

import json
import os
from typing import Dict, List, Any, Callable, Optional, Union
import pandas as pd


# ============ 全局注册表 ============
REGISTERED_FUNCTIONS: Dict[str, Callable] = {}


def register(name: str):
    """装饰器：注册处理函数到全局注册表"""
    def decorator(func: Callable):
        REGISTERED_FUNCTIONS[name] = func
        return func
    return decorator


class ProcessorModule:
    """单个处理模块的封装（从 JSON 描述加载）"""

    def __init__(self, json_path: str):
        self.json_path = json_path
        self.config = self._load_config()
        self.module_id = self.config.get("module_id", "unknown")
        self.module_name = self.config.get("module_name", "未命名模块")
        self.description = self.config.get("description", "")
        self.version = self.config.get("version", "1.0")
        self.author = self.config.get("author", "")
        # 所有参数配置（含 input_data）
        self.all_parameters = self.config.get("parameters", {})
        # UI 上需要显示的参数（过滤掉 input_data 和 ATEMData 类型）
        self.ui_parameters = {
            k: v for k, v in self.all_parameters.items()
            if k != "input_data" and v.get("type") != "ATEMData"
        }

    def _load_config(self) -> dict:
        with open(self.json_path, "r", encoding="utf-8") as f:
            return json.load(f)

    @property
    def name(self) -> str:
        return f"{self.module_name} ({self.module_id})"

    def get_param_default(self, param_name: str) -> Any:
        """获取参数默认值"""
        return self.all_parameters.get(param_name, {}).get("value")

    def validate_params(self, params: Dict[str, Any]) -> tuple[bool, str]:
        """验证参数合法性"""
        for name, config in self.all_parameters.items():
            if name == "input_data":
                continue  # 由框架自动注入
            if name not in params:
                if config.get("required", False):
                    return False, f"缺少参数: {name}"
                continue

            value = params[name]
            param_type = config.get("type")

            # 类型检查
            if param_type == "str" and not isinstance(value, str):
                return False, f"{name} 必须是字符串"
            elif param_type == "bool" and not isinstance(value, bool):
                return False, f"{name} 必须是布尔值"
            elif param_type == "int" and not isinstance(value, int):
                return False, f"{name} 必须是整数"
            elif param_type == "float" and not isinstance(value, (int, float)):
                return False, f"{name} 必须是数值"
            elif param_type == "array" and not isinstance(value, list):
                return False, f"{name} 必须是数组"
            elif param_type == "dict" and not isinstance(value, dict):
                return False, f"{name} 必须是字典"

            # 范围检查（仅对数值类型）
            if isinstance(value, (int, float)):
                if "min" in config and value < config["min"]:
                    return False, f"{name} 不能小于 {config['min']}"
                if "max" in config and value > config["max"]:
                    return False, f"{name} 不能大于 {config['max']}"

        return True, "OK"

    def create_working_copy(self) -> Dict[str, Any]:
        """创建当前 UI 参数配置的副本（用于对话框编辑）"""
        import copy
        return copy.deepcopy(self.ui_parameters)


class ModuleManager:
    """管理所有可用的处理模块"""

    DEFAULT_MODULES_DIR = "sources/modules"

    def __init__(self, modules_dir: str = None):
        self.modules: Dict[str, ProcessorModule] = {}
        self.modules_dir = modules_dir or self.DEFAULT_MODULES_DIR
        self._scan_modules()

    def _scan_modules(self):
        """扫描模块目录中的 JSON 文件"""
        if not os.path.exists(self.modules_dir):
            os.makedirs(self.modules_dir, exist_ok=True)
            return

        for filename in os.listdir(self.modules_dir):
            if filename.endswith(".json"):
                path = os.path.join(self.modules_dir, filename)
                try:
                    module = ProcessorModule(path)
                    self.modules[module.module_id] = module
                    print(f"[ModuleManager] 加载模块: {module.module_name} ({module.module_id})")
                except Exception as e:
                    print(f"[ModuleManager] 加载模块失败 {filename}: {e}")

    def get_module_list(self) -> List[tuple]:
        """获取模块列表 [(id, name, description), ...]"""
        return [
            (m.module_id, m.module_name, m.description)
            for m in self.modules.values()
        ]

    def get_module(self, module_id: str) -> Optional[ProcessorModule]:
        return self.modules.get(module_id)

    def run_module(
        self,
        module_id: str,
        df: pd.DataFrame,
        datas_info: dict,
        params: Dict[str, Any],
        *,
        callBack: Callable = None,
        **kwargs,
    ) -> Union[Optional[pd.DataFrame], Dict[str, pd.DataFrame], tuple]:
        """
        运行处理模块。

        参数:
            module_id: 模块 ID
            df: 输入 DataFrame（框架自动注入）
            datas_info: 列配置信息（框架自动注入）
            params: 用户从对话框中调整的参数
            callBack: 进度回调函数 (progress: float, message: str)

        返回:
            - 单个 pd.DataFrame（大多数处理模块）
            - tuple: (pd.DataFrame, dict) 当需要额外返回信息时
            - Dict[str, pd.DataFrame]（如 split_lines 等多输出模块）
            - None（如果失败或未返回数据）
        """
        module = self.get_module(module_id)
        if not module:
            raise ValueError(f"模块未找到: {module_id}")

        # 验证参数
        ok, msg = module.validate_params(params)
        if not ok:
            raise ValueError(f"参数验证失败: {msg}")

        # 获取注册的处理函数
        if module_id not in REGISTERED_FUNCTIONS:
            raise ValueError(f"模块 {module_id} 未注册处理函数")

        func = REGISTERED_FUNCTIONS[module_id]

        if callBack:
            callBack(0.0, f"[ModuleManager] 开始执行: {module.module_name}")

        try:
            # 调用处理函数，自动注入 df 和 datas_info
            result = func(
                df=df,
                datas_info=datas_info,
                callBack=callBack,
                **params,
                **kwargs,
            )

            if callBack:
                callBack(1.0, f"[ModuleManager] 完成: {module.module_name}")

            # 验证返回类型
            if result is not None:
                if isinstance(result, dict):
                    # 多输出模式：dict[str, pd.DataFrame]
                    for k, v in result.items():
                        if not isinstance(v, pd.DataFrame):
                            raise TypeError(
                                f"多输出模块返回的 dict 值必须是 pd.DataFrame，"
                                f"key='{k}' 实际返回 {type(v)}"
                            )
                elif isinstance(result, tuple):
                    # 元组模式：(DataFrame, extra_info_dict)
                    if len(result) != 2 or not isinstance(result[0], pd.DataFrame) or not isinstance(result[1], dict):
                        raise TypeError(
                            f"元组返回必须是 (pd.DataFrame, dict)，"
                            f"实际返回 {type(result)}"
                        )
                elif not isinstance(result, pd.DataFrame):
                    raise TypeError(
                        f"处理函数必须返回 pd.DataFrame / dict[str, pd.DataFrame] / tuple，"
                        f"实际返回 {type(result)}"
                    )

            return result

        except Exception as e:
            if callBack:
                callBack(0.0, f"[ModuleManager] 执行失败: {str(e)}")
            raise

    def reload(self):
        """重新扫描模块目录"""
        self.modules.clear()
        self._scan_modules()


# 便捷函数
def get_manager(modules_dir: str = None) -> ModuleManager:
    """获取默认的模块管理器实例"""
    return ModuleManager(modules_dir=modules_dir)
