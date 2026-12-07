import json
import os
from typing import Dict, List, Any, Callable
import gui_modules
import gui_workspace

class InversionModule:
    """单个反演模块的封装"""
    def __init__(self, json_path: str):
        self.json_path = json_path
        self.config = self._load_config()
        self.module_id = self.config.get("module_id", "unknown")
        self.module_name = self.config.get("module_name", "未命名模块")
        self.description = self.config.get("description", "")
        self.version = self.config.get("version", "1.0")
        self.parameters = self.config.get("parameters", {})
    
    @property
    def name(self) -> str:
        return f"{self.module_name} ({self.module_id})"

    def _load_config(self) -> dict:
        with open(self.json_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    def get_param_value(self, param_name: str) -> Any:
        """获取参数当前值"""
        return self.parameters.get(param_name, {}).get("value")
    
    def set_param_value(self, param_name: str, value: Any):
        """设置参数值（运行时修改，不保存到文件）"""
        if param_name in self.parameters:
            self.parameters[param_name]["value"] = value
    
    def create_working_copy(self) -> Dict[str, Any]:
        """创建当前配置的副本（用于对话框编辑）"""
        import copy
        return copy.deepcopy(self.parameters)
    
    def validate_params(self, params: Dict[str, Any]) -> (bool, str):
        """验证参数合法性"""
        for name, config in self.parameters.items():
            if name not in params:
                return False, f"缺少参数: {name}"
            value = params[name]
            param_type = config.get("type")
            # 类型检查
            if param_type == "ATEMData":
                if isinstance(value, list):
                    for obj in value:
                        if not isinstance(obj, gui_workspace.ATEMData):
                            return False, f"{name} 必须是 ATEMData 类型的列表"
                elif not isinstance(value, gui_workspace.ATEMData):
                    return False, f"{name} 必须是 ATEMData 类型"
            elif param_type == "str" and not isinstance(value, str):
                return False, f"{name} 必须是字符串"
            elif param_type == "bool" and not isinstance(value, bool):
                return False, f"{name} 必须是布尔值"
            elif param_type == "int" and not isinstance(value, int):
                return False, f"{name} 必须是整数"
            elif param_type == "float" and not isinstance(value, (int, float)):
                return False, f"{name} 必须是数值"
            elif param_type == "array" and not isinstance(value, list):
                return False, f"{name} 必须是数组"
            # 范围检查
            if "min" in config and value < config["min"]:
                return False, f"{name} 不能小于 {config['min']}"
            if "max" in config and value > config["max"]:
                return False, f"{name} 不能大于 {config['max']}"
        
        return True, "OK"


class InversionManager:
    """管理所有可用的反演模块"""
    MODULES_DIR = "modules"
    def __init__(self, modules_dir: str = None):
        self.modules: Dict[str, InversionModule] = {}
        if modules_dir:
            self.MODULES_DIR = modules_dir
        self._scan_modules()
    
    def _scan_modules(self):
        """扫描模块目录"""
        if not os.path.exists(self.MODULES_DIR):
            os.makedirs(self.MODULES_DIR)
            return
        for filename in os.listdir(self.MODULES_DIR):
            if filename.endswith('.json'):
                path = os.path.join(self.MODULES_DIR, filename)
                try:
                    module = InversionModule(path)
                    self.modules[module.module_id] = module
                    print(f"加载模块: {module.module_name} ({module.module_id})")
                except Exception as e:
                    print(f"加载模块失败 {filename}: {e}")
    
    def get_module_list(self) -> List[tuple]:
        """获取模块列表 [(id, name, description), ...]"""
        return [(m.module_id, m.module_name, m.description) 
                for m in self.modules.values()]
    
    def get_module(self, module_id: str) -> InversionModule:
        return self.modules.get(module_id)
    
    def run_module(self, module_id: str,
                   params: Dict[str, Any], 
                   *, #后面的参数必须明确指定
                   workspace: gui_workspace.Workspace=None,
                   callBack: Callable = None,
                   **kwargs) -> bool:
        """
        运行反演模块
        callback: 进度回调函数 (progress: float, message: str)
        """
        module = self.get_module(module_id)
        if not module:
            return False
        # 验证参数
        ok, msg = module.validate_params(params)
        if not ok:
            raise ValueError(f"参数验证失败: {msg}")
        # 根据 module_id 分发到不同的实现,执行时直接从注册表取
        msg = f"(module_manager)执行模块 {module.module_name} ({module.module_id})"
        callBack(progress=0, msg=msg)# 回调,输出日志
        try:
            func = gui_modules.REGISTERED_FUNCTIONS[module_id]
            success_status_bool = func(callBack=callBack, workspace=workspace, **params, **kwargs)
        except Exception as e:
            callBack(progress=0, msg=f"(module_manager)执行模块 {module.module_name} ({module.module_id}) 失败: \n\t{str(e)}")
            raise e
        return success_status_bool

if __name__ == "__main__":
    manager = InversionManager()
    print(manager.get_module_list())