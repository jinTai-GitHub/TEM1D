"""
通用参数文件输入工具模块
提供统一的命令行参数解析和参数文件读取功能
"""

import argparse
import sys
import os
import json
from typing import Dict, Any, Tuple, Optional


def setup_param_parser(
    description: str = "程序参数配置",
    default_param_file: str = "./params.json",
    epilog: str = None
) -> argparse.ArgumentParser:
    """
    设置并返回参数解析器
    
    Args:
        description: 程序描述
        default_param_file: 默认参数文件路径
        epilog: 帮助信息结尾的说明文字
    
    Returns:
        argparse.ArgumentParser: 配置好的参数解析器
    """
    if epilog is None:
        epilog = f"使用示例: python {{}} -p {default_param_file}"
    
    parser = argparse.ArgumentParser(
        description=description,
        epilog=epilog,
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument(
        '-p', '--params',
        type=str,
        default=default_param_file,
        required=False,
        help=f'参数配置文件路径 (默认: "{default_param_file}")'
    )
    
    # 可以在这里添加其他通用参数
    parser.add_argument(
        '-v', '--verbose',
        action='store_true',
        help='详细输出模式'
    )
    
    return parser


def validate_param_file(param_file: str) -> bool:
    """
    验证参数文件是否存在且格式正确
    
    Args:
        param_file: 参数文件路径
        
    Returns:
        bool: 文件是否有效
    """
    if not os.path.exists(param_file):
        print(f"错误: 参数文件 '{param_file}' 不存在!")
        return False
    
    if not param_file.endswith('.json'):
        print(f"警告: 参数文件 '{param_file}' 不是JSON格式")
        # 不强制要求JSON格式，允许其他格式扩展
    
    return True


def load_parameters(
    default_param_file: str = "./params.json",
    program_description: str = "程序参数配置"
) -> Tuple[Dict[str, Any], argparse.Namespace]:
    """
    加载参数文件并返回参数字典和命令行参数
    
    Args:
        default_param_file: 默认参数文件路径
        program_description: 程序描述
        
    Returns:
        Tuple[Dict, Namespace]: 参数字典和命令行参数对象
    """
    # 设置参数解析器
    parser = setup_param_parser(program_description, default_param_file)
    args = parser.parse_args()
    
    # 验证参数文件
    if not validate_param_file(args.params):
        sys.exit(1)
    
    # 根据详细模式输出信息
    if args.verbose:
        print(f"正在加载参数文件: {args.params}")
    
    try:
        # 尝试导入自定义的增强读取函数，如果不存在则使用标准JSON读取
        try:
            from utlsFunc_io import enhanced_read_params_from_json
            print("使用增强的参数读取函数")
            params_dict, description_dict = enhanced_read_params_from_json(args.params)
        except ImportError:
            # 回退到标准JSON读取
            with open(args.params, 'r', encoding='utf-8') as f:
                params_dict = json.load(f)
            description_dict = {}
        
        if args.verbose:
            print(f"成功加载参数文件，包含 {len(params_dict)} 个参数")
            
        return params_dict, description_dict, args
        
    except Exception as e:
        print(f"读取参数文件时出错: {e}")
        sys.exit(1)


def print_program_header(program_name: str, args: argparse.Namespace) -> None:
    """
    打印程序头信息
    
    Args:
        program_name: 程序名称
        args: 命令行参数对象
    """
    print("=" * 50)
    print(f"程序: {program_name}")
    print(f"命令行参数: {args}")
    print(f"参数文件: {args.params}")
    if args.verbose:
        print("模式: 详细输出")
    print("=" * 50)


# 兼容旧版本的简单接口
def get_param_file_path(default: str = "./params.json") -> str:
    """
    简化接口：只获取参数文件路径
    
    Args:
        default: 默认参数文件路径
        
    Returns:
        str: 参数文件路径
    """
    parser = setup_param_parser("参数文件路径获取", default)
    args = parser.parse_args()
    
    if validate_param_file(args.params):
        return args.params
    else:
        sys.exit(1)

if __name__ == "__main__":
    # 测试代码
    params_dict, description_dict, args = load_parameters(
        default_param_file='./test_params_dict.json',
        program_description='测深数据分割程序 - 将测深数据按测线分割并保存为单独的txt文件'
    )
    print_program_header("测深数据分割程序", args)
    print("命令行参数:")
    print(args)
    # print("参数字典:")
    print(params_dict)