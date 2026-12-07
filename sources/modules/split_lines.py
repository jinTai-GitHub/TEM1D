"""
split_lines.py
测线分割模块 - 新架构版本。

旧版改动：
- 输入从 List[ATEMData] 改为 pd.DataFrame + datas_info
- 不再操作 workspace/外部文件系统
- 返回 dict[str, pd.DataFrame]，由框架保存为新节点
"""

import pandas as pd
from views.gui_module_manager_pyside6 import register


@register("split_lines_v1")
def run_split_lines(
    df: pd.DataFrame,
    datas_info: dict,
    callBack=None,
    split_outDirPath: str = "",
    **kwargs,
):
    """
    按 Line,(num) 列分割 DataFrame 为多个测线。

    参数
    ----
    df : pd.DataFrame
        输入数据，必须包含 ``Line,(num)`` 列。
    datas_info : dict
        列配置信息（透传，不修改）。
    callBack : Callable, optional
        进度回调函数 ``(progress, msg)``。
    split_outDirPath : str
        保留参数（兼容旧 JSON），新架构下由框架负责保存。

    返回
    ----
    dict[str, pd.DataFrame]
        key 为测线编号，value 为该测线的 DataFrame。
        框架会为每个 value 创建一个新的 DataNode。
    """
    # 查找 Line 列（支持 'Line,(num)' 或包含 'Line' 的列名）
    line_col = "Line,(num)"
    if line_col not in df.columns:
        line_col = next((c for c in df.columns if "Line" in str(c)), None)
        if line_col is None:
            raise ValueError(
                f"数据中缺少 'Line,(num)' 列，无法分割测线。\n"
                f"可用列: {list(df.columns)}"
            )

    # 获取所有测线编号并排序（保持原始类型）
    lines = sorted(set(df[line_col].dropna().values))
    total = len(lines)
    if total == 0:
        raise ValueError("Line 列中没有有效数据，无法分割")

    result = {}
    for i, line in enumerate(lines):
        line_df = df[df[line_col] == line].copy().reset_index(drop=True)
        result[str(line)] = line_df

        if callBack:
            callBack(
                (i + 1) / total,
                f"测线 {line} 分割完成, {len(line_df)} 行",
            )

    return result
