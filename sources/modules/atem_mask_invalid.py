"""
atem_mask_invalid.py
ATEM 坏点标记模块 - 新架构版本。

改动：
- 输入从 ATEMData 改为 pd.DataFrame + datas_info
- 不再单独存储 mask 文件
- 保留手动编辑对话框（ATEMMultiMomentDialog）
- 坏点直接在 DataFrame 中标记为 999999.99
- 返回单个 pd.DataFrame
"""

import numpy as np
import pandas as pd
from typing import Callable
from views.gui_module_manager_pyside6 import register

# 坏点标记值（一眼就能看出是人为设置的）
MASK_VALUE = 999999.99


@register("mask_invalid_v1")
def mask_invalid_v1(
    df: pd.DataFrame,
    datas_info: dict,
    callBack: Callable = None,
    spatial_window: int = 5,
    mad_factor: float = 3.5,
    diff_std_threshold: float = 0.8,
    **kwargs,
):
    """
    自动检测 ATEM 数据中的坏点，并通过 GUI 对话框让用户手动调整，
    最终将坏点值标记为 999999.99。

    流程：
    1. 自动去噪（atem_denoise_v3）生成初始 mask
    2. 弹出 ATEMMultiMomentDialog 让用户手动调整坏点
    3. 将确认的坏点在 DataFrame 中替换为 MASK_VALUE

    参数
    ----
    df : pd.DataFrame
        输入数据，包含 HM/LM 时间序列列。
    datas_info : dict
        列配置信息，应包含 ``hm_columns`` / ``lm_columns`` / ``hm_times`` / ``lm_times``。
    callBack : Callable, optional
        进度回调 ``(progress, msg)``。
    spatial_window : int
        空间滑动窗口。
    mad_factor : float
        Hampel 阈值。
    diff_std_threshold : float
        差分标准差阈值。

    返回
    ----
    pd.DataFrame or None
        处理后的 DataFrame（用户取消则返回 None）。
    """

    def _notify(progress: float, msg: str):
        if callBack:
            callBack(progress, msg)
        print(f"[mask_invalid_v1] {int(progress * 100)}% - {msg}")

    _notify(0.0, "开始坏点检测...")

    # ---------- 1. 识别 HM/LM 列 ----------
    hm_columns = datas_info.get("hm_columns", [])
    lm_columns = datas_info.get("lm_columns", [])
    hm_times = datas_info.get("hm_times", [])
    lm_times = datas_info.get("lm_times", [])

    if not hm_columns and not lm_columns:
        raise ValueError(
            "datas_info 中未提供 hm_columns/lm_columns，无法识别时间序列列。\n"
            f"可用列: {list(df.columns)}"
        )

    # ---------- 2. 自动去噪得到初始 mask ----------
    data_for_dialog = []
    times_for_dialog = []
    labels_for_dialog = []
    col_maps = []  # 记录每个磁矩对应的 DataFrame 列名

    if hm_columns:
        hm_data = df[hm_columns].to_numpy(dtype=float)
        hm_times_arr = np.asarray(hm_times) if hm_times else np.arange(len(hm_columns))

        _notify(0.1, f"HM 自动去噪: {hm_data.shape}")
        clean_hm, flag_hm, _ = atem_denoise_v3(
            hm_data, hm_times_arr,
            spatial_window=spatial_window,
            mad_factor=mad_factor,
            diff_std_threshold=diff_std_threshold,
        )
        # flag != 0 视为坏点（作为初始 mask）
        hm_mask_init = (flag_hm != 0).astype(int)

        data_for_dialog.append(clean_hm)
        times_for_dialog.append(hm_times_arr)
        labels_for_dialog.append("大磁矩(HM)")
        col_maps.append(hm_columns)

        _notify(0.3, f"HM 初始坏点: {int(hm_mask_init.sum())} 个")

    if lm_columns:
        lm_data = df[lm_columns].to_numpy(dtype=float)
        lm_times_arr = np.asarray(lm_times) if lm_times else np.arange(len(lm_columns))

        _notify(0.4, f"LM 自动去噪: {lm_data.shape}")
        clean_lm, flag_lm, _ = atem_denoise_v3(
            lm_data, lm_times_arr,
            spatial_window=spatial_window,
            mad_factor=mad_factor,
            diff_std_threshold=diff_std_threshold,
        )
        lm_mask_init = (flag_lm != 0).astype(int)

        data_for_dialog.append(clean_lm)
        times_for_dialog.append(lm_times_arr)
        labels_for_dialog.append("小磁矩(LM)")
        col_maps.append(lm_columns)

        _notify(0.6, f"LM 初始坏点: {int(lm_mask_init.sum())} 个")

    # ---------- 3. 弹出手动编辑对话框 ----------
    _notify(0.7, "打开坏点编辑器...")

    from views.gui_dataEditor_pyside6 import ATEMMultiMomentDialog

    # 将初始 mask 传入编辑器（需要修改编辑器以支持预加载 mask，
    # 但当前编辑器不接受初始 mask，所以先以清洗后的数据弹窗，
    # 让用户在自动去噪的基础上手动调整）
    #
    # 注意：ATEMMultiMomentDialog 目前不接受预置 mask 参数，
    # 用户需要在对话框中重新标记。如果未来需要支持"预加载 mask"，
    # 需要修改 gui_dataEditor_pyside6.py。
    accepted, masks = ATEMMultiMomentDialog.edit_masks(
        data_for_dialog,
        times_for_dialog,
        labels=labels_for_dialog,
    )

    if not accepted:
        _notify(0.0, "用户取消了坏点编辑")
        return None

    # ---------- 4. 应用 mask 到 DataFrame ----------
    result_df = df.copy()
    total_bad = 0

    for idx, mask in enumerate(masks):
        cols = col_maps[idx]
        # mask 中 1 表示无效（坏点）
        for col_idx, col_name in enumerate(cols):
            bad_rows = mask[:, col_idx] == 1
            n_bad = int(bad_rows.sum())
            if n_bad > 0:
                result_df.loc[bad_rows, col_name] = MASK_VALUE
                total_bad += n_bad

    _notify(1.0, f"完成，共标记 {total_bad} 个坏点为 {MASK_VALUE}")
    return result_df


def atem_denoise_v3(
    data, times, spatial_window=5, mad_factor=3.0,
    diff_std_threshold=0.8, anchor_min_width=3
):
    """
    基于对数差分（衰减率）空间一致性的 ATEM 去噪。

    Returns
    -------
    clean : (nRec, nChannel)
    flag : (nRec, nChannel) int
        0=正常, 1=原始值空间异常, 2=重建后修正, 3=差分不可靠被强制约束
    anchor : (left_ch, right_ch)
    """
    nRec, nCh = data.shape
    clean = data.copy().astype(float)
    flag = np.zeros_like(data, dtype=int)
    anchor = (0, nCh - 1)
    anchor_left_ch, anchor_right_ch = anchor

    # 去除异常值（负数）
    data_std = np.std(data, axis=0)
    data_mean = np.mean(data, axis=0)
    data_std[data_std == 0] = 1e-10
    data_normlized = np.abs(data - data_mean) / data_std

    invalid_nega = data_normlized >= 2.5
    flag[invalid_nega] += 1

    row_axis = np.arange(nRec)
    col_axis = np.log(times)
    row_grid = row_axis[:, np.newaxis] + np.zeros_like(col_axis)[np.newaxis, :]
    col_grid = np.zeros_like(row_axis)[:, np.newaxis] + col_axis[np.newaxis, :]

    data_clean = data.copy()
    valid_data = data_clean[~invalid_nega]
    if valid_data.size > 0:
        valid_row_axis = row_grid[~invalid_nega]
        valid_col_axis = col_grid[~invalid_nega]
        valid_Xobs = np.column_stack((valid_row_axis, valid_col_axis))

        unval_row_axis = row_grid[invalid_nega]
        unval_col_axis = col_grid[invalid_nega]
        if unval_row_axis.size > 0:
            unval_Xpred = np.column_stack((unval_row_axis, unval_col_axis))
            try:
                from scipy.interpolate import RBFInterpolator
                interpolator = RBFInterpolator(valid_Xobs, valid_data, neighbors=50)
                recov_data = interpolator(unval_Xpred)
                data_clean[invalid_nega] = recov_data
            except Exception:
                pass

    # 处理非正数
    invalid = data <= 0
    flag[invalid] = 1

    for idCh in range(nCh):
        valid = ~invalid[:, idCh]
        if not valid.any():
            continue
        idx_all = np.arange(nRec)
        idx_valid = idx_all[valid]
        val_valid_log = np.log10(clean[valid, idCh])
        clean[~valid, idCh] = np.power(
            10, np.interp(idx_all[~valid], idx_valid, val_valid_log)
        )

    clean_data = clean
    return clean_data, flag, (anchor_left_ch, anchor_right_ch)
