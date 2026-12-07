"""
atem_inversion.py
航空电磁一维反演模块 - 新架构版本。

改动：
- 输入从 ATEMData/Workspace 改为 pd.DataFrame + datas_info
- 叠加处理时识别 999999.99 为 mask（坏点标记）
- 去掉文件保存逻辑，返回 pd.DataFrame 由框架保存
"""

import os
import numpy as np
import pandas as pd
from typing import Callable, List
from concurrent.futures import ProcessPoolExecutor
from views.gui_module_manager_pyside6 import register

# 坏点标记值（来自 mask_invalid_v1）
MASK_VALUE = 999999.99

# ============================================================
# 辅助函数：查找 DataFrame 列
# ============================================================
def _find_col(df: pd.DataFrame, *keywords: str) -> str:
    """根据关键词模糊查找列名，返回第一个匹配。"""
    for kw in keywords:
        kw_lower = kw.lower()
        for col in df.columns:
            if kw_lower in str(col).lower():
                return col
    return None


# ============================================================
# 辅助函数：叠加 DataFrame（支持 mask）
# ============================================================
def overlap_df(df: pd.DataFrame, overlap_num: int, mask_value: float = MASK_VALUE) -> pd.DataFrame:
    """
    对 DataFrame 做叠加处理，每 overlap_num 行叠加成一个点。

    规则
    ----
    - 数值列：对非 mask 值取平均；如果该组全为 mask，结果也为 mask_value
    - 非数值列：取组内第一个值
    """
    nRec = len(df)
    outNRec = nRec // overlap_num
    if nRec % overlap_num != 0:
        outNRec += 1

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    other_cols = [c for c in df.columns if c not in numeric_cols]

    rows = []
    for i in range(outNRec):
        start = i * overlap_num
        end = min((i + 1) * overlap_num, nRec)
        chunk = df.iloc[start:end]

        row = {}
        for col in numeric_cols:
            vals = chunk[col].to_numpy(dtype=float)
            valid_mask = vals != mask_value
            n_valid = np.count_nonzero(valid_mask)
            if n_valid == 0:
                row[col] = mask_value
            else:
                row[col] = np.mean(vals[valid_mask])

        for col in other_cols:
            row[col] = chunk[col].iloc[0]

        rows.append(row)

    return pd.DataFrame(rows)


# ============================================================
# 波形函数
# ============================================================
def get_unitAmpFct(waveform_on, waveform_off):
    """获取梯形波的波形函数。"""
    import utils_dlfFWD
    def _ampFct(waveTimes):
        return utils_dlfFWD.get_waveform_of_trapezoid(
            waveTimes, waveform_on, waveform_off, 1.0)
    return _ampFct


# ============================================================
# 单点反演（子进程）
# ============================================================
def invert_one_point(args):
    """
    单测点反演。所有参数通过 args 传入，保证多进程可序列化。

    注意
    ----
    - 反演阶段根据 ``enableDualWaveform`` 决定用单波形(HM)还是双波形(LM+HM)
    - eval 阶段始终正演完整两组波形（LM+HM），用于结果展示
    """
    import csem_inv
    (idRow, yObsIn, Ralt_i, lm_i, hm_i,
     depth, timesInv, sigmaInit, sigmaRef,
     sigma, epermH, epermV, mpermH, mpermV,
     signalLM_r, signalHM_r, enableDualWaveform,
     radius, n_turns, lmMask, hmMask,
     lm_times_full, hm_times_full) = args

    lmAmpFct = get_unitAmpFct(signalLM_r['waveform_on'], signalLM_r['waveform_off'])
    hmAmpFct = get_unitAmpFct(signalHM_r['waveform_on'], signalHM_r['waveform_off'])
    signalLM_r['ampFct'] = lmAmpFct
    signalHM_r['ampFct'] = hmAmpFct
    lm_timesIn = signalLM_r['time']
    hm_timesIn = signalHM_r['time']

    # 构造源、接收、振幅
    src = [radius, 0.0, -np.abs(Ralt_i)]
    rec = [0.0,   0.0, -np.abs(Ralt_i)]
    amptiLM = 2 * np.pi * radius * n_turns * lm_i
    amptiHM = 2 * np.pi * radius * n_turns * hm_i

    # 根据 mask 重新设置反演用的时间
    if enableDualWaveform:
        times_mask = np.r_[lmMask, hmMask]
        times = timesInv[times_mask == 0]
        yObs = yObsIn[times_mask == 0]
        lm_times = lm_timesIn[lmMask == 0]
        hm_times = hm_timesIn[hmMask == 0]
        signalLM_r['time'] = lm_times
        signalHM_r['time'] = hm_times
    else:
        times_mask = np.r_[hmMask]
        times = timesInv[times_mask == 0]
        yObs = yObsIn[times_mask == 0]
        hm_times = hm_timesIn[hmMask == 0]
        signalHM_r['time'] = hm_times
        # 单波形反演时，LM波形对象虽然不用，但保留完整信息以便后续eval切换

    # 在 worker 进程内部重新创建实例（反演阶段）
    inv = csem_inv.LayeredEM(
        src=src, rec=rec, depth=depth, freqtime=times, ab=62,
        sigmaH=sigma, sigmaV=sigma,
        epermH=epermH, epermV=epermV,
        mpermH=mpermH, mpermV=mpermV,
        signal=0
    )

    if enableDualWaveform:
        inv.appliedWaveform(signalLM=signalLM_r, signalHM=signalHM_r)
    else:
        inv.appliedWaveform(signalLM=signalHM_r, signalHM=None)

    if enableDualWaveform:
        inv.setAmptitude(amptiLM=amptiLM, amptiHM=amptiHM)
    else:
        inv.setAmptitude(amptiLM=amptiHM, amptiHM=None)

    # 反演
    yStd = 0.05 * yObs
    sigmaIdRow, rmsIdRow = inv.inversion(
        yObs, yStd, sigmaInit, sigmaRef,
        ratio=1e-6, tol=1e-3, maxIter=20
    )

    # ---------- eval 阶段：始终正演完整两组波形（LM+HM） ----------
    times_full = np.r_[lm_times_full, hm_times_full]
    inv.setFreqtime(times_full)
    signalLM_r['time'] = lm_times_full
    signalHM_r['time'] = hm_times_full
    inv.appliedWaveform(signalLM=signalLM_r, signalHM=signalHM_r)
    # 振幅始终用双波形设置（HM固定，LM即使不用也设上不影响）
    inv.setAmptitude(amptiLM=amptiLM, amptiHM=amptiHM)

    yPred = inv.eval(sigmaIdRow)

    return idRow, sigmaIdRow, rmsIdRow, yPred


# ============================================================
# 主函数：一维反演
# ============================================================
@register("atem_inversion1D_v2")
def run_atem_inversion1D_v2(
    df: pd.DataFrame,
    datas_info: dict,
    callBack: Callable = None,
    overlap_obs_data_num: int = 10,
    system_hm_usedCoulmn: dict = None,
    system_lm_usedCoulmn: dict = None,
    model_layer_thicknesses: List[float] = None,
    system_hm_ramp_on: List[float] = None,
    system_hm_ramp_off: List[float] = None,
    system_lm_ramp_on: List[float] = None,
    system_lm_ramp_off: List[float] = None,
    system_radius: int = 15,
    system_n_turns: int = 4,
    inv_formalInv_num_process: int = 12,
    enable_dual_waveform: bool = True,
    **kwargs,
):
    """
    航空电磁一维反演。

    参数
    ----
    df : pd.DataFrame
        输入数据（通常来自 mask_invalid 或 split_lines 的输出）。
    datas_info : dict
        列配置信息，包含 ``hm_columns`` / ``lm_columns`` / ``hm_times`` / ``lm_times``。
    callBack : Callable
        进度回调 ``(progress, msg)``。
    overlap_obs_data_num : int
        数据叠加点数。
    system_hm_usedCoulmn : dict
        HM 列切片，如 ``{"start": 0, "stop": 24, "step": 1}``。
    system_lm_usedCoulmn : dict
        LM 列切片，如 ``{"start": 0, "stop": 20, "step": 1}``。
    model_layer_thicknesses : list[float]
        模型每层厚度（不含空气层和最底层半无限）。
    system_hm_ramp_on / system_hm_ramp_off : list[float]
        HM 梯形波波形时间。
    system_lm_ramp_on / system_lm_ramp_off : list[float]
        LM 梯形波波形时间。
    system_radius : int
        发射线圈半径（m）。
    system_n_turns : int
        发射线圈匝数。
    inv_formalInv_num_process : int
        并行反演进程数。
    enable_dual_waveform : bool
        是否启用双波形反演。True=LM和HM都参与反演；False=仅用HM反演，
        但最终仍正演两组波形用于对比。

    返回
    ----
    pd.DataFrame
        包含原始数据、反演模型（mod_* 列）和重建数据（re* 列）的 DataFrame。
    """

    def _print(progress: float, msg: str):
        if callBack:
            callBack(progress, msg)
        print(f"[atem_inversion1D_v2] {int(progress * 100)}% - {msg}")

    _print(0.0, "开始反演...")

    # 统一局部变量名
    enableDualWaveform = enable_dual_waveform

    # ---------- 1. 参数准备 ----------
    hm_all_cols = datas_info.get("hm_columns", [])
    lm_all_cols = datas_info.get("lm_columns", [])
    hm_all_times = np.asarray(datas_info.get("hm_times", []))
    lm_all_times = np.asarray(datas_info.get("lm_times", []))

    if not hm_all_cols and not lm_all_cols:
        raise ValueError("datas_info 中缺少 hm_columns/lm_columns，无法识别时间序列列")

    if model_layer_thicknesses is None:
        raise ValueError("缺少参数 model_layer_thicknesses")

    # 列切片
    hm_slice = slice(
        system_hm_usedCoulmn.get("start", 0),
        system_hm_usedCoulmn.get("stop", len(hm_all_cols)),
        system_hm_usedCoulmn.get("step", 1),
    ) if system_hm_usedCoulmn else slice(None)
    lm_slice = slice(
        system_lm_usedCoulmn.get("start", 0),
        system_lm_usedCoulmn.get("stop", len(lm_all_cols)),
        system_lm_usedCoulmn.get("step", 1),
    ) if system_lm_usedCoulmn else slice(None)

    hm_keys = hm_all_cols[hm_slice]
    lm_keys = lm_all_cols[lm_slice]
    hm_times = hm_all_times[hm_slice]
    lm_times = lm_all_times[lm_slice]

    _print(0.05, f"HM 列: {len(hm_keys)} 个, LM 列: {len(lm_keys)} 个")

    # 重建列名
    reHm_columns = [f"re{col}" for col in hm_keys]
    reLm_columns = [f"re{col}" for col in lm_keys]

    # 模型参数
    outModColumns = [f"mod_{idx},({thick})" for idx, thick in enumerate(model_layer_thicknesses)]
    outModColumns.append(f"mod_{len(model_layer_thicknesses)},({model_layer_thicknesses[-1]})")
    n_layers = len(model_layer_thicknesses) + 2
    depth = np.r_[0, np.cumsum(model_layer_thicknesses)]

    _print(0.08, f"模型层数: {n_layers}, 最大深度: {np.sum(model_layer_thicknesses):.1f} m")

    # 波形
    lmAmpFct = get_unitAmpFct(system_lm_ramp_on, system_lm_ramp_off)
    hmAmpFct = get_unitAmpFct(system_hm_ramp_on, system_hm_ramp_off)
    lm_waveform_nodes = np.linspace(system_lm_ramp_on[0], 0, 1001)
    hm_waveform_nodes = np.linspace(system_hm_ramp_on[0], 0, 1001)

    # 初始化模型参数
    epermV = epermH = np.ones(n_layers)
    epermV[0] = 0.0
    epermH[0] = 0.0
    mpermV = mpermH = np.ones(n_layers)
    sigma = np.ones(n_layers) * 0.01
    sigmaInit = np.ones(n_layers - 1) * 0.01 * 1.01
    sigmaRef = np.ones(n_layers - 1) * 0.01

    # enableDualWaveform 已从函数参数传入

    # ---------- 2. 数据叠加 ----------
    _print(0.1, f"数据叠加: overlap={overlap_obs_data_num}")
    data_pd_overlap = overlap_df(df, overlap_obs_data_num)
    _print(0.15, f"叠加完成: {len(data_pd_overlap)} 行")

    # 提取响应
    hm_response = data_pd_overlap[hm_keys].to_numpy(dtype=float)
    lm_response = data_pd_overlap[lm_keys].to_numpy(dtype=float)

    # 提取 mask（999999.99 视为坏点）
    hm_mask = (hm_response == MASK_VALUE).astype(int)
    lm_mask = (lm_response == MASK_VALUE).astype(int)

    # 单位转换: nT/s => T/s => dH/dt
    hm_response = hm_response * 1.0e-9 / (4e-7 * np.pi)
    lm_response = lm_response * 1.0e-9 / (4e-7 * np.pi)

    # ---------- 3. 提取辅助列 ----------
    Ralt_col = _find_col(data_pd_overlap, "Ralt")
    lon_col = _find_col(data_pd_overlap, "lon")
    lat_col = _find_col(data_pd_overlap, "lat")
    utmx_col = _find_col(data_pd_overlap, "utmx")
    utmy_col = _find_col(data_pd_overlap, "utmy")
    galt_col = _find_col(data_pd_overlap, "galt", "galt")
    hm_current_col = _find_col(data_pd_overlap, "current", "current,(A)")
    lm_current_col = _find_col(data_pd_overlap, "current_small", "current_small")

    Ralt = data_pd_overlap[Ralt_col].to_numpy() if Ralt_col else np.zeros(len(data_pd_overlap))
    lon = data_pd_overlap[lon_col].to_numpy() if lon_col else np.zeros(len(data_pd_overlap))
    lat = data_pd_overlap[lat_col].to_numpy() if lat_col else np.zeros(len(data_pd_overlap))
    utmx = data_pd_overlap[utmx_col].to_numpy() if utmx_col else np.zeros(len(data_pd_overlap))
    utmy = data_pd_overlap[utmy_col].to_numpy() if utmy_col else np.zeros(len(data_pd_overlap))
    galt = data_pd_overlap[galt_col].to_numpy() if galt_col else np.zeros(len(data_pd_overlap))
    hm_current = data_pd_overlap[hm_current_col].to_numpy() if hm_current_col else np.ones(len(data_pd_overlap))
    lm_current = data_pd_overlap[lm_current_col].to_numpy() if lm_current_col else np.ones(len(data_pd_overlap))

    # ---------- 4. 构造观测响应和信号对象 ----------
    # 反演时用的观测数据：双波形=LM+HM，单波形=仅HM
    obsResp = np.hstack((lm_response, hm_response)) if enableDualWaveform else hm_response
    # 反演用的时间：双波形=LM+HM，单波形=仅HM
    timesInv = np.r_[lm_times, hm_times] if enableDualWaveform else hm_times
    # 重建列名：无论单双波形，都重建LM+HM两组的列（单波形反演模型仍正演两组时间道用于对比）
    reBuildColumns = reLm_columns + reHm_columns

    signalLM = {
        "nodes": lm_waveform_nodes,
        "amplitudes": lmAmpFct(lm_waveform_nodes),
        "signal": 0,
        "time": lm_times,   # 完整 LM 时间，子进程内根据 mask 过滤
        "nquad": 3,
        "waveform_on": system_lm_ramp_on,
        "waveform_off": system_lm_ramp_off,
    }
    signalHM = {
        "nodes": hm_waveform_nodes,
        "amplitudes": hmAmpFct(hm_waveform_nodes),
        "signal": 0,
        "time": hm_times,   # 完整 HM 时间，子进程内根据 mask 过滤
        "nquad": 3,
        "waveform_on": system_hm_ramp_on,
        "waveform_off": system_hm_ramp_off,
    }

    # ---------- 5. 并行反演 ----------
    nPt = obsResp.shape[0]
    nTimeCh = len(reBuildColumns)   # 重建列总数（LM+HM全部时间道）
    sigmaOut = np.zeros((nPt, n_layers - 1))
    yPredOut = np.zeros((nPt, nTimeCh))  # eval在子进程内按timesIn（完整LM+HM）正演
    rhoOut = np.zeros_like(sigmaOut)
    rmsOut = np.zeros((nPt, 1))

    _print(0.2, f"开始并行反演: {nPt} 个测点, {inv_formalInv_num_process} 进程")

    tasks = []
    for idRow in range(nPt):
        tasks.append((
            idRow,
            obsResp[idRow],
            Ralt[idRow],
            lm_current[idRow],
            hm_current[idRow],
            depth, timesInv,
            sigmaInit, sigmaRef,
            sigma,
            epermH, epermV, mpermH, mpermV,
            signalLM.copy(), signalHM.copy(),
            enableDualWaveform,
            system_radius, system_n_turns,
            lm_mask[idRow], hm_mask[idRow],
            lm_times, hm_times,
        ))

    with ProcessPoolExecutor(max_workers=inv_formalInv_num_process) as executor:
        results = list(executor.map(invert_one_point, tasks))

    for idRow, sigmaIdRow, rmsIdRow, yPred in results:
        sigmaOut[idRow] = sigmaIdRow
        rmsOut[idRow] = rmsIdRow
        yPredOut[idRow] = yPred

    _print(0.9, "反演计算完成")

    # ---------- 6. 组装输出 DataFrame ----------
    rhoOut = 1.0 / sigmaOut
    yPredOut = (4e-7 * np.pi) * yPredOut * 1e9  # dH/dt => dBdt(nT/s)

    out_put_df = pd.DataFrame(rhoOut, columns=outModColumns)
    out_put_df.insert(0, "RMS,(num)", rmsOut)
    out_put_df.insert(0, "Ralt,(m)", Ralt)

    reBuild_pd = pd.DataFrame(yPredOut, columns=reBuildColumns)

    # 重置索引后合并（避免索引不一致）
    data_pd_overlap_reset = data_pd_overlap.reset_index(drop=True)
    out_put_df_reset = out_put_df.reset_index(drop=True)
    reBuild_pd_reset = reBuild_pd.reset_index(drop=True)

    out_DataFrame = pd.concat([data_pd_overlap_reset, out_put_df_reset, reBuild_pd_reset], axis=1)

    out_dataInfo = datas_info.copy()
    out_dataInfo["rehm_columns"] = reHm_columns
    out_dataInfo["relm_columns"] = reLm_columns
    out_dataInfo["mods_columns"] = outModColumns
    out_dataInfo["mods_thicknesses"] = model_layer_thicknesses

    _print(1.0, f"完成，输出 DataFrame: {out_DataFrame.shape}")
    return out_DataFrame, out_dataInfo
