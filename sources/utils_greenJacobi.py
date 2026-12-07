
import numpy as np
import numba as nb
# Numba-settings
_numba_setting = {'nogil': True, 'cache': True}
_numba_with_fm = {'fastmath': True, **_numba_setting}
from numpy import sqrt, exp, abs as np_abs
from dataclasses import dataclass
from typing import List, Tuple, Dict
import warnings
import scipy as sp
import empymod
import time
"""
参数说明：
频率：f [Hz]
角频率：omega = 2 * np.pi * f [rad/s]
拉普拉斯变换量：s = 1j*omega [rad/s]
空间坐标：x, y, z [m]

水平与垂直电导率(electric conductivity, sigma)：sigmaH, sigmaV [S/m]
水平与垂直介电常数(electric permittivity)：epsilonH, epsilonV [F/m]
水平与垂直导纳率(conductivities)：etaH = sigmaH+s*epsilonH [S/m]， etaV = sigmaV + s*epsilonV [S/m]
水平与垂直磁导率(magnetic permeability)：muH, muV [H/m]
水平与垂直阻抗率(resistivity function)：zetaH = s * muH, zetaV = s * muV [Ohm*m]

垂直电导率波数(The wavenumbers related to the vertical conductivity): gamma = sqrt(zetaH * etaV),
水平电导率波数: gamma_bar = sqrt(zetaV * etaH)

TM模式和TE模式：TE模式下没有垂向电场, TM模式下没有垂向磁场.
找到格林函数后，即可根据积分方程计算电磁响应。 

水平径向波数(horizontal radial wavenumber)：kappa = sqrt(k1^2 + k2^2),  Real(k1) > 0,    其中 k1 -> x, k2 -> y, 分别是水平径向波数在x和y方向的分量
垂直波数与垂直导纳率之间的关系：
Gamma = sqrt(etaH/etaV) *sqrt(kappa^2 + gamma^2),
Gamma_bar = sqrt(zetaH/zetaV) *sqrt(kappa^2 + gamma_bar^2)


+---------------+-------+------+------+------+------+------+------+
|                       | electric  source   | magnetic source    |
+    ab的取值    +=======+======+======+======+======+======+======+
|                       | **x**| **y**| **z**| **x**| **y**| **z**|
+---------------+-------+------+------+------+------+------+------+
|               | **x** |  11  |  12  |  13  |  14  |  15  |  16  |
+ **electric**  +-------+------+------+------+------+------+------+
|               | **y** |  21  |  22  |  23  |  24  |  25  |  26  |
+ **receiver**  +-------+------+------+------+------+------+------+
|               | **z** |  31  |  32  |  33  |  34  |  35  |  36  |
+---------------+-------+------+------+------+------+------+------+
|               | **x** |  41  |  42  |  43  |  44  |  45  |  46  |
+ **magnetic**  +-------+------+------+------+------+------+------+
|               | **y** |  51  |  52  |  53  |  54  |  55  |  56  |
+ **receiver**  +-------+------+------+------+------+------+------+
|               | **z** |  61  |  62  |  63  |  64  |  65  |  66  |
+---------------+-------+------+------+------+------+------+------+

层状模型：      
Z轴向下为正， 第n层中，上行电场强度↑: An-, 下行电场强度↓: An+, (正负号表示上下行的方向)

区域: D0,      etaV0, etaH0, zetaV0, zetaH0
深度：z0     ---------------------------------------------------------------- 不向上反射↑： R0+ 为 0,   自顶向下反射系数↓：R1-
区域: D1 
深度：z1     ---------------------------------------------------------------- 自下向上反射系数↑：R1+,    自顶向下反射系数↓：R2-, 
区域: D2
深度：z2     ---------------------------------------------------------------- 自下向上反射系数↑：R2+,    自顶向下反射系数↓：R3-, 
....                                                        
....                                                        源位置： Ds 层     ....
.... 
深度：zn-1   ---------------------------------------------------------------- 自下向上反射系数↑：R(n-1)+, 自顶向下反射系数↓：Rn-, 
区域: Dn,       每层层厚度 dn=zn-zn-1,
....            上行电场强度↑: An-, 下行电场强度↓: An+, (正负号表示上下行的方向)
....            传播因子↑： Wn^u,  传播因子↓： Wn^d
.... 
四个参数:       etaVn, etaHn, zetaVn, zetaHn
深度：zn     ---------------------------------------------------------------- 自下向上反射系数↑：R(n)+,  不向下反射↓：R(n+1)- 为0
区域: Dn+1     etaVn+1, etaHn+1, zetaVn+1, zetaHn+1 

=====================================================================
修订记录 (与 C++ 移植版 octreeEM/src/forward/layeredmod.h 同步, 2026-09):
  【修订A】fields()/fields_with_deriv() 中"测点在源层下方且源不在顶层"
      (lrec>lsrc 且 lsrc!=0) 分支的环行波指数为 ds+dMins (源->上界面->
      反射回下界面), 其导数链中的 exp_and_deriv(GamSrc, ds+dMins) 一致;
      旧版曾误写为 ds+dPlus, 与 empymod.kernel.fields 核对确认.
  【修订B】greenFct()/greenFct_with_deriv() 中 ab=[16,26] 的系数为
      zetaH_lsrc/zetaV_lsrc (empymod 版本), 导数链同步; 旧版曾误写为
      zetaH_lsrc/zetaH_lsrc (恒为1). 仅磁导率各向异性时有差别.
  【修订C】新增跨层数值守卫 guardCrossLayerCancellation +
      GreenLayered_with_deriv 新参数 enforceGuard=True: 电场接收
      (ab 十位∈{1,2,3}) + 跨层 + 测点层 σ<1e-10 的配置在 float64 下
      存在灾难性抵消, 默认抛 ValueError. 判据是接收分量而非源类型.
  【修订D】GreenLayered_with_deriv 新增全空间短路 (对齐 empymod
      isfullspace 早退): 全层物性一致且 xdirect!=False 时, 以及
      ab_calc∈{36,63} 时, 直接返回零场与零雅可比, 避免退化路径 NaN.
      补充: fields() 中 dPlus/ds 初始化为 0, fields_with_deriv() 增加
      单层 (srcAtFirst 与 srcAtLast 同时成立) 分支, 修复单层全空间下
      引用未定义 dPlus / depth 越界的崩溃.
  【修订E】fields() 中 dMins 增加顶层源防御: lsrc==0 时 depth[0]=-inf,
      dMins 赋 0 (只在 lsrc>=1 分支被使用); fields_with_deriv 原本就把
      dMins 放在分支内计算, 无需修改.
  【修订F】删除 GreenLayered_with_deriv 中的调试残留 "sigmaH[1] += dx":
      该语句在正演前暗中扰动模型, 导致正演值与 layeredmod.GreenLayered
      不一致、正演值与自身雅可比不自洽.
  【修订G】删除旧版 greenFct() (带 _J 参数的中间开发版) 中的 5 处调试
      print; 该函数已由 greenFct_with_deriv() 取代, 保留仅为兼容.
  【修订H】GreenLayered_with_deriv 不再无视 dlf_hankel 参数硬编码
      key_101_2009, 改为使用传入参数 (默认值不变).
=====================================================================
"""

def eval_diff(f1,f2,dx):
    return (f1-f2)/dx


PRINT_TEST_INFO = False
"""
===================================================================
基础的数值功能，插值，汉克尔积分,
基础的数值功能，插值，汉克尔积分,
===================================================================
"""

def iuSpline(x, y, *args, **kwargs):
    """插值函数
    Wrap in function so it does not affect import speed."""
    return sp.interpolate.InterpolatedUnivariateSpline(x, y, *args, **kwargs)
# Interpolation function
def spline(values, points, int_pts):
    r"""Return `values` at `points` interpolated in log at `int_pts`."""
    out = iuSpline(np.log(points), values.real)(np.log(int_pts))
    if values.dtype == np.complex128:
        out = out+1j*iuSpline(np.log(points), values.imag)(np.log(int_pts))
    return out

def interpHighOrderMatrix(xWanted, xIn, order = 3):
    r"""
    采用高阶插值。构造n阶插值矩阵,输入x,xi,  使得 yi = interp_matrix @ y
    采用高阶Lagrange插值, order=n 时, 使用n+1个点进行插值
    参数:
        xi: 目标插值点位置 (m,)
        x: 扩展的源点位置 (n,),需要包含xi的范围        
        order: 插值阶数
    返回:
        interp_matrix: 插值矩阵 (m, n)
    """
    xIn = np.asarray(xIn)
    xWanted = np.asarray(xWanted)
    m = len(xWanted)
    n = len(xIn)
    # 特殊情形：单点对单点
    if m == 1 and n == 1:
        return np.array([[1.0]])
    # 检查插值阶数是否过大
    max_order = n - 1
    if order > max_order:
        order = max_order# 降阶
        if order < 1:
            # 如果只有1个点，则退化为常数插值
            # 这里保守返回零阶保持：每个目标点用最近源点的值
            indices = np.searchsorted(xIn, xWanted)
            indices = np.clip(indices, 0, n-1)
            interp_matrix = np.zeros((m, n))
            for i, idx in enumerate(indices):
                interp_matrix[i, idx] = 1.0
            return interp_matrix

    # 对于每个目标点xi，找到其在x中的位置
    indices = np.searchsorted(xIn, xWanted) - 1
    
    # 确保索引在有效范围内
    if order <1:
        raise ValueError('order must be greater than 1')
    
    left_half = order // 2 
    right_half = order // 2 + (1 if order % 2 else 0) # 若为奇数，则加1

    # np.clip(arr, a_min, a_max)函数将数组arr中的元素限制在a_min和a_max之间，如果元素小于a_min，则将其设置为a_min，如果元素大于a_max，则将其设置为a_max
    indices = np.clip(indices, left_half, len(xIn)-1 - right_half) #确保索引在有效范围内, 避免越界
    start_indices = indices - left_half
    end_indices = indices + right_half

    # 构造插值矩阵
    interp_matrix = np.zeros((len(xWanted), len(xIn)))
    for i in range(len(xWanted)):
        idx = indices[i]
        # 确定用于插值的点的范围
        start_idx = idx - left_half
        end_idx = idx + right_half

        x_segment = xIn[start_idx: end_idx+1]
        xi_val = xWanted[i]

        # 计算拉格朗日基函数
        for j, xj in enumerate(x_segment):
            # 计算拉格朗日基函数lj(xi)
            numerator = 1.0
            denominator = 1.0

            for k, xk in enumerate(x_segment):
                if k != j:
                    numerator *= (xi_val - xk)
                    denominator *= (xj - xk)
            lj = numerator / denominator
            interp_matrix[i, start_idx + j] = lj
    return interp_matrix

def lagged_convMatrix(dlfmatrix, interpMatrix, hankel_core, off_dlf):
    # 去掉中间的单维度轴，得到 (nFreq, nLambda)
    Ji_kern = np.squeeze(hankel_core, axis=1)  # 即 hankel_core[:, 0, :]
    # 1. DLF卷积: (nDLF, nLambda) @ (nLambda, nFreq) -> (nDLF, nFreq)
    temp = dlfmatrix @ Ji_kern.T
    # 2. 一次性插值: (nOff, nDlf)@(nDlf, nFreq) -> (nOff, nFreq) 转置 -> (nFreq, nOff)
    Ji_dlf = (interpMatrix @ temp).T
    return Ji_dlf

def lagged_convMatrix_with_deriv(dlfmatrix, interpMatrix, hankel_core, hankel_core_J, off_dlf):
    """
    同时对核函数及其对模型参数的导数执行 DLF 卷积 + 插值。
    链式求导：因为 DLF 和插值都是线性算子，直接作用于 dJ/dm 即可。

    Parameters
    ----------
    hankel_core    : (nFreq, 1, nLambda)
    hankel_core_J  : (nFreq, 1, nLambda, nParam) or None

    Returns
    -------
    Ji_dlf    : (nFreq, nOff)
    Ji_dlf_J  : (nFreq, nOff, nParam) or None
    """
    Ji_kern = np.squeeze(hankel_core, axis=1)           # (nFreq, nLambda)
    temp = dlfmatrix @ Ji_kern.T                        # (nDLF, nFreq)
    Ji_dlf = (interpMatrix @ temp).T                   # (nFreq, nOff)
    # --- 导数部分：同样的线性算子作用在核函数导数上 ---
    if hankel_core_J is not None:
        Ji_kern_J = np.squeeze(hankel_core_J, axis=1)  # (nFreq, nLambda, nParam)
        # DLF 卷积：对每个参数独立做 (nDLF, nLambda) @ (nLambda, nFreq)
        # 结果: (nDLF, nFreq, nParam)
        temp_J = np.einsum('dl,flm->dfm', dlfmatrix, Ji_kern_J)
        # 插值：对每个参数独立做 (nOff, nDLF) @ (nDLF, nFreq)
        # 结果转置后: (nFreq, nOff, nParam)
        Ji_dlf_J = np.einsum('od,dfm->ofm', interpMatrix, temp_J)
        Ji_dlf_J = Ji_dlf_J.transpose(1, 0, 2)
    else:
        Ji_dlf_J = None

    return Ji_dlf, Ji_dlf_J

def lagged_convolution(dlfmatrix, hankel_core,  off_dlf, off):
    #不采用矩阵插值,而是采用spline插值
    # 去掉中间的单维度轴，得到 (nFreq, nLambda)
    Ji_kern = np.squeeze(hankel_core, axis=1)  # 即 hankel_core[:, 0, :]
    # 1. DLF卷积: (nDLF, nLambda) @ (nLambda, nFreq) -> (nDLF, nFreq)
    result_offDlf = dlfmatrix @ Ji_kern.T  # (nDLF, nFreq)
    # 采用spline插值, 获得(nOff, nFreq)
    out = np.zeros((off.size, result_offDlf.shape[1]), dtype=np.complex128)
    for i in range(result_offDlf.shape[1]):
        out[:, i] = spline(result_offDlf[:, i], off_dlf, off)
    return out.T #==> (nFreq, nOff)

def dlf_lagged(signal, filt, int_pts, out_pts, ang_fact, ab):
    """
    执行汉克尔积分,其中
    inp_PJ0, inp_PJ1, inp_PJ0b = signal , 每一个大小为(nLambda,)
    filt    :   hankel滤波系数 (nFilt)
    int_pts :   波数域的波数点 (nlambda,)
    out_pts :   空间域测点数量 (nOff,)
    返回：
    EMField
    """
    signal = list(signal)
    nFilt, nIntOff, nOff = filt.base.size, int_pts.size, out_pts.size      
    #把每个ji的滞后卷积数据，转化为形状为(nIntOff, nFilt)的矩阵
    #这个矩阵的每一行是一个汉克尔积分所需的数据.通过填充0来实现偏移
    # d0,d1,...d(nFilt),    |cutLine|, d(nFilt+1),...,d(nLambda), d0
    # d1,d2,...d(nFilt+1),    |cutLine|, d(nFilt+1),...,d(nLambda), d0, d1
    # d2,d3,...d(nFilt+2),    |cutLine|, d(nFilt+1),...,d(nLambda), d0, d1, d2
    #....
    for i, PJi in enumerate(signal):
        tmp_sig = np.concatenate((np.tile(PJi, int_pts.size).squeeze(),np.zeros(int_pts.size)))
        signal[i]   = tmp_sig.reshape(int_pts.size, -1)[:,:filt.base.size]
    inp_PJ0, inp_PJ1, inp_PJ0b = signal #矩阵形式的数据
    alt_pre = np.zeros(nIntOff, dtype=signal[0].dtype)

    out_noang=alt_pre.copy()
    out_angle=alt_pre.copy()
    np.dot(inp_PJ0, filt.j0, out=out_noang) # J0 是角度无关的
    np.dot(inp_PJ1, filt.j1, out=out_angle) # J1 角度有关的
    if ab in [11, 12, 21, 22, 14, 24, 15, 25]:  # Because of J2
        out_angle /= int_pts# J2(kr) = 2/(kr)*J1(kr) - J0(kr)
    out_angle += np.dot(inp_PJ0b, filt.j0)  #J0b 角度有关的
    
    #插值到nOff点上去
    if len(int_pts) ==1:
        out_signal = ang_fact*out_angle + out_noang
    else:
        out_signal = spline(out_angle[::-1], int_pts[::-1], out_pts)
        out_signal *= ang_fact
        out_signal += spline(out_noang[::-1], int_pts[::-1], out_pts)
    return out_signal/out_pts

def dlf_lagged_fem2tem(femResp, filt, omegas, times, timesExtend, kind="sin"):
    """
    采用滞后卷积来从频率域响应转换到时间域响应
    femResp: (nFreq, nOff)  #需要在外部给他反向排序, 早期道对应高频数据
    freqs:  (nFreq,)
    wantedTimes: (nOff,)
    kind: ['sin', 'cos']
    """
    if kind == "cos":
        femResp = femResp.real
    elif kind == "sin":
        femResp = -femResp.imag
    #第一步, 从频率域到时间域
    # print(f"femResp.shape:{femResp[:,0].shape}, norm:{np.linalg.norm(femResp[:,0])}")
    if True:
        fourierTransformMatrix = fast_hankel_transform_matrix(filt, timesExtend, omegas, type=kind)
        temRespExtend = fourierTransformMatrix @ femResp
    else:
        temRespExtend = np.zeros((timesExtend.size, femResp.shape[1]), dtype=np.float64)
        nFreq, nDlf = omegas.size, filt.base.size
        for idx in range(femResp.shape[1]):
            data = femResp[:, idx][::-1]
            filtFact = getattr(filt, kind)[::-1]
            tmp_sig = np.concatenate((np.tile(data, timesExtend.size).squeeze(),np.zeros(timesExtend.size)))
            sigTemp   = tmp_sig.reshape(timesExtend.size, -1)[:,:filt.base.size]
            temRespExtend[:,idx] = np.dot(sigTemp, filtFact)*(2/np.pi)
    # #第二步, 时间域插值, 从timesExtend到times
    temResp = np.zeros((times.size, femResp.shape[1]), dtype=np.float64)
    for idx in range(femResp.shape[1]):
        temResp[:, idx] = spline(temRespExtend[:, idx], timesExtend, times)
    return temResp

def fast_hankel_transform_matrix(dlf, out_axis, in_axis, type='sin'):
    """
    构造卷积矩阵，使得 step_respOut = conv_matrix @ freqs_response
    参数:
        dlf: DLF对象
        out_axis: 阶跃响应的时刻 (m,)
        in_axis: 输入的频率 (n,)
        type: ['sin','cos','j0','j1'], hankel transform 的类型
        dlf.len + out_axis -1 = len(in_axis)
    """
    dlf_length = len(dlf.base)
    step_length = len(out_axis)
    freqs_length = len(in_axis)
    matrix = np.zeros((step_length,  freqs_length))
    if (dlf_length + step_length -1) != freqs_length:
        print(f"dlf_length:{dlf_length}, step_length:{step_length}, freqs_length:{freqs_length}")
    assert dlf_length + step_length -1 == freqs_length, "dlf_length + out_axis -1 != len(in_axis)"
    start_col = freqs_length - dlf_length
    dlfUsed = np.r_[getattr(dlf, type)] # dlf.sin or dlf.cos
    for i in range(len(out_axis)):
        matrix[i, start_col-i:start_col-i+dlf_length] = dlfUsed
    matrix_diag = np.diag(1/out_axis)
    matrix = matrix_diag @ matrix
    if type =='sin' or type == 'cos':
        matrix *=(2/np.pi)# 傅里叶变换对实信号可以变成sin,cos 在0~inf的积分，积分外面乘以 2/np.pi
    return matrix 

def tem(EMField, omegas, timesExtend, timesWanted, signal, dlf_Fourier = empymod.filters.Fourier().key_81_2009, kind='sin'):
    """
    采用滞后卷积的时频转换
    signal = -1: step-off, 阶跃关断响应
    signal =  1: step-on,  阶跃开启响应
    signal =  0: Impulse,  冲激响应
    """
    if signal in [-1,1]: 
        fact = signal/(1j*omegas).ravel()
        kind = 'cos' if signal < 0 else 'sin'
    else:
        fact = np.ones_like(omegas)
    EMField = EMField*fact[:,np.newaxis]
    #滞后卷积时频转换
    EMField = dlf_lagged_fem2tem(femResp=EMField, filt=dlf_Fourier, omegas=omegas, times=timesWanted, timesExtend=timesExtend, kind=kind)
    return EMField

def tem_matrixFormFunc(EMField, omegas, timesExtend, timesWanted, signal, dlf_Fourier = empymod.filters.Fourier().key_81_2009, kind='sin'):
    if signal in [-1,1]: 
        kind = 'cos' if signal < 0 else 'sin'
        fact = signal/(1j*omegas).ravel()
    else:
        fact = np.ones_like(omegas)
    #频率域到时间域响应
    fourierTransformMatrix = fast_hankel_transform_matrix(dlf=dlf_Fourier, out_axis=timesExtend, in_axis=omegas, type=kind)
    #时间域插值到指定时间
    interpMatrix  = interpHighOrderMatrix(xWanted=np.log(timesWanted), xIn=np.log(timesExtend), order=5)
    transFormMatrix = interpMatrix @ fourierTransformMatrix 
    def transFormFunc(inPutField):
        inPutField = inPutField*fact[:,np.newaxis]
        transField = inPutField.real if kind=='cos' else -inPutField.imag
        EMField = transFormMatrix @ transField
        return EMField
    return transFormFunc(EMField), transFormMatrix, transFormFunc

def gather_PJ(PJ, ang_fact, off, ab):
    """
    汇总数据的J0,J1,J0b成分.
    PJ = (J0, J1, J0b) 
    J0, J1, J0b # (nfreq, nOff)
    """
    J0_, J1_, J0b_ = PJ
    nFreq, nOff = J0_.shape
    PJ1 = np.zeros((nFreq, nOff), dtype=np.complex128)
    PJ0 = np.zeros((nFreq, nOff), dtype=np.complex128)
    # 组合、角度因子处理
    if J1_ is not None:
        PJ1 += ang_fact[None,:]*J1_
        if ab in [11, 12, 21, 22, 14, 24, 15, 25]:  # Because of J2# J2(kr) = 2/(kr)*J1(kr) - J0(kr) 
            PJ1 /= off[None,:]#2/k在J1中已经包含, 需要处理积分符号外面的1/r
    if J0_ is not None:
        PJ0 += J0_
    if J0b_ is not None:
        PJ0 += ang_fact[None,:]*J0b_
    return PJ0 + PJ1

def gather_PJ_with_deriv(PJ, PJ_J, ang_fact, off, ab):
    """
    汇总数据的 J0, J1, J0b 成分及其对模型参数的导数。
    
    Parameters
    ----------
    PJ    : tuple(J0, J1, J0b)          # 每个元素 (nFreq, nOff)
    PJ_J  : tuple(J0_J, J1_J, J0b_J)    # 每个元素 (nFreq, nOff, nParam) 或 None
    ang_fact : (nOff,)
    off      : (nOff,)
    ab       : int
    
    Returns
    -------
    field    : (nFreq, nOff)
    field_J  : (nFreq, nOff, nParam) 或 None
    """
    J0_, J1_, J0b_ = PJ
    J0_J, J1_J, J0b_J = PJ_J
    nFreq, nOff = J0_.shape
    
    PJ1   = np.zeros((nFreq, nOff), dtype=np.complex128)
    PJ0   = np.zeros((nFreq, nOff), dtype=np.complex128)
    
    # 导数容器：只有当至少一个导数分量非 None 时才真正分配
    has_deriv = any(j is not None for j in (J0_J, J1_J, J0b_J))
    if has_deriv:
        nParam = next(j.shape[2] for j in (J0_J, J1_J, J0b_J) if j is not None)
        PJ1_J = np.zeros((nFreq, nOff, nParam), dtype=np.complex128)
        PJ0_J = np.zeros((nFreq, nOff, nParam), dtype=np.complex128)
    else:
        PJ1_J = None
        PJ0_J = None

    # --- J1 成分 ---
    if J1_ is not None:
        PJ1 += ang_fact[None, :] * J1_
        if has_deriv and J1_J is not None:
            PJ1_J += ang_fact[None, :, None] * J1_J
        
        if ab in [11, 12, 21, 22, 14, 24, 15, 25]:
            PJ1 /= off[None, :]
            if has_deriv and PJ1_J is not None:
                PJ1_J /= off[None, :, None]

    # --- J0 成分 ---
    if J0_ is not None:
        PJ0 += J0_
        if has_deriv and J0_J is not None:
            PJ0_J += J0_J

    # --- J0b 成分 ---
    if J0b_ is not None:
        PJ0 += ang_fact[None, :] * J0b_
        if has_deriv and J0b_J is not None:
            PJ0_J += ang_fact[None, :, None] * J0b_J

    field = PJ0 + PJ1
    field_J = PJ0_J + PJ1_J if has_deriv else None
    return field, field_J

def tem_matrixFormFunc_with_deriv(interpMatrix, fourierTransformMatrix, EMField, EMField_J, omegas, timesExtend, timesWanted, signal, dlf_Fourier=empymod.filters.Fourier().key_81_2009, kind='sin'):
    """
    频率域 -> 时间域 的矩阵形式转换，同时返回正演值与对模型参数的导数。
    Parameters
    ----------
    EMField     : (nFreq, nOff)
    EMField_J   : (nFreq, nOff, nParam) or None
    omegas      : (nFreq,)
    timesExtend : (nExtend,)
    timesWanted : (nTimes,)
    signal      : int
    dlf_Fourier : DLF 滤波器对象
    kind        : str, 'sin' or 'cos'
    
    Returns
    -------
    outField      : (nTimes, nOff)
    outField_J    : (nTimes, nOff, nParam) or None
    transFormMatrix : (nTimes, nFreq)
    transFormFunc   : callable, 只处理正演
    transFormFunc_J : callable, 只处理导数
    """
    # --- 1. 确定 fact 与 kind（与模型参数无关）---
    if signal in [-1, 1]:
        kind = 'cos' if signal < 0 else 'sin'
        fact = signal / (1j * omegas).ravel()
    else:
        fact = np.ones_like(omegas)

    transFormMatrix = interpMatrix @ fourierTransformMatrix   # (nTimes, nFreq)

    # --- 3. 正演闭包 ---
    def transFormFunc(transFormMatrix, inPutField):
        inPutField = inPutField * fact[:, np.newaxis]
        transField = inPutField.real if kind == 'cos' else -inPutField.imag
        return transFormMatrix @ transField                       # (nTimes, nOff)

    # --- 4. 导数闭包（链式求导：fact、实部/虚部、矩阵都是线性/常数算子）---
    def transFormFunc_J(transFormMatrix, inPutField_J):
        # fact 不含模型参数，直接外乘
        inPutField_J = inPutField_J * fact[:, np.newaxis, np.newaxis]   # (nf, nOff, nParam)
        # 实部/虚部对实模型参数可交换顺序
        transField_J = inPutField_J.real if kind == 'cos' else -inPutField_J.imag
        # 矩阵乘法：对 nParam 每个切片独立执行
        # (nTimes, nFreq) @ (nFreq, nOff, nParam) -> (nTimes, nOff, nParam)
        return np.einsum('tf,fpn->tpn', transFormMatrix, transField_J)

    # --- 5. 执行计算 ---
    outField = transFormFunc(transFormMatrix,EMField)
    outField_J = transFormFunc_J(transFormMatrix, EMField_J) if EMField_J is not None else None

    return outField, outField_J, transFormMatrix, transFormFunc, transFormFunc_J

"""一维正反演核心功能
===================================================================
核心功能
===================================================================
"""

def checkDepth(depth):
    # 给depth添加-∞作为第一层
    # 第0层就是 -infinity 到 first interface
    depth = np.atleast_1d(depth)
    if depth.size == 0:
        depth = np.array([-np.inf, ])
    else:
        if depth[0] != -np.inf:
            depth = np.r_[-np.inf, depth]
        if depth[-1] == np.inf:
            depth = depth[:-1]
    return depth

def get_dlf_points_(dlf, wanted_axis: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    获取计算wanted_axis需要的滞后卷积的频率点, 和拓展的wanted_axis的点
    """
    base = dlf.base
    dlf_space = np.squeeze(np.log(dlf.factor)) #space = np.log(dlf.factor)
    in_axis_max = base.max()/wanted_axis.min()
    in_axis_min = base.min()/wanted_axis.max()
    # 最小到最大有多少个区间 (会导致需要计算的step响应比原有的多，然后插值)
    block_counts = np.log(in_axis_max/in_axis_min)/dlf_space
    if np.isclose(block_counts, np.round(block_counts), atol=1e-8):# 若极其接近最近的整数点，例如算出来103.0, 直接取103
        block_counts = int(np.round(block_counts))
    else:
        block_counts = int(np.ceil(block_counts))
    omega_needed = in_axis_min*np.exp(np.arange(0, block_counts+1, 1)*dlf_space)
    r_extended_len = len(omega_needed) - len(base) +1
    wanted_axis_extend = np.exp(np.arange(r_extended_len-1, -1, -1)*dlf_space)
    wanted_axis_extend = wanted_axis.max()/np.exp(np.arange(r_extended_len-1, -1, -1)*dlf_space)
    return omega_needed, wanted_axis_extend

def get_off_angle(src: np.ndarray, rec: np.ndarray, nSrc: int, nRec: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    计算发射源(nSrc个)和测点(nRec个)之间的的水平面角度 theta [rad] 和水平偏移量 offset [m]
    角度，记为从X轴开始沿着逆时针方向的角度，逆时针为正，顺时针为负
    theta.shape(nsrc*nrec)
    """
    nsrc = src.shape[1]
    nrec = rec.shape[1]
    off = np.empty((nrec*nsrc,))
    angle = np.empty((nrec*nsrc,))
    for i in range(nsrc):
        xco = rec[0] - src[0][i]  # X-coordinates  [m]
        yco = rec[1] - src[1][i]  # Y-coordinates  [m]
        off[i*nrec:(i+1)*nrec] = np.sqrt(xco*xco + yco*yco)  # Offset   [m]
        angle[i*nrec:(i+1)*nrec] = np.arctan2(yco, xco)      # Angle  [rad]
    off = np.where(off<1e-9, 1e-9, off) # 防止除0
    return off, angle

def angle_factor(angle, ab, msrc, mrec):
    """
    计算汉克尔积分的角度因子。在如下公式中出现的正弦和余弦函数因子
    Eqs 105-107, 111-116, 119-121, 123-128.
    angle: 每个测点对应的水平角度，shape(nrec*nsrc,)
    """
    # 33/66 are completely symmetric and hence independent of angle
    if ab in [33, ]:
        return np.ones(angle.size)

    # Evaluation angle
    eval_angle = angle.copy()

    # Add pi if receiver is magnetic (reciprocity), but not if source is
    # electric, because then source and receiver are swapped, ME => EM:
    # G^me_ab(s, r, e, z) = -G^em_ba(r, s, e, z).
    if mrec and not msrc:
        eval_angle += np.pi

    # Define fct (cos/sin) and angles to be tested
    if ab in [11, 22, 15, 24, 13, 31, 26, 35]:
        fct = np.cos
        test_ang_1 = np.pi/2
        test_ang_2 = 3*np.pi/2
    else:
        fct = np.sin
        test_ang_1 = np.pi
        test_ang_2 = 2*np.pi

    if ab in [11, 22, 15, 24, 12, 21, 14, 25]:
        eval_angle *= 2

    # Get factor
    ang_fact = fct(eval_angle)

    # Ensure cos([pi/2, 3pi/2]) and sin([pi, 2pi]) are zero (floating pt issue)
    ang_fact[np.isclose(np.abs(eval_angle), test_ang_1, 1e-10, 1e-14)] = 0
    ang_fact[np.isclose(np.abs(eval_angle), test_ang_2, 1e-10, 1e-14)] = 0

    return ang_fact

def G_fullspace(src, rec, freq, sigmaH, sigmaV, epermH, epermV, mpermH, mpermV,  ab):
    """
    计算均匀空间的格林函数
    ab: 发射源和接受点的方向， a:接收点方向， b:发射源方向
    epermH, epermV: 介质的相对水平/垂直介电常数
    mpermH, mpermV: 媒介的相对水平/垂直磁导率
    """
    epsilon_0 = 8.854e-12 # 真空的电导率 [F/m]
    mu_0 = np.pi*4e-7 # 真空的磁导率 [H/m]
    omega = 2*np.pi*freq
    s = 1j*omega
    epsilonH = epermH*epsilon_0
    epsilonV = epermV*epsilon_0
    muH = mpermH*mu_0
    muV = mpermV*mu_0

    etaH = sigmaH + 1j*omega*epsilonH
    etaV = sigmaV + 1j*omega*epsilonV
    zetaH = 1j*omega*muH
    zetaV = 1j*omega*muV
    gamma = np.sqrt(zetaH*etaV)
    gamma_bar = np.sqrt(zetaV*etaH)

    r = np.sqrt((src[0]-rec[0])**2 + (src[1]-rec[1])**2)# 水平距离
    h = np.abs(src[2]-rec[2]) # 垂直距离
    R = np.sqrt(r**2 + etaH/etaV*h**2)
    R_bar = np.sqrt(r**2 + zetaH/zetaV*h**2)

    def G_hat(rec,src):
        return exp(-gamma*R)/(4*np.pi*R*np.sqrt(etaH/etaV))
    def G_hat_bar(rec,src):
        return exp(-gamma_bar*R_bar)/(4*np.pi*R_bar*np.sqrt(zetaH/zetaV))
    def deltaFct(alpha, beta):
        return 1 if alpha==beta else 0
    def get_ab(ab):
        a = ab//10
        b = ab%10
        return a, b
    

    """
    ab in [11, 12, 13,
           21, 22, 23,
           31, 32, 33]
    对应的G:
    [   Gab_ee, Gab_ee, Gab_ee
        Gab_ee, Gab_ee, Gab_ee
        G3a_ee, G3a_ee, G33_ee]
    """
    def G33_em(ab):
        """
        eq. 52, 计算磁偶极子激发的均匀介质垂直电场, ab必须等于36
        ab in [36]
        """
        return 0.0

    def Gab_ee(ab):
        """
        eq.46, Gab_ee_00, (特殊情况)源和接收点水平位置重合，
        eq.44.5(eq44~eq45中间没编号那个), Gab_ee, 电偶极子激发的水平电场
        ab in [11, 12, 13,
               21, 22, 23]
        """
        delta_ab = 1 if ab in [11, 22] else 0
        if np.isclose(r, 0.0): # eq.46, Gab_ee_00, (特殊情况)源和接收点水平位置重合， 无法计算            
            Gab_ee = -delta_ab*(
                (etaV/(etaH*h**2) + gamma/h * np.sqrt(etaV/etaH))*(1/etaH) + zetaV/2 + gamma**2/(2*etaH)
                )*(
                    np.exp(-np.sqrt(etaH*zetaH)*h)/(4*np.pi*h)
                )
        else:# eq.44-45, Gab_ee, 之间那个， 电偶极子激发的水平电场
            alpha,beta = get_ab(ab)
            xa = rec[alpha-1] - src[alpha-1]
            xb = rec[beta-1] - src[beta-1]
            GHat = G_hat(rec, src)
            GHat_bar = G_hat_bar(rec, src)
            Gab_ee =(
                ((3*xa*xb/(R**2)-delta_ab)*(1/R**2 + gamma/R)*(1/etaV) +zetaH*xa*xb/(R**2))*GHat
                -zetaH*delta_ab*GHat_bar
                -zetaH*(xa*xb/(r**2))*(GHat-GHat_bar)
                -np.sqrt(zetaH)*(2*xa*xb/(r**2) - delta_ab)*(
                    (np.exp(-gamma*R)-np.exp(-gamma_bar*R_bar))/(4*np.pi*np.sqrt(etaH)*r**2)
                )
            )
        return Gab_ee
        
    def G33_ee(ab):
        """
        eq.48, G33_ee, 垂直电偶极子的垂直电场，
        ab in [33]
        """
        x3_x3s = rec[2]-src[2]
        G33_ee = (
            (3*((etaH*x3_x3s)/(etaV*R))**2 -etaH/etaV)
            *(1/R**2 + gamma/R)
            + ((etaH* x3_x3s**2 )/(etaV* R**2) - 1)*etaH*zetaH
        )*G_hat(rec, src)/etaV
        return G33_ee
    
    def G3a_ee(ab):
        """
        eq.47, G3a_ee, 垂直电偶极子的垂直电场,
        ab in [31, 32]
        """
        x3_x3s = rec[2]-src[2]
        alpha, beta = get_ab(ab)
        xa = rec[beta-1]-src[beta-1]
        G3a_ee = (
            (etaH*x3_x3s*xa/(etaV* R**2))
            *(3/R**2 + 3*gamma/R + gamma**2)
            *G_hat(rec, src)/etaV
        )
        return G3a_ee


    if ab ==36:
        return G33_em(ab)
    if ab in [11, 12, 13,  21, 22, 23]:
        return Gab_ee(ab)
    if ab in [31, 32]:
        return G3a_ee(ab)
    if ab in [33]:
        return G33_ee(ab)

def check_SrcRec(src_or_rec, depth: np.ndarray) -> Tuple[np.ndarray, float, int]:
    """
    检查并标准化源点/测点输入，返回统一坐标、高度和层号。
    参数:
        src_or_rec: [xArr, yArr, z]
                    - xArr, yArr: 标量、列表或1D数组，长度须为 n 或 1
                    - z: 标量（强制所有点在同一高度）
        depth: 层界面的 z 坐标，1D数组，长度 >= 2
               例: [0, 100, 200]（深度向下递增）或 [0, -100, -200]（z向上为正）
    返回:
        coords3d: 标准化坐标，形状 (3, n)
        zOut:      统一高度，float
        Id_layer:  层编号（从0开始），int
    """
    # ---------- 1. 解析输入结构 ----------
    try:
        if hasattr(src_or_rec, '__len__') and len(src_or_rec) == 3:
            x_raw, y_raw, z_raw = src_or_rec[0], src_or_rec[1], src_or_rec[2]
        else:
            raise ValueError("src_or_rec 必须是长度为3的序列 [xArr, yArr, z]")
    except Exception as e:
        raise ValueError(f"输入格式错误: {e}")
    
    # ---------- 2. 检查 z 为标量 ----------
    z_arr = np.asarray(z_raw)
    if z_arr.ndim != 0 and z_arr.size != 1:
        raise ValueError(f"z 必须是标量（所有点须在同一高度），当前 z={z_raw}")
    zOut = float(z_arr.ravel()[0])
    
    # ---------- 3. 处理 x, y 并检查广播兼容性 ----------
    x = np.asarray(x_raw, dtype=np.float64).ravel()
    y = np.asarray(y_raw, dtype=np.float64).ravel()

    if x.size == 0 or y.size == 0:
        raise ValueError("xArr 或 yArr 不能为空")

    if x.size != 1 and y.size != 1 and x.size != y.size:
        raise ValueError(
            f"x 和 y 长度不兼容: x={x.size}, y={y.size}。两者必须为 n 或 1"
        )
    # 广播到统一长度 n
    n = max(x.size, y.size)
    if x.size == 1 and n > 1:
        x = np.full(n, x[0], dtype=np.float64)
    if y.size == 1 and n > 1:
        y = np.full(n, y[0], dtype=np.float64)

    # ---------- 4. 标准化坐标 ----------
    coords_out3d = np.array([x, y, np.full(n, zOut, dtype=np.float64)])
    
    # ---------- 6. 判断层号 ----------
    depth = np.asarray(depth, dtype=np.float64)
    idLayer_out   = np.digitize(zOut, depth, right=(depth[-1] > depth[0]))-1

    return coords_out3d, zOut, idLayer_out

def check_ab_reciprocity(ab):
    r"""
    检查输入的源点/测点配置.
    并根据互易定理，返回调整后的源点/测点配置.

    输入: ab的配置

    输出: ab_adjusted, msrc, mrec:
        :ab: 调整后ab的配置(此时为计算电场的配置)
        :msrc: 源点是否为磁性源
        :mrec: 测点是否为磁场

    +---------------+-------+------+------+------+------+------+------+
    |                       | electric  source   | magnetic source    |
    +    ab的取值    +=======+======+======+======+======+======+======+
    |                       | **x**| **y**| **z**| **x**| **y**| **z**|
    +---------------+-------+------+------+------+------+------+------+
    |               | **x** |  11  |  12  |  13  |  14  |  15  |  16  |
    + **electric**  +-------+------+------+------+------+------+------+
    |               | **y** |  21  |  22  |  23  |  24  |  25  |  26  |
    + **receiver**  +-------+------+------+------+------+------+------+
    |               | **z** |  31  |  32  |  33  |  34  |  35  |  36  |
    +---------------+-------+------+------+------+------+------+------+
    |               | **x** |  41  |  42  |  43  |  44  |  45  |  46  |
    + **magnetic**  +-------+------+------+------+------+------+------+
    |               | **y** |  51  |  52  |  53  |  54  |  55  |  56  |
    + **receiver**  +-------+------+------+------+------+------+------+
    |               | **z** |  61  |  62  |  63  |  64  |  65  |  66  |
    +---------------+-------+------+------+------+------+------+------+
    """
    try:
        ab = int(ab)
    except TypeError as e:
        raise TypeError("<ab> must be an integer.") from e

    # Check src and rec orientation (<ab> for alpha-beta)
    # pab: all possible values that <ab> can take
    pab = [11, 12, 13, 14, 15, 16, 21, 22, 23, 24, 25, 26,
           31, 32, 33, 34, 35, 36, 41, 42, 43, 44, 45, 46,
           51, 52, 53, 54, 55, 56, 61, 62, 63, 64, 65, 66]
    if ab not in pab:
        raise ValueError(f"<ab> must be one of: {pab}; <ab> provided: {ab}.")
    #检查源或者观测场是否为磁性的
    msrc = ab % 10 > 3   # If True: magnetic src
    mrec = ab // 10 > 3  # If True: magnetic rec
    # 若观测场为磁场,根据互易定理切换源点/测点配置
    if mrec:
        if msrc:
            # G^mm_ab(s, r, e, z) = -G^ee_ab(s, r, -z, -e)
            # 需要交换介质的参数并乘以负号，并对结果乘以负号
            ab_calc = ab - 33  # -30 : mrec->erec; -3: msrc->esrc
        else:
            # G^me_ab(s, r, e, z) = -G^em_ba(r, s, e, z)
            # 需要交换源和测点位置，并对结果乘以负号
            ab_calc = ab % 10*10 + ab // 10  # Swap alpha/beta
    else:
        ab_calc = ab
    return ab_calc, msrc, mrec

def calc_rloc_with_deriv(etaH, Gamma, idz, pm, eps=1e-30):
    """
    计算局部反射系数及其对 etaH 和 Gamma 的偏导数。
    返回：
        rloc : (nFreq, nOff, nLambda)
        dr_detaH_cur : (nFreq, nOff, nLambda) 对 etaH[:, idz+pm] 的导数
        dr_detaH_near : (nFreq, nOff, nLambda) 对 etaH[:, idz] 的导数
        dr_dGamma_cur : (nFreq, nOff, nLambda) 对 Gamma[:,:,idz,:] 的导数
        dr_dGamma_near : (nFreq, nOff, nLambda) 对 Gamma[:,:,idz+pm,:] 的导数
    """
    # 提取需要的切片
    g_cur = Gamma[:, :, idz, :]          # (nFreq, nOff, nLambda)
    g_near = Gamma[:, :, idz+pm, :]      # (nFreq, nOff, nLambda)
    e_cur = etaH[:, idz+pm][:, None, None]  # (nFreq, 1, 1)
    e_near = etaH[:, idz][:, None, None]    # (nFreq, 1, 1)

    f1 = e_cur * g_cur
    f2 = e_near * g_near
    B = f1 + f2
    # 避免除零，添加小量
    B2 = B * B + eps
    inv_B2 = 1.0 / B2

    rloc = (f1 - f2) / B  # (nFreq, nOff, nLambda)

    # 导数因子
    factor_up = 2.0 * f2 * inv_B2
    factor_low = -2.0 * f1 * inv_B2

    dr_dGamma_cur = factor_up * e_cur
    dr_dGamma_near = factor_low * e_near
    dr_detaH_cur = factor_up * g_cur
    dr_detaH_near = factor_low * g_near

    return rloc, dr_detaH_cur, dr_detaH_near, dr_dGamma_cur, dr_dGamma_near

def reflections(depth, etaH, Gamma, lrec, lsrc):
    r"""计算反射系数Rp,Rm,eq.64 和eq.65
    lrec : 接受点所在层编号, 所在层为  z=z(n-1)~z=z(n), 对应着层区域为 depth[lrec]~depth[lrec+1]
    Rplus: R+,是从下往上的全反射系数，在z=z(n)界面
    Rmins: R-,是从上往下的全反射系数，在z=z(n-1)界面
    TE模式：
        zetaH: 垂直阻抗率, zetaH.shape = (nFreq, nLayer)
        GammaBar: TE模式, Gamma.shape = (nFreq, nOff, nLayer, nLambda)
    TM模式:
        etaH: 水平导纳, etaH.shape = (nFreq, nLayer)
        Gamma: TM模式, Gamma.shape = (nFreq, nOff, nLayer, nLambda)
    """
    nFreq, nOff, nLayer, nLambda = Gamma.shape
    maxl = max([lrec, lsrc])
    minl = min([lrec, lsrc])

    #eq.65, 只保存minl~maxl这些层的全反射系数，不保存两侧的
    nSave = maxl-minl+1
    # R-,是上界面从上往下的全反射系数, Rn-, 是定义在界面 Z(n-1)的
    RnMins = np.zeros_like(Gamma[:, :, :nSave, :]) #最上层为0
    # R+,是下界面从下往上的全反射系数, Rn+, 是定义在界面 Z(n)的
    RnPlus = np.zeros_like(Gamma[:, :, :nSave, :]) #最下层为0
    
    #从顶层计算到最大层 maxl的上, 计算出 Rmins, 只保存maxl~minl这些层的全反射系数
    pm = -1 #当前计算的是向下的反射系数
    tRef_last = np.zeros_like(Gamma[:, :, 0, :])  # 最顶层上方无介质, 初始化为0
    layerCount = np.arange(1, maxl+1, 1) #需要遍历的界面
    for idz in layerCount:
        #eq.64, 计算当前层全反射系数 Rn_pm,eq.65, 计算当前层局部反射系数 rloc_pm
        rnloc, dr_detaH_idz, dr_detaH_idzpm, dr_dGamma_idz, dr_dGamma_idzpm = calc_rloc_with_deriv(etaH, Gamma, idz, pm)
        
        if idz == layerCount[0]:
            RnMins_idz = rnloc.copy()
        else:
            dn_pm = depth[idz+pm+1]-depth[idz+pm]
            facter1 = rnloc + tRef_last*np.exp(-2*Gamma[:,:,idz+pm,:]*dn_pm)
            facter2 = 1 + rnloc*tRef_last*np.exp(-2*Gamma[:,:,idz+pm,:]*dn_pm)
            RnMins_idz   = facter1/facter2
        if idz >= minl:#保存minl~maxl这些层的全反射系数
            RnMins[:, :, idz-minl, :] = RnMins_idz
        #进入下一层之前, 保存上一层的全反射系数用于迭代
        tRef_last = RnMins_idz

    #从底层计算到最小层 minl的下, 计算出 Rplus, 只保存minl~maxl这些层的全反射系数
    pm = 1 #当前计算的是向上的反射系数
    tRef_last = np.zeros_like(Gamma[:, :, 0, :])  # 最底层下方无介质, 初始化为0
    layerCount = np.arange(nLayer-2, minl-1, -1)
    for idz in layerCount:
        #eq.64, 计算当前层全反射系数 Rn_pm,eq.65, 计算当前层局部反射系数 rloc_pm
        rnloc, dr_detaH_idz, dr_detaH_idzpm, dr_dGamma_idz, dr_dGamma_idzpm = calc_rloc_with_deriv(etaH, Gamma, idz, pm)
        if idz == layerCount[0]:
            RnPlus_idz = rnloc.copy()
        else:
            ddepth  = depth[idz+pm+1]-depth[idz+pm]
            facter1 = rnloc + tRef_last*np.exp(-2*Gamma[:,:,idz+pm,:]*ddepth )
            facter2 = 1 + rnloc*tRef_last*np.exp(-2*Gamma[:,:,idz+pm,:]*ddepth )
            RnPlus_idz   = facter1/facter2

        if idz <=maxl:#保存minl~maxl这些层的全反射系数
            RnPlus[:, :, idz-minl, :] = RnPlus_idz
        #进入下一层之前, 保存上一层的全反射系数用于迭代
        tRef_last = RnPlus_idz

    return RnPlus, RnMins

def reflections_with_deriv(depth, etaH, Gamma, lrec, lsrc):
    r"""
    计算反射系数 Rp, Rm，及其对 etaH 和 Gamma 的偏导数。
    
    返回:
        RnPlus, RnMins: 
            形状 (nFreq, nOff, nSave, nLambda)
        dRnPlus_detaH, dRnMins_detaH: 
            形状 (nFreq, nOff, nSave, nLambda, nLayer)
        dRnPlus_dGamma, dRnMins_dGamma: 
            形状 (nFreq, nOff, nSave, nLambda, nLayer)
    """
    nFreq, nOff, nLayer, nLambda = Gamma.shape
    maxl = max([lrec, lsrc])
    minl = min([lrec, lsrc])
    nSave = maxl - minl + 1
    
    # 预分配输出
    RnMins = np.zeros_like(Gamma[:, :, :nSave, :])
    RnPlus = np.zeros_like(Gamma[:, :, :nSave, :])
    
    # 预分配导数输出
    dtype = etaH.dtype
    dRnMins_detaH  = np.zeros((nFreq, nOff, nSave, nLambda, nLayer), dtype=dtype)
    dRnMins_dGamma = np.zeros((nFreq, nOff, nSave, nLambda, nLayer), dtype=dtype)
    dRnPlus_detaH  = np.zeros((nFreq, nOff, nSave, nLambda, nLayer), dtype=dtype)
    dRnPlus_dGamma = np.zeros((nFreq, nOff, nSave, nLambda, nLayer), dtype=dtype)
    
    # 辅助：递归中需要维护的累积导数缓存
    # tRef_last 形状: (nFreq, nOff, nLambda)
    # dtRef_detaH 形状: (nFreq, nOff, nLambda, nLayer)
    zero_tref = np.zeros_like(Gamma[:, :, 0, :])
    zero_dtref = np.zeros((nFreq, nOff, nLambda, nLayer), dtype=dtype)
    
    # ============================================================
    # 1. Rm (minus, 从上往下), pm = -1
    # ============================================================
    pm = -1
    layerCount = np.arange(1, maxl + 1, 1)
    tRef_last = zero_tref.copy()
    dtRef_detaH = zero_dtref.copy()
    dtRef_dGamma = zero_dtref.copy()
    
    for idz in layerCount:
        rnloc, dr_detaH_cur, dr_detaH_near, dr_dGamma_cur, dr_dGamma_near = \
            calc_rloc_with_deriv(etaH, Gamma, idz, pm)
        
        if idz == layerCount[0]:
            # 最顶层：无外侧递归项，R = rloc
            RnMins_idz = rnloc.copy()
            dRn_detaH = zero_dtref.copy()
            dRn_dGamma = zero_dtref.copy()
            # rloc 对 etaH[:, idz+pm] 和 etaH[:, idz] 的导数
            dRn_detaH[..., idz + pm] = dr_detaH_cur      # e_cur = etaH[:, idz-1]
            dRn_detaH[..., idz] = dr_detaH_near          # e_near = etaH[:, idz]
            # rloc 对 Gamma[:,:,idz,:] 和 Gamma[:,:,idz+pm,:] 的导数
            dRn_dGamma[..., idz] = dr_dGamma_cur         # g_cur
            dRn_dGamma[..., idz + pm] = dr_dGamma_near   # g_near
        else:
            # 递归项：穿过层 idz+pm (即 idz-1)
            dn_pm = depth[idz + pm + 1] - depth[idz + pm]
            gamma_layer = Gamma[:, :, idz + pm, :]       # 被穿过的层
            E = np.exp(-2.0 * gamma_layer * dn_pm)
            T = tRef_last * E
            
            denom = 1.0 + rnloc * T
            denom_sq = denom * denom
            dR_dr = (1.0 - T * T) / denom_sq
            dR_dT = (1.0 - rnloc * rnloc) / denom_sq
            
            RnMins_idz = (rnloc + T) / denom
            
            # --- 计算 dT/dp ---
            # T = tRef_last * E
            # dT/detaH = dtRef/detaH * E  (E 不直接依赖 etaH)
            dT_detaH = dtRef_detaH * E[..., None]
            
            # dT/dGamma = dtRef/dGamma * E + tRef_last * dE/dGamma
            dT_dGamma = dtRef_dGamma * E[..., None]
            dE_dgamma = E * (-2.0 * dn_pm)               # dE/d(gamma_layer)
            dT_dGamma[..., idz + pm] += tRef_last * dE_dgamma
            
            # --- 组合链式法则：dRn/dp = dR/dr * dr/dp + dR/dT * dT/dp ---
            # etaH 部分
            dRn_detaH = dR_dT[..., None] * dT_detaH
            dRn_detaH[..., idz + pm] += dR_dr * dr_detaH_cur
            dRn_detaH[..., idz] += dR_dr * dr_detaH_near
            
            # Gamma 部分
            dRn_dGamma = dR_dT[..., None] * dT_dGamma
            dRn_dGamma[..., idz] += dR_dr * dr_dGamma_cur
            dRn_dGamma[..., idz + pm] += dR_dr * dr_dGamma_near
        
        # 保存当前层的值和导数
        if idz >= minl:
            idx_save = idz - minl
            RnMins[:, :, idx_save, :] = RnMins_idz
            dRnMins_detaH[:, :, idx_save, :, :] = dRn_detaH
            dRnMins_dGamma[:, :, idx_save, :, :] = dRn_dGamma
        
        # 推进递归
        tRef_last = RnMins_idz
        dtRef_detaH = dRn_detaH
        dtRef_dGamma = dRn_dGamma
    
    # ============================================================
    # 2. Rp (plus, 从下往上), pm = 1
    # ============================================================
    pm = 1
    layerCount = np.arange(nLayer - 2, minl - 1, -1)
    tRef_last = zero_tref.copy()
    dtRef_detaH = zero_dtref.copy()
    dtRef_dGamma = zero_dtref.copy()
    
    for idz in layerCount:
        rnloc, dr_detaH_cur, dr_detaH_near, dr_dGamma_cur, dr_dGamma_near = \
            calc_rloc_with_deriv(etaH, Gamma, idz, pm)
        
        if idz == layerCount[0]:
            RnPlus_idz = rnloc.copy()
            dRn_detaH = zero_dtref.copy()
            dRn_dGamma = zero_dtref.copy()
            dRn_detaH[..., idz + pm] = dr_detaH_cur      # e_cur = etaH[:, idz+1]
            dRn_detaH[..., idz] = dr_detaH_near          # e_near = etaH[:, idz]
            dRn_dGamma[..., idz] = dr_dGamma_cur         # g_cur
            dRn_dGamma[..., idz + pm] = dr_dGamma_near   # g_near
        else:
            dn_pm = depth[idz + pm + 1] - depth[idz + pm]
            gamma_layer = Gamma[:, :, idz + pm, :]       # 被穿过的层 idz+1
            E = np.exp(-2.0 * gamma_layer * dn_pm)
            T = tRef_last * E
            
            denom = 1.0 + rnloc * T
            denom_sq = denom * denom
            dR_dr = (1.0 - T * T) / denom_sq
            dR_dT = (1.0 - rnloc * rnloc) / denom_sq
            
            RnPlus_idz = (rnloc + T) / denom
            
            # dT/dp
            dT_detaH = dtRef_detaH * E[..., None]
            dT_dGamma = dtRef_dGamma * E[..., None]
            dE_dgamma = E * (-2.0 * dn_pm)
            dT_dGamma[..., idz + pm] += tRef_last * dE_dgamma
            
            # 组合
            dRn_detaH = dR_dT[..., None] * dT_detaH
            dRn_detaH[..., idz + pm] += dR_dr * dr_detaH_cur
            dRn_detaH[..., idz] += dR_dr * dr_detaH_near
            
            dRn_dGamma = dR_dT[..., None] * dT_dGamma
            dRn_dGamma[..., idz] += dR_dr * dr_dGamma_cur
            dRn_dGamma[..., idz + pm] += dR_dr * dr_dGamma_near
        
        if idz <= maxl:
            idx_save = idz - minl
            RnPlus[:, :, idx_save, :] = RnPlus_idz
            dRnPlus_detaH[:, :, idx_save, :, :] = dRn_detaH
            dRnPlus_dGamma[:, :, idx_save, :, :] = dRn_dGamma
        
        tRef_last = RnPlus_idz
        dtRef_detaH = dRn_detaH
        dtRef_dGamma = dRn_dGamma
    
    return (RnPlus, RnMins, 
            dRnPlus_detaH, dRnPlus_dGamma, 
            dRnMins_detaH, dRnMins_dGamma)

def propagators_with_deriv(recLayerGamma, recLayerGamma_J, depth, zRec, lRec):
    r"""
    计算传播系数 Wu, Wd 及其对模型参数的导数。

    参数:
        recLayerGamma    : 测点所在层的 Gamma, 形状 (nFreq, nOff, nLambda)
        recLayerGamma_J  : 该层 Gamma 对模型参数的导数, 形状 (nFreq, nOff, nLambda, nParam)
        depth            : 层界面, 形状 (nLayer,)
        zRec             : 测点高度
        lRec             : 测点层号

    返回:
        Wu, Wd           : 传播系数, 形状 (nFreq, nOff, nLambda)
        Wu_J, Wd_J       : 对模型参数的导数, 形状 (nFreq, nOff, nLambda, nParam)
    """
    nFreq, nOff, nLambda = recLayerGamma.shape
    nParam = recLayerGamma_J.shape[-1]
    dtype = recLayerGamma.dtype

    Wu = np.zeros_like(recLayerGamma)
    Wd = np.zeros_like(recLayerGamma)
    Wu_J = np.zeros((nFreq, nOff, nLambda, nParam), dtype=dtype)
    Wd_J = np.zeros((nFreq, nOff, nLambda, nParam), dtype=dtype)

    nLayer = depth.shape[0]

    # 下行波 Wd = exp(-Gamma * dMins)
    if lRec != 0:
        dMins = zRec - depth[lRec]
        Wd = np.exp(-recLayerGamma * dMins)
        # dWd/dp = (-dMins * Wd) * dGamma/dp
        # 广播: Wd[...,None] * Gamma_J  => (f,o,k,1) * (f,o,k,p) = (f,o,k,p)
        Wd_J = -dMins * Wd[..., np.newaxis] * recLayerGamma_J

    # 上行波 Wu = exp(-Gamma * dPlus)
    if lRec != nLayer - 1:
        dPlus = depth[lRec + 1] - zRec
        Wu = np.exp(-recLayerGamma * dPlus)
        Wu_J = -dPlus * Wu[..., np.newaxis] * recLayerGamma_J

    return Wu, Wd, Wu_J, Wd_J

def fields(depth, Rp, Rm, Gam, lrec, lsrc, zsrc, ab, TM):
    r"""计算测点所在层的 Pu+, Pu-, Pd+, Pd-.

    若TM为True,  TM模式场, 则输入是Rp,    Rm,    Gam,
    若TM为False, TE模式场, 则输入是Rp_Bar,Rm_Bar,Gam_Bar

    .. math::
        :label: fields

        equations. 81/82    : TM模式,源层系数, P^{u\pm}_s, P^{d\pm}_s;
        equations. 95/96    : TM模式,源层的上方层系数, P^{u\pm}_{s-1}, P^{u\pm}_n;
        equations. 103/104  : TM模式,源层的下方系数, P^{d\pm}_{s+1}, P^{d\pm}_n;
        equations. A-8/A-9  : TE模式,源层的系数, \bar{P}^{u\pm}_s, \bar{P}^{d\pm}_s;
        equations. A-24/A-25: TE模式,源层的上方层系数, \bar{P}^{u\pm}_{s-1}, \bar{P}^{u\pm}_n;
        equations. A-32/A-33: TE模式,源层的下方层系数 \bar{P}^{d\pm}_{s+1}, \bar{P}^{d\pm}_n;

        \tilde{g}^{tm}_{hh}, ab=[11,21,12,22]             =>pm =-1
        \tilde{g}^{tm}_{hz}, ab=[13,23,     14,24,15,25,] =>pm = 1
        \tilde{g}^{tm}_{zh}, ab=[31,32]                   =>pm =-1       
        \tilde{g}^{tm}_{zz}, ab=[33,    34,35]            =>pm = 1

        \tilde{g}^{te}_{hh}, ab=[14,24,15,25]             =>pm =-1
        \tilde{g}^{te}_{zz}, ab=[11,21,12,22,  16,26]     =>pm = 1
    """
    nFreq, nOff, nLayer, nLambda = Gam.shape
    #从公式中推断要用+还是-, 确定\pm的取值
    pmTM_isPlus = [13, 23, 14, 24, 15, 25, 33, 34, 35]
    pmTM_isMins = [11, 21, 12, 22, 31, 32]
    pmTE_isMins = [14, 24, 15, 25]
    pmTE_isPlus = [11, 21, 12, 22, 16, 26]
    maxl = max([lrec, lsrc]) # Rp,Rm 的维度是 maxl-minl+1
    minl = min([lrec, lsrc]) # Rp,Rm 的起始层
    nlsr = abs(lsrc-lrec)+1  # 源-接收区间层数

    RpSrc  = Rp[:,:, lsrc-minl, :]      #源层的Rp参数
    RmSrc  = Rm[:,:, lsrc-minl, :]      #源层的Rm参数
    GamSrc = Gam[:,:, lsrc, :]     #源层的Gamma参数
    Ms     = np.ones_like(GamSrc)       #似乎只是一个系数和源层相关的系数, 若源在最上层或者最下层,eq.83,Ms=1？
    srcAtLastLayer  = lsrc == nLayer-1  #源是否在最底层
    srcAtFirstLayer = lsrc == 0         #源是否在最顶层

    #计算dPlus,dMins, ds
    # dPlus是源到其所在层下界面距离，dMins是源到其所在层上界面距离，ds是源层厚度，
    # depth[0]被填充了-infinity,所以不需要,总是可以计算出其到上界面的距离(可能是infty,)
    # 【修订D-补】dPlus/ds 初始化为 0 (对齐 C++ 版): 单层全空间时 lsrc==0 同时
    # 满足 srcAtFirstLayer 与 srcAtLastLayer, eq.81.simple 分支会引用 dPlus;
    # 此时无界面 RpSrc=RmSrc=0, Pu/Pd 结果不受初值影响.
    dPlus = 0.0
    ds = 0.0
    if not srcAtLastLayer:#源不在最底层,可以计算dPlus, ds
        dPlus = depth[lsrc+1]-zsrc
        ds = depth[lsrc+1]-depth[lsrc]
        Ms = 1-RmSrc*RpSrc*np.exp(-2*GamSrc*ds)
    # 【修订E】lsrc==0 时 depth[0]==-inf, 直接计算 dMins=+inf;
    # dMins 只在 lsrc>=1 的分支被实际使用, 此处对顶层源赋 0 防御 (对齐 C++ 版).
    dMins = 0.0 if srcAtFirstLayer else zsrc-depth[lsrc]
    #计算Pu,Pd
    if TM: #TM mode 的公式, Pu,Pd
        pm = 1 if ab in pmTM_isPlus else -1
    else:
        # pm = 1 if ab in pmTE_isPlus else -1
        pm = 1 if ab not in pmTM_isPlus else -1 #empymod用的这个, 和我的效果似乎是一样的,但是fields算出来不一样
        
    #eq.A8/A9, A10, A24/A25, A32/A33        
    if lrec == lsrc: #源层是测点所在层, eq.81/82, 同时有上行波Pu, 和下行波Pd
        if srcAtFirstLayer: #在最顶层
            Pu   = RpSrc*np.exp(-GamSrc*dPlus)#eq.81.simple
            Pd   = np.zeros_like(GamSrc)
        elif srcAtLastLayer: #在最底层
            Pu   = np.zeros_like(GamSrc)
            Pd   = RmSrc*np.exp(-GamSrc*dMins)#eq.82.simple
        else: #在中间层
            Pu    = RpSrc/Ms*(np.exp(-GamSrc*dPlus)+ pm*RmSrc*np.exp(-GamSrc*(ds+dMins)) )#eq.81
            Pd    = RmSrc/Ms*(np.exp(-GamSrc*dMins)+ pm*RpSrc*np.exp(-GamSrc*(ds+dPlus)) )#eq.82
    elif lrec <lsrc: #测点在源层上方, eq.95/96, 只有上行波Pu, 没有下行波Pd
        # 先计算 Pu_{s-1} (up),eq.95
        p1 = pm*np.exp(-GamSrc*dMins)  # 源到其上界面
        Pum1 = np.zeros_like(p1)
        if srcAtLastLayer: #在最底层,eq95中不会出现来自源下层的波, Ms->1, pRoundTrip->0
            Pum1 = (1 + RmSrc)*p1
        else:# 源不在最底层, eq95中会有来自源下层的波,从全反射系数来计算
            pRoundTrip = RpSrc*np.exp(-GamSrc * (ds+dPlus)) # ds+d+, 就是源发射到下界面然后反射到上界面
            pSrc = (1 + RmSrc)/Ms
            Pum1 = pSrc*(p1+ pRoundTrip)
        #还需要计算eq95分子中的源附近层,
        if lsrc-1>0: #对于测点位于源上方，源附近层是Pu_{s-1}
            RmNearSrc= Rm[:,:, lsrc-minl-1, :]
            GamNearSrc= Gam[:,:, lsrc-1, :]
            dNearSrc = depth[lsrc]-depth[lsrc-1]
            PNearSrc = 1+RmNearSrc*np.exp(-2*GamNearSrc*dNearSrc)
            Pum1 /= PNearSrc
        #然后计算 Pu_{n},eq.96
        for idm in range(lrec, lsrc-2+1):
            #计算分子
            RmLastLayer = Rm[:,:, idm-minl+1, :]
            GamLastLayer = Gam[:,:, idm+1, :]
            dLastLayer = depth[idm+2]-depth[idm+1]
            PLastLayer = (1+RmLastLayer)*np.exp(-GamLastLayer*dLastLayer)
            #计算分母
            if idm!=0:#第一层的厚度为infty需要单独考虑
                RmThisLayer = Rm[:,:, idm-minl, :]
                GamThisLayer = Gam[:,:, idm, :]
                dThisLayer = depth[idm+1]-depth[idm]
                PThisLayer = 1+RmThisLayer*np.exp(-2*GamThisLayer*dThisLayer)
            else:
                PThisLayer = np.ones_like(Rm[:,:,0,:])
            Pum1 *= PLastLayer/PThisLayer
        Pu = Pum1
        Pd = np.zeros_like(Pu)
    else: #测点在源层下方, eq.103/104, 只有下行波Pd, 没有上行波Pu
        # 先计算 Pd_{s+1} (down),eq.103
        #注意pm乘在p2上了
        p1 = np.exp(-GamSrc*dPlus)    #源到其下界面
        Pdp1 = np.zeros_like(p1)
        if srcAtFirstLayer: #在最顶层,eq103中不会出现来自源上层的波: Ms->1, pRoundTrip->0
            Pdp1 = (1 + RpSrc)*p1
        else:#源不在最顶层,  ds不再是infty, eq103中会有来自源上层反射的波, Ms也不趋于1.
            # 【修订A】环行波指数应为 ds+dMins (源->上界面->反射回下界面),
            # 旧版曾误为 ds+dPlus; 经与 empymod.kernel.fields 核对确认
            pRoundTrip = RmSrc*np.exp(-GamSrc * (ds+dMins)) # ds+d-, 就是源发射到上界面然后反射到下界面
            pSrc = (1 + RpSrc)/Ms
            Pdp1 = pSrc*(p1+ pm*pRoundTrip)
        #还需要计算eq103分子中的源层附近层，
        if lsrc+1 <nLayer-1:#对于测点在源下方，需要计算源下方一层的系数 PNearSrc对应Pd_{s+1}
            RpNearSrc= Rp[:,:, lsrc-minl+1, :]
            GamNearSrc= Gam[:,:, lsrc+1, :]
            dNearSrc = depth[lsrc+2]-depth[lsrc+1]
            PNearSrc = 1+RpNearSrc*np.exp(-2*GamNearSrc*dNearSrc)
            Pdp1 /= PNearSrc
        #然后计算 Pd_{n},eq.104
        for idm in range(lsrc+2, lrec+1): # 若两层直接 相邻,不会进入这个循环
            #上一层的项目(分子项目)
            RpLastLayer= Rp[:,:, idm-minl-1, :]
            dLastLayer = depth[idm]-depth[idm-1]
            GamLastLayer= Gam[:,:, idm-1, :]
            PLastLayer = (1+RpLastLayer)*np.exp(-GamLastLayer*dLastLayer)
            #本层的项目(分母项目,需要注意本层可能为最底层)
            if idm<nLayer-1:
                GamCurLayer= Gam[:,:, idm, :]
                RpCurLayer = Rp[:,:, idm-minl, :]
                dCurLayer = depth[idm+1]-depth[idm]
                PCurLayer = 1+RpCurLayer*np.exp(-2*GamCurLayer*dCurLayer)
            else:
                PCurLayer = np.ones_like(Rp[:,:,0,:])
            Pdp1 *= PLastLayer/PCurLayer
        Pd = Pdp1
        Pu = np.zeros_like(Pd)
    return Pu, Pd

def fields_with_deriv(depth, Rp, Rm, Gam, lrec, lsrc, zsrc, ab, TM):
    r"""
    计算 Pu, Pd 及其对 Rp, Rm, Gam 的偏导数。
    
    返回:
        Pu, Pd: 上行/下行波振幅, 形状 (nFreq, nOff, nLambda)
        dPu_dRp, dPd_dRp: 对 Rp 的导数, 形状 (nFreq, nOff, nSave, nLambda)
        dPu_dRm, dPd_dRm: 对 Rm 的导数, 形状 (nFreq, nOff, nSave, nLambda)
        dPu_dGam, dPd_dGam: 对 Gam 的导数, 形状 (nFreq, nOff, nLayer, nLambda)
    """
    nFreq, nOff, nLayer, nLambda = Gam.shape
    pmTM_isPlus = [13, 23, 14, 24, 15, 25, 33, 34, 35]
    maxl = max(lrec, lsrc)
    minl = min(lrec, lsrc)
    nSave = maxl - minl + 1
    
    # 预分配导数数组
    dtype = Gam.dtype
    dPu_dRp = np.zeros((nFreq, nOff, nSave, nLambda), dtype=dtype)
    dPu_dRm = np.zeros_like(dPu_dRp)
    dPu_dGam = np.zeros((nFreq, nOff, nLayer, nLambda), dtype=dtype)
    dPd_dRp = np.zeros_like(dPu_dRp)
    dPd_dRm = np.zeros_like(dPu_dRp)
    dPd_dGam = np.zeros_like(dPu_dGam)
    
    # 公共索引
    sSrc = lsrc - minl          # 源层在 Rp/Rm 保存数组中的索引
    
    RpSrc = Rp[:, :, sSrc, :]
    RmSrc = Rm[:, :, sSrc, :]
    GamSrc = Gam[:, :, lsrc, :]
    
    srcAtLast = (lsrc == nLayer - 1)
    srcAtFirst = (lsrc == 0)
    
    pm = 1 if (TM and ab in pmTM_isPlus) or (not TM and ab not in pmTM_isPlus) else -1
    
    # 辅助：指数项及其对 Gam 的导数因子
    def exp_and_deriv(gamma, dist):
        val = np.exp(-gamma * dist)
        dval = -dist * val        # d(exp(-g*d))/dg = -d * exp(-g*d)
        return val, dval
    
    # ============================================================
    # 分支 1: 同层 (lrec == lsrc)
    # ============================================================
    if lrec == lsrc:
        if srcAtFirst and srcAtLast:
            # 【修订D-补】单层全空间: lsrc==0 同时是首层与末层, 无界面 =>
            # Pu=Pd=0, 所有导数保持预分配的零 (直达场在 getGreenCore 中处理)
            Pu = np.zeros_like(GamSrc)
            Pd = np.zeros_like(GamSrc)
        elif srcAtFirst:
            # Pu = RpSrc * exp(-GamSrc*dPlus), Pd = 0
            dPlus = depth[lsrc + 1] - zsrc
            E, dE = exp_and_deriv(GamSrc, dPlus)
            Pu = RpSrc * E
            Pd = np.zeros_like(Pu)
            
            dPu_dRp[:, :, sSrc, :] = E
            dPu_dGam[:, :, lsrc, :] = RpSrc * dE
            
        elif srcAtLast:
            # Pd = RmSrc * exp(-GamSrc*dMins), Pu = 0
            dMins = zsrc - depth[lsrc]
            E, dE = exp_and_deriv(GamSrc, dMins)
            Pd = RmSrc * E
            Pu = np.zeros_like(Pd)
            
            dPd_dRm[:, :, sSrc, :] = E
            dPd_dGam[:, :, lsrc, :] = RmSrc * dE
            
        else:
            # 中间层，公式最复杂
            dPlus = depth[lsrc + 1] - zsrc
            dMins = zsrc - depth[lsrc]
            ds = depth[lsrc + 1] - depth[lsrc]
            
            A, dA = exp_and_deriv(GamSrc, dPlus)          # exp(-g*dPlus)
            B, dB = exp_and_deriv(GamSrc, ds + dMins)      # exp(-g*(ds+dMins))
            C, dC = exp_and_deriv(GamSrc, dMins)           # exp(-g*dMins)
            D, dD = exp_and_deriv(GamSrc, ds + dPlus)      # exp(-g*(ds+dPlus))
            E2, dE2 = exp_and_deriv(GamSrc, 2 * ds)        # exp(-2*g*ds)
            
            Ms = 1.0 - RmSrc * RpSrc * E2
            
            # Pu = RpSrc/Ms * (A + pm*RmSrc*B)
            numer_u = A + pm * RmSrc * B
            Pu = RpSrc * numer_u / Ms
            
            # Pd = RmSrc/Ms * (C + pm*RpSrc*D)
            numer_d = C + pm * RpSrc * D
            Pd = RmSrc * numer_d / Ms
            
            # --- dPu/dRpSrc ---
            # dPu/dRp = numer_u/Ms + RpSrc*numer_u*(RmSrc*E2)/Ms^2
            #         = numer_u/Ms^2 * (Ms + RpSrc*RmSrc*E2)
            #         = numer_u/Ms^2  (因为 Ms + RpSrc*RmSrc*E2 = 1)
            dPu_dRp[:, :, sSrc, :] = numer_u / (Ms * Ms)
            
            # --- dPu/dRmSrc ---
            dnumer_u_dRm = pm * B
            dMs_dRm = -RpSrc * E2
            dPu_dRm[:, :, sSrc, :] = (RpSrc * (dnumer_u_dRm * Ms - numer_u * dMs_dRm) 
                                      / (Ms * Ms))
            
            # --- dPu/dGamSrc ---
            dnumer_u_dGam = dA + pm * RmSrc * dB
            dMs_dGam = -RmSrc * RpSrc * dE2
            dPu_dGam[:, :, lsrc, :] = (RpSrc * (dnumer_u_dGam * Ms - numer_u * dMs_dGam) 
                                       / (Ms * Ms))
            
            # --- dPd/dRmSrc ---
            # 对称地，dPd/dRm = numer_d/Ms^2
            dPd_dRm[:, :, sSrc, :] = numer_d / (Ms * Ms)
            
            # --- dPd/dRpSrc ---
            dnumer_d_dRp = pm * D
            dMs_dRp = -RmSrc * E2
            dPd_dRp[:, :, sSrc, :] = (RmSrc * (dnumer_d_dRp * Ms - numer_d * dMs_dRp) 
                                      / (Ms * Ms))
            
            # --- dPd/dGamSrc ---
            dnumer_d_dGam = dC + pm * RpSrc * dD
            dPd_dGam[:, :, lsrc, :] = (RmSrc * (dnumer_d_dGam * Ms - numer_d * dMs_dGam) 
                                       / (Ms * Ms))
    
    # ============================================================
    # 分支 2: 接收点在源层上方 (lrec < lsrc)
    # ============================================================
    elif lrec < lsrc:
        dMins = zsrc - depth[lsrc]
        A, dA = exp_and_deriv(GamSrc, dMins)   # p1 = pm*A
        
        # 初始 Pum1
        if srcAtLast:
            Pum1 = (1.0 + RmSrc) * pm * A
            # 导数初始化
            dP_dRm = np.zeros_like(dPu_dRm); dP_dRm[:, :, sSrc, :] = pm * A
            dP_dGam = np.zeros_like(dPu_dGam); dP_dGam[:, :, lsrc, :] = (1.0 + RmSrc) * pm * dA
            dP_dRp = np.zeros_like(dPu_dRp)
        else:
            dPlus = depth[lsrc + 1] - zsrc
            ds = depth[lsrc + 1] - depth[lsrc]
            B, dB = exp_and_deriv(GamSrc, ds + dPlus)   # pRoundTrip = RpSrc*B
            E2, dE2 = exp_and_deriv(GamSrc, 2 * ds)
            Ms = 1.0 - RmSrc * RpSrc * E2
            
            pSrc = (1.0 + RmSrc) / Ms
            Q = pm * A + RpSrc * B
            Pum1 = pSrc * Q
            
            # 初始化导数（对 RmSrc, RpSrc, GamSrc）
            dP_dRm = np.zeros_like(dPu_dRp)
            dP_dRp = np.zeros_like(dPu_dRp)
            dP_dGam = np.zeros_like(dPu_dGam)
            
            # dPum1/dRmSrc
            dpSrc_dRm = (Ms + (1.0 + RmSrc) * RpSrc * E2) / (Ms * Ms)  # = (1+RpSrc*E2)/Ms^2
            dP_dRm[:, :, sSrc, :] = dpSrc_dRm * Q
            
            # dPum1/dRpSrc
            dpSrc_dRp = (1.0 + RmSrc) * RmSrc * E2 / (Ms * Ms)
            dQ_dRp = B
            dP_dRp[:, :, sSrc, :] = dpSrc_dRp * Q + pSrc * dQ_dRp
            
            # dPum1/dGamSrc
            dpSrc_dGam = -(1.0 + RmSrc) * (-RmSrc * RpSrc * dE2) / (Ms * Ms)
            dQ_dGam = pm * dA + RpSrc * dB
            dP_dGam[:, :, lsrc, :] = dpSrc_dGam * Q + pSrc * dQ_dGam
        
        # 修正：除以 PNearSrc (源上层)
        if lsrc - 1 > 0:
            sNear = lsrc - minl - 1      # = lsrc - lrec - 1
            lNear = lsrc - 1
            dNear = depth[lsrc] - depth[lsrc - 1]
            RmNear = Rm[:, :, sNear, :]
            GamNear = Gam[:, :, lNear, :]
            E2n, dE2n = exp_and_deriv(GamNear, 2 * dNear)
            PNear = 1.0 + RmNear * E2n
            
            # 更新已有导数（除以 PNear）
            dP_dRm /= PNear[:, :, None, :]
            dP_dRp /= PNear[:, :, None, :]
            dP_dGam /= PNear[:, :, None, :]
            
            # 新增对 RmNear 和 GamNear 的导数
            dPNear_dRm = E2n
            dPNear_dGam = RmNear * dE2n
            dP_dRm[:, :, sNear, :] += -Pum1 * dPNear_dRm / PNear
            dP_dGam[:, :, lNear, :] += -Pum1 * dPNear_dGam / PNear
            
            Pum1 /= PNear
        
        # 循环向上传播到接收层
        for idm in range(lrec, lsrc - 1):   # idm = lrec, ..., lsrc-2
            sLast = idm - minl + 1          # RmLastLayer 在保存数组中的索引
            sThis = idm - minl
            lLast = idm + 1
            lThis = idm
            
            dLast = depth[idm + 2] - depth[idm + 1]
            dThis = depth[idm + 1] - depth[idm]
            
            RmLast = Rm[:, :, sLast, :]
            GamLast = Gam[:, :, lLast, :]
            E_last, dE_last = exp_and_deriv(GamLast, dLast)
            PLast = (1.0 + RmLast) * E_last
            
            if idm != 0:
                RmThis = Rm[:, :, sThis, :]
                GamThis = Gam[:, :, lThis, :]
                E_this, dE_this = exp_and_deriv(GamThis, 2 * dThis)
                PThis = 1.0 + RmThis * E_this
            else:
                # 第一层上方无界，PThis = 1，导数为 0
                PThis = np.ones_like(Pum1)
                E_this = np.zeros_like(Pum1)
                dE_this = np.zeros_like(Pum1)
                # RmThis, GamThis 不实际存在，设为 dummy
                RmThis = np.zeros_like(Pum1)
                GamThis = np.zeros_like(Pum1)
            
            ratio = PLast / PThis
            Pum1_old = Pum1.copy()
            
            # 更新已有导数（乘以 ratio）
            dP_dRm *= ratio[:, :, None, :]
            dP_dRp *= ratio[:, :, None, :]
            dP_dGam *= ratio[:, :, None, :]
            
            # 新增对 RmLast 和 GamLast 的导数（来自 PLast）
            dPLast_dRm = E_last
            dPLast_dGam = (1.0 + RmLast) * dE_last
            dP_dRm[:, :, sLast, :] += Pum1_old * dPLast_dRm / PThis
            dP_dGam[:, :, lLast, :] += Pum1_old * dPLast_dGam / PThis
            
            # 新增对 RmThis 和 GamThis 的导数（来自 1/PThis）
            if idm != 0:
                dPThis_dRm = E_this
                dPThis_dGam = RmThis * dE_this
                dP_dRm[:, :, sThis, :] += -Pum1_old * PLast * dPThis_dRm / (PThis * PThis)
                dP_dGam[:, :, lThis, :] += -Pum1_old * PLast * dPThis_dGam / (PThis * PThis)
            
            Pum1 = Pum1 * ratio
        
        Pu = Pum1
        Pd = np.zeros_like(Pu)
        
        # 将累积导数映射到输出
        dPu_dRm = dP_dRm
        dPu_dRp = dP_dRp
        dPu_dGam = dP_dGam
    
    # ============================================================
    # 分支 3: 接收点在源层下方 (lrec > lsrc)
    # ============================================================
    else:
        dPlus = depth[lsrc + 1] - zsrc
        A, dA = exp_and_deriv(GamSrc, dPlus)   # p1 = A
        
        # 初始 Pdp1
        if srcAtFirst:
            Pdp1 = (1.0 + RpSrc) * A
            dP_dRp = np.zeros_like(dPd_dRp); dP_dRp[:, :, sSrc, :] = A
            dP_dGam = np.zeros_like(dPd_dGam); dP_dGam[:, :, lsrc, :] = (1.0 + RpSrc) * dA
            dP_dRm = np.zeros_like(dPd_dRm)
        else:
            dMins = zsrc - depth[lsrc]
            ds = depth[lsrc + 1] - depth[lsrc]
            # 【修订A】环行波指数为 ds+dMins (旧版曾误为 ds+dPlus), 导数 dB 同步
            B, dB = exp_and_deriv(GamSrc, ds + dMins)   # pRoundTrip = RmSrc*B
            E2, dE2 = exp_and_deriv(GamSrc, 2 * ds)
            Ms = 1.0 - RmSrc * RpSrc * E2
            
            pSrc = (1.0 + RpSrc) / Ms
            Q = A + pm * RmSrc * B
            Pdp1 = pSrc * Q
            
            # 初始化导数
            dP_dRp = np.zeros_like(dPd_dRp)
            dP_dRm = np.zeros_like(dPd_dRm)
            dP_dGam = np.zeros_like(dPd_dGam)
            
            # dPdp1/dRpSrc
            dpSrc_dRp = (Ms + (1.0 + RpSrc) * RmSrc * E2) / (Ms * Ms)
            dP_dRp[:, :, sSrc, :] = dpSrc_dRp * Q
            
            # dPdp1/dRmSrc
            dpSrc_dRm = (1.0 + RpSrc) * RpSrc * E2 / (Ms * Ms)
            dQ_dRm = pm * B
            dP_dRm[:, :, sSrc, :] = dpSrc_dRm * Q + pSrc * dQ_dRm
            
            # dPdp1/dGamSrc
            dpSrc_dGam = -(1.0 + RpSrc) * (-RmSrc * RpSrc * dE2) / (Ms * Ms)
            dQ_dGam = dA + pm * RmSrc * dB
            dP_dGam[:, :, lsrc, :] = dpSrc_dGam * Q + pSrc * dQ_dGam
        
        # 修正：除以 PNearSrc (源下层)
        if lsrc + 1 < nLayer - 1:
            sNear = lsrc - minl + 1      # = 1
            lNear = lsrc + 1
            dNear = depth[lsrc + 2] - depth[lsrc + 1]
            RpNear = Rp[:, :, sNear, :]
            GamNear = Gam[:, :, lNear, :]
            E2n, dE2n = exp_and_deriv(GamNear, 2 * dNear)
            PNear = 1.0 + RpNear * E2n
            
            dP_dRm /= PNear[:, :, None, :]
            dP_dRp /= PNear[:, :, None, :]
            dP_dGam /= PNear[:, :, None, :]
            
            dPNear_dRp = E2n
            dPNear_dGam = RpNear * dE2n
            dP_dRp[:, :, sNear, :] += -Pdp1 * dPNear_dRp / PNear
            dP_dGam[:, :, lNear, :] += -Pdp1 * dPNear_dGam / PNear
            
            Pdp1 /= PNear
        
        # 循环向下传播到接收层
        for idm in range(lsrc + 2, lrec + 1):
            sLast = idm - minl - 1
            sThis = idm - minl
            lLast = idm - 1
            lThis = idm
            
            dLast = depth[idm] - depth[idm - 1]
            dThis = depth[idm + 1] - depth[idm] if idm < nLayer - 1 else 0.0
            
            RpLast = Rp[:, :, sLast, :]
            GamLast = Gam[:, :, lLast, :]
            E_last, dE_last = exp_and_deriv(GamLast, dLast)
            PLast = (1.0 + RpLast) * E_last
            
            if idm < nLayer - 1:
                RpThis = Rp[:, :, sThis, :]
                GamThis = Gam[:, :, lThis, :]
                E_this, dE_this = exp_and_deriv(GamThis, 2 * dThis)
                PThis = 1.0 + RpThis * E_this
            else:
                PThis = np.ones_like(Pdp1)
                E_this = np.zeros_like(Pdp1)
                dE_this = np.zeros_like(Pdp1)
                RpThis = np.zeros_like(Pdp1)
                GamThis = np.zeros_like(Pdp1)
            
            ratio = PLast / PThis
            Pdp1_old = Pdp1.copy()
            
            # 更新已有导数
            dP_dRp *= ratio[:, :, None, :]
            dP_dRm *= ratio[:, :, None, :]
            dP_dGam *= ratio[:, :, None, :]
            
            # 新增对 RpLast 和 GamLast
            dPLast_dRp = E_last
            dPLast_dGam = (1.0 + RpLast) * dE_last
            dP_dRp[:, :, sLast, :] += Pdp1_old * dPLast_dRp / PThis
            dP_dGam[:, :, lLast, :] += Pdp1_old * dPLast_dGam / PThis
            
            # 新增对 RpThis 和 GamThis（来自 1/PThis）
            if idm < nLayer - 1:
                dPThis_dRp = E_this
                dPThis_dGam = RpThis * dE_this
                dP_dRp[:, :, sThis, :] += -Pdp1_old * PLast * dPThis_dRp / (PThis * PThis)
                dP_dGam[:, :, lThis, :] += -Pdp1_old * PLast * dPThis_dGam / (PThis * PThis)
            
            Pdp1 = Pdp1 * ratio
        
        Pd = Pdp1
        Pu = np.zeros_like(Pd)
        
        dPd_dRp = dP_dRp
        dPd_dRm = dP_dRm
        dPd_dGam = dP_dGam
    
    return Pu, Pd, dPu_dRp, dPu_dRm, dPu_dGam, dPd_dRp, dPd_dRm, dPd_dGam

def getGreenCore(depth, RPlus, RMins, Wu, Wd,Gamma, lrec, lsrc, zsrc, zrec, ab, isTMMode=True, xdirect=True):
    """
    利用Pu,Pd, Wu,Wd, Gamma计算Green函数.
    """
    g_tm_hh = [11,21,12,22]
    g_tm_hz = [13,23, 14,24,15,25]
    g_tm_zh = [31,32]
    g_tm_zz = [33, 34,35]
    g_te_hh = [14,24,15,25]
    g_te_zz = [11,21,12,22, 35,16,26]
    
    TM_mode_negative_sign = list(set([*g_tm_hz, *g_tm_zh]))
    TE_mode_negative_sign = list(set([*g_te_hh]))
    NEGATIVE_SIGN_AB = list(set([*TM_mode_negative_sign, *TE_mode_negative_sign]))

    nLayer = depth.shape[0]
    Pu, Pd = fields(depth, RPlus, RMins,Gamma,lrec, lsrc, zsrc, ab, TM=isTMMode)
    
    """调试代码
    if PRINT_TEST_INFO:
        PuEmpymod, PdEmpymod = empymod.kernel.fields(depth, RPlus, RMins, Gamma, lrec, lsrc, zsrc, ab, TM=isTMMode)
        boolA,boolB = np.allclose(Pu, PuEmpymod), np.allclose(Pd, PdEmpymod)
        if not boolA or not boolB:
            print(f"TM?:{isTMMode},上下行波Pu,Pd正确性:{np.allclose(Pu, PuEmpymod)}, {np.allclose(Pd, PdEmpymod)}")
            print(f"Pu:{Pu[0,0,0]},{PuEmpymod[0,0,0]}")
            print(f"Pd:{Pd[0,0,0]},{PdEmpymod[0,0,0]}")   
    """

    # 计算测点所在层的场
    # 若测点和源在同层，则最终响应如公式描述 Eqs 108, 109, 110, 117, 118, 122
    green = np.zeros_like(Pu)
    if lsrc == lrec:
        # G(s,s) = Wu*Pup + Wd*Pdown + Gdirect, Gdirect 是直达场(这里用波数域计算，或者不在这里算，自己算也行)
        pmw = -1 if (nLayer > 1 and ab in NEGATIVE_SIGN_AB) else 1 # 判断线性组合符号
        #组合上行波和下行波
        green = Pu*Wu + pmw*Pd*Wd
        #计算直达场
        if xdirect is not None:
            if not xdirect: #Gdirect = exp(-Gamma*|zrec-zsrc|), 如果不在空间域直接算,就把波数域直达场加进去
                ddepth = abs(zsrc - zrec)
                dsign = np.sign(zrec - zsrc)
                lrecGam = Gamma[:,:,lrec,:]
                minus_ab = [11, 12, 13, 14, 15, 21, 22, 23, 24, 25]
                directf = np.exp(-lrecGam*ddepth)
                if isTMMode and ab in minus_ab: #切换符号
                    directf *= -1
                if ab in [13, 14, 15, 23, 24, 25, 31, 32]:
                    directf *= dsign
                green += directf
    else:#测点和源在不同层,那么该层公式为传入的波和传入的波的反射。
        #计算测点层的层厚,若为最底层，置为0
        ddepth = 0.0 if lrec==nLayer-1 else depth[lrec+1] - depth[lrec]
        # 指数传播因子
        lrecGam = Gamma[:,:,lrec,:]
        #传入波走过整个测点层的衰减因子,全衰减因子 totalDecay, 若测点层是最上层或最下层，置为,波会衰减至0.0,即 np.exp(-infty)
        totalDecay = np.exp(-lrecGam*ddepth) if (lrec != nLayer - 1 and lrec != 0) else np.zeros_like(lrecGam)
        pmw = -1 if (isTMMode and ab in [11, 12, 13, 21, 22, 23, 14, 24, 15, 25]) else 1 #切换符号
        minl = min([lrec, lsrc])
        if lrec<lsrc: #测点在源层之上，Eqs 89-94, A18-A23, B13-B15
            RMins_lrec = RMins[:,:,lrec-minl]    #测点层的向下全反射系数(在上界面)
            green = Pu*(Wu + pmw*totalDecay*RMins_lrec*Wd) # 场强*(上行直达衰减 + 反射符号变化*上行波至上界面*反射变为下行波*下行衰减)
        else: #测点在源层之下，Eqs 97-102 A26-A30, B16-B18
            RPlus_lrec = RPlus[:,:,lrec-minl]     #测点层的向上全反射系数(在下界面)
            green = Pd*(pmw*Wd + totalDecay*RPlus_lrec*Wu) # 场强*(下行直达衰减 + 反射符号变化*下行波至上界面*反射变为上行波*上行衰减)    
    return green

def getGreenCore_with_deriv(depth, RPlus, RMins, Wu, Wd, Gamma,
                            RPlus_J, RMins_J, Wu_J, Wd_J, Gamma_J,
                            lrec, lsrc, zsrc, zrec, ab, isTMMode=True, xdirect=True):
    """
    计算 green 及其对模型参数的导数 green_J。

    参数:
        ..._J 变量: 对拼接参数 sigma 的导数，最后一维为 nParam=2*nLayer
        Gamma_J 形状: (nFreq, nOff, nLayer, nLambda, nParam)
        RPlus_J, RMins_J 形状: (nFreq, nOff, nSave, nLambda, nParam)
        Wu_J, Wd_J 形状: (nFreq, nOff, nLambda, nParam)

    返回:
        green:     (nFreq, nOff, nLambda)
        green_J:   (nFreq, nOff, nLambda, nParam)
    """
    nLayer = depth.shape[0]
    nFreq, nOff, nLambda = Wu.shape
    nParam = Wu_J.shape[-1]

    # 1. 计算 Pu, Pd 及其对中间变量的导数
    Pu, Pd, dPu_dRp, dPu_dRm, dPu_dGam, dPd_dRp, dPd_dRm, dPd_dGam = \
        fields_with_deriv(depth, RPlus, RMins, Gamma, lrec, lsrc, zsrc, ab, TM=isTMMode)

    # 2. 组合 Pu/Pd 对 sigma 的导数（链式法则）
    # einsum 约定: f=freq, o=off, s=save, l=layer, k=lambda, p=param1
    dPu_J = (np.einsum('fosk,foskp->fokp', dPu_dRp, RPlus_J) +
             np.einsum('fosk,foskp->fokp', dPu_dRm, RMins_J) +
             np.einsum('folk,folkp->fokp', dPu_dGam, Gamma_J))

    dPd_J = (np.einsum('fosk,foskp->fokp', dPd_dRp, RPlus_J) +
             np.einsum('fosk,foskp->fokp', dPd_dRm, RMins_J) +
             np.einsum('folk,folkp->fokp', dPd_dGam, Gamma_J))

    # 3. 判断符号
    NEGATIVE_SIGN_AB = {13, 23, 31, 32, 14, 24, 15, 25}
    pmw = -1 if (nLayer > 1 and ab in NEGATIVE_SIGN_AB) else 1

    # 4. 分三种情况计算 green 和 green_J
    if lsrc == lrec:
        # ========== 同层 ==========
        green = Pu * Wu + pmw * Pd * Wd

        # 乘积法则: d(Pu*Wu) = dPu*Wu + Pu*dWu
        green_J = (dPu_J * Wu[..., None] + Pu[..., None] * Wu_J +
                   pmw * (dPd_J * Wd[..., None] + Pd[..., None] * Wd_J))

        # 直达场（只依赖 Gamma_lrec）
        if xdirect is not None and not xdirect:
            ddepth = abs(zsrc - zrec)
            dsign = np.sign(zrec - zsrc)
            lrecGam = Gamma[:, :, lrec, :]
            directf = np.exp(-lrecGam * ddepth)
            ddirectf_dGam = -ddepth * directf  # (f,o,k)

            if isTMMode and ab in [11, 12, 13, 14, 15, 21, 22, 23, 24, 25]:
                directf *= -1
                ddirectf_dGam *= -1
            if ab in [13, 14, 15, 23, 24, 25, 31, 32]:
                directf *= dsign
                ddirectf_dGam *= dsign

            green += directf
            # directf 只通过 Gamma_lrec 依赖 sigma
            green_J += ddirectf_dGam[..., None] * Gamma_J[:, :, lrec, :, :]

    else:
        # ========== 跨层 ==========
        ddepth = 0.0 if lrec == nLayer - 1 else depth[lrec + 1] - depth[lrec]
        lrecGam = Gamma[:, :, lrec, :]

        if lrec != nLayer - 1 and lrec != 0:
            totalDecay = np.exp(-lrecGam * ddepth)
            dTotalDecay_dGam = -ddepth * totalDecay  # (f,o,k)
        else:
            totalDecay = np.zeros_like(lrecGam)
            dTotalDecay_dGam = np.zeros_like(lrecGam)

        pmw = -1 if (isTMMode and ab in [11, 12, 13, 21, 22, 23, 14, 24, 15, 25]) else 1
        minl = min(lrec, lsrc)

        if lrec < lsrc:
            # ========== 测点在源上方 ==========
            # green = Pu * (Wu + pmw * totalDecay * RMins_lrec * Wd)
            RMins_lrec = RMins[:, :, lrec - minl, :]      # (f,o,k)
            T = totalDecay * RMins_lrec                    # (f,o,k)
            green = Pu * (Wu + pmw * T * Wd)

            # dT/dsigma = d(totalDecay)/dG * dG/ds * RMins + totalDecay * dRMins/ds
            dT_J = (dTotalDecay_dGam[..., None] * Gamma_J[:, :, lrec, :, :] * RMins_lrec[..., None] +
                    totalDecay[..., None] * RMins_J[:, :, lrec - minl, :, :])

            # 乘积法则展开
            green_J = (dPu_J * Wu[..., None] + Pu[..., None] * Wu_J +
                       pmw * (dPu_J * T[..., None] * Wd[..., None] +
                              Pu[..., None] * dT_J * Wd[..., None] +
                              Pu[..., None] * T[..., None] * Wd_J))

        else:
            # ========== 测点在源下方 ==========
            # green = Pd * (pmw * Wd + totalDecay * RPlus_lrec * Wu)
            RPlus_lrec = RPlus[:, :, lrec - minl, :]      # (f,o,k)
            T = totalDecay * RPlus_lrec                    # (f,o,k)
            green = Pd * (pmw * Wd + T * Wu)

            # dT/dsigma
            dT_J = (dTotalDecay_dGam[..., None] * Gamma_J[:, :, lrec, :, :] * RPlus_lrec[..., None] +
                    totalDecay[..., None] * RPlus_J[:, :, lrec - minl, :, :])

            # 乘积法则展开
            green_J = (pmw * (dPd_J * Wd[..., None] + Pd[..., None] * Wd_J) +
                       dPd_J * T[..., None] * Wu[..., None] +
                       Pd[..., None] * dT_J * Wu[..., None] +
                       Pd[..., None] * T[..., None] * Wu_J)

    return green, green_J

def GammaEval(lambd, etaH,etaV, zetaH):
    """
    计算 Gamma 及其对 etaH, etaV, zetaH 的偏导数。
    输入：
        lambd: (nOff, nLambda) 实数或复数
        etaH, etaV, zetaH: (nFreq, nLayer) 复数
    输出：
        Gamma: (nFreq, nOff, nLayer, nLambda) 复数
        dGamma_detaH: (nFreq, nOff, nLayer, nLambda) 复数
        dGamma_detaV: (nFreq, nOff, nLayer, nLambda) 复数
        dGamma_dzetaH: (nFreq, nOff, nLayer, nLambda) 复数
    """
    lamb2 = lambd[None, :, None, :] ** 2          # (1, nOff, 1, nLambda)
    etaH_exp = etaH[:, None, :, None]             # (nFreq, 1, nLayer, 1)
    etaV_exp = etaV[:, None, :, None]             # (nFreq, 1, nLayer, 1)
    zetaH_exp = zetaH[:, None, :, None]           # (nFreq, 1, nLayer, 1)

    S = lamb2 * etaH_exp / etaV_exp + zetaH_exp * etaH_exp   # 内积
    Gamma = np.sqrt(S)
    inv_2G = 0.5 / (Gamma + 1e-30)                # 避免除零

    dGamma_detaH = inv_2G * (lamb2 / etaV_exp + zetaH_exp)
    dGamma_detaV = inv_2G * (- lamb2 * etaH_exp / (etaV_exp**2))
    dGamma_dzetaH = inv_2G * etaH_exp

    return Gamma, dGamma_detaH, dGamma_detaV, dGamma_dzetaH

def greenFct(zsrc, zrec, lsrc, lrec, depth, etaH, etaV, zetaH, zetaV, kappa, ab, xdirect, msrc, mrec, etaV_J, etaH_J, zetaV_J, zetaH_J):
    r"""
    计算格林函数：
    .. math::    
        :label: greenfct
        \tilde{g}^{tm}_{hh}, abTM in [11,21,12,22, ], PuPd连接符号：+
        \tilde{g}^{tm}_{hz}, abTM in [13,23, 14,24,15,25],PuPd连接符号：-
        \tilde{g}^{tm}_{zh}, abTM in [31,32],PuPd连接符号：-
        \tilde{g}^{tm}_{zz}, abTM in [33, 34,35],PuPd连接符号：+

        \tilde{g}^{te}_{hh}, abTE in [14,24,15,25],PuPd连接符号：-
        \tilde{g}^{te}_{zz}, abTE in [11,21,12,22, 35,16,26],PuPd连接符号：+

        贝塞尔函数的积分：J2 = 2/(kr)*J1(kr) - J0(kr),
        其中 k 是水平径向波数，r是水平距离,
    参数说明：
        zsrc, zrec: 源点和测点的高度               float
        lsrc, lrec: 源点和测点的层号               int
        depth: 层界面的 z 坐标，1D数组，长度 >= 2   (nLayer,)
        etaH, etaV: 水平导纳率，垂直导纳率，        (nFreq, nLayer)
        zetaH, zetaV: 水平阻抗率，垂直阻抗率，      (nFreq, nLayer)
        kappa: 水平波数 kappa,                   (nOff, nLambda),水平距离数*dlf积分点数
        ab: a是接收点方向，b是源点方向，            (nAb,)
    """
    nFreq, nLayer = etaH.shape
    nOff, nLambda = kappa.shape
    
    # 程序只实现了电性测点，即EE和EM模式，没有实现磁场模式，即ME和MM模式
    # EE,EM模式对应a<3, ME,MM模式对应a>3
    # 采用互易定理来交换,实现磁场模式
    if mrec:
        if msrc:  #源和场都是磁性的, 交换eta和zeta参数与模式,(MM => EE).
            # G^mm_ab(s, r, e, z) = -G^ee_ab(s, r, -z, -e)
            etaH, zetaH = -zetaH, -etaH
            etaV, zetaV = -zetaV, -etaV
            etaH_J, zetaH_J = -zetaH_J, -etaH_J
            etaV_J, zetaV_J = -zetaV_J, -etaV_J

        else: #源是电性，场是磁性的, 交换测点rec与源点src位置(ME => EM).
            # G^me_ab(s, r, e, z) = -G^em_ba(r, s, e, z)
            zsrc, zrec = zrec, zsrc
            lsrc, lrec = lrec, lsrc
    # Gamma形状 (nFreq, nOff, nLayer, nLambda)
    # 计算 Gamma 及对 etaH,etaV,zetaH 的偏导
    Gamma, dG_detaH, dG_detaV, dG_dzetaH = GammaEval(kappa, etaH, etaV, zetaH)
    
    # 对每个参数 p 组合
    # 使用 np.einsum 对层维度求和：保留层维度 l，形状 (f, o, l, k, p)
    # 【修订G】删除调试 print (原 5 处); 本函数已由 greenFct_with_deriv 取代
    Gamma_J = (np.einsum('f o l k, f l p -> f o l k p', dG_detaH, etaH_J) +
                np.einsum('f o l k, f l p -> f o l k p', dG_detaV, etaV_J) +
                np.einsum('f o l k, f l p -> f o l k p', dG_dzetaH, zetaH_J))

    # 同样计算 Gamma_bar_JH
    Gamma_bar, dGb_dzetaH, dGb_dzetaV, dGb_detaH = GammaEval(kappa, zetaH, zetaV, etaH)
    # TE 模式同理保留层维度
    Gamma_bar_J = (np.einsum('f o l k, f l p -> f o l k p', dGb_dzetaH, zetaH_J) +
                    np.einsum('f o l k, f l p -> f o l k p', dGb_dzetaV, zetaV_J) +
                    np.einsum('f o l k, f l p -> f o l k p', dGb_detaH, etaH_J))

    (RPlus_TM, RMins_TM, dRpTM_detaH, dRpTM_dGamma,dRmTM_detaH, dRmTM_dGamma) = reflections_with_deriv(depth, etaH, Gamma, lrec, lsrc) # TM模式, 不使用zeta
    (RPlus_TE, RMins_TE,dRpTE_dzetaH, dRpTE_dGamma_bar,dRmTE_dzetaH, dRmTE_dGamma_bar)  = reflections_with_deriv(depth, zetaH, Gamma_bar, lrec, lsrc) # TE模式, 不使用eta
    # ==================== TM 模式 ====================
    # RPlus_TM 对 sigmaH/sigmaV 的导数
    RPlus_TM_J = (np.einsum('f o s k l, f l p -> f o s k p', dRpTM_detaH, etaH_J) +
                np.einsum('f o s k l, f o l k p -> f o s k p', dRpTM_dGamma, Gamma_J))
    # RMins_TM 对 sigmaH/sigmaV 的导数
    RMins_TM_J = (np.einsum('f o s k l, f l p -> f o s k p', dRmTM_detaH, etaH_J) +
                np.einsum('f o s k l, f o l k p -> f o s k p', dRmTM_dGamma, Gamma_J))
    # ==================== TE 模式 ====================
    # 注意：TE 模式下 reflections 输入的是 zetaH 和 Gamma_bar
    RPlus_TE_J = (np.einsum('f o s k l, f l p -> f o s k p', dRpTE_dzetaH, zetaH_J) +
                np.einsum('f o s k l, f o l k p -> f o s k p', dRpTE_dGamma_bar, Gamma_bar_J))

    RMins_TE_J = (np.einsum('f o s k l, f l p -> f o s k p', dRmTE_dzetaH, zetaH_J) +
                np.einsum('f o s k l, f o l k p -> f o s k p', dRmTE_dGamma_bar, Gamma_bar_J))

    # #计算全反射系数

    #传播系数：上行(up-going)Wu, 下行(down-going)Wd
    Wu, Wd, Wu_J, Wd_J       = propagators_with_deriv(Gamma[:,:,lrec,:], Gamma_J[:,:,lrec,:,:],    depth, zRec=zrec, lRec=lrec)
    WuBar, WdBar, WuBar_J, WdBar_J = propagators_with_deriv(Gamma_bar[:,:,lrec,:], Gamma_bar_J[:,:,lrec,:,:], depth, zRec=zrec, lRec=lrec)

    #整合格林函数
    g_tm_hh = [11,21,12,22]
    g_tm_hz = [13,23, 14,24,15,25]
    g_tm_zh = [31,32]
    g_tm_zz = [33, 34,35]
    g_te_hh = [14,24,15,25]
    g_te_zz = [11,21,12,22, 35,16,26]

    #根据ab判断是否需要计算TM或者TE模式：
    TM_abs = list(set([*g_tm_hh, *g_tm_hz, *g_tm_zh,*g_tm_zz,36]))
    TE_abs = list(set([*g_te_hh, *g_te_zz,36]))
    not_required_TM = [16, 26] #不需要计算TM模式
    not_required_TE = [13, 23, 31, 32, 33, 34, 35] #不需要计算TE模式
    gTM = np.zeros_like(Gamma[:,:,0,:])
    gTE = np.zeros_like(Gamma[:,:,0,:])

    #当ab为36时, G_EM_ZZ, 不会产生磁场(垂直磁偶极子不会产生垂直电场)
    #当ab=63时, G_EM_ZH,   垂直电偶极子不会产生水平磁场
    if ab in [36,63]: 
        return gTM, gTE

    if ab in TM_abs: #收发模式包括tm模式的格林函数
        gTM,gTM_J = getGreenCore_with_deriv(depth, RPlus_TM, RMins_TM, Wu, Wd, Gamma,RPlus_TM_J, RMins_TM_J, Wu_J, Wd_J, Gamma_J, lrec, lsrc, zsrc, zrec, ab, isTMMode=True, xdirect=xdirect)
        
    if ab in TE_abs: #收发模式包括te模式的格林函数
        gTE,gTE_J = getGreenCore_with_deriv(depth, RPlus_TE, RMins_TE, WuBar, WdBar, Gamma_bar,RPlus_TE_J, RMins_TE_J, WuBar_J, WdBar_J, Gamma_bar_J, lrec, lsrc, zsrc, zrec, ab, isTMMode=False, xdirect=xdirect)
        
    r""" eta/zeta的形状为 (nFreq, nLayer)
        GamLayer的形状为 (nFreq, nOff, nLambda)
        kappa 的形状为 (nOff, nLambda)
        [:, None, None] 变成 (nFreq, 1, 1)
        与 GamLayer 相乘时自动广播到 (nFreq, nOff, nLambda)
        发射源和测点之间的水平距离 off,r, [m]                  #水平距离， 形状为 (nOff=nSrc*nRec, )
        发射源和测点之间的和水平角度(x轴逆时针) angle,[rad]      #水平角度， 形状为 (nOff=nSrc*nRec, )
        贝塞尔函数 J2 = 1/kr J1 - J0,
        把J2的核函数分解到J1和J0
        J1_break = 1/kr J2_kernal
        J0_break = -J2_kernal
    """
    
    #根据ab组合green函数
    etaH_lrec = etaH[:,  lrec][:, None, None]
    etaH_lsrc = etaH[:,  lsrc][:, None, None]
    etaV_lrec = etaV[:,  lrec][:, None, None]
    etaV_lsrc = etaV[:,  lsrc][:, None, None]
    zetaH_lrec = zetaH[:, lrec][:, None, None]
    zetaH_lsrc = zetaH[:, lsrc][:, None, None]
    zetaV_lrec = zetaV[:, lrec][:, None, None]
    zetaV_lsrc = zetaV[:, lsrc][:, None, None]

    gamTM_lrec = Gamma[:,:,lrec,:]
    gamTM_lsrc = Gamma[:,:,lsrc,:]
    gamTE_lrec = Gamma_bar[:,:,lrec,:]
    gamTE_lsrc = Gamma_bar[:,:,lsrc,:]

    if ab in [11, 12, 21, 22]:
        gTM *= gamTM_lrec/etaH_lrec
        gTE *= zetaH_lsrc/gamTE_lsrc
    elif ab in [14, 15, 24, 25]:
        fact = etaH_lsrc/etaH_lrec
        gTM *= fact*gamTM_lrec
        gTM /= gamTM_lsrc #为啥这一项没有gTE的信息？
    elif ab in [13, 23]:
        gTE = np.zeros_like(gTM)
        fact = etaH_lsrc/etaH_lrec/etaV_lsrc
        gTM *= -fact*gamTM_lrec
        gTM /= gamTM_lsrc
    elif ab in [31, 32]:
        gTE = np.zeros_like(gTM)
        gTM /= etaV_lrec
    elif ab in [34, 35]:
        gTE = np.zeros_like(gTM)
        fact = etaH_lsrc/etaV_lrec
        gTM *= fact/gamTM_lsrc
    elif ab in [16, 26]:
        gTM = np.zeros_like(gTE)
        # 【修订B】empymod 为 zetaH_lsrc/zetaV_lsrc; 旧版曾误为 zetaH_lsrc/zetaH_lsrc (恒为1)
        fact = zetaH_lsrc/zetaV_lsrc
        gTE *= fact/gamTE_lsrc
    elif ab in [33, ]:
        gTE = np.zeros_like(gTM)
        fact = etaH_lsrc/etaV_lsrc/etaV_lrec
        gTM *= fact/gamTM_lsrc
    return gTM, gTE#, PuTE, PdTE, WuBar, WdBar,Gamma

def greenFct_with_deriv(zsrc, zrec, lsrc, lrec, depth, etaH, etaV, zetaH, zetaV, kappa, ab, xdirect, msrc, mrec, etaV_J, etaH_J, zetaV_J, zetaH_J):
    r"""
    计算格林函数：
    .. math::    
        :label: greenfct
        \tilde{g}^{tm}_{hh}, abTM in [11,21,12,22, ], PuPd连接符号：+
        \tilde{g}^{tm}_{hz}, abTM in [13,23, 14,24,15,25],PuPd连接符号：-
        \tilde{g}^{tm}_{zh}, abTM in [31,32],PuPd连接符号：-
        \tilde{g}^{tm}_{zz}, abTM in [33, 34,35],PuPd连接符号：+

        \tilde{g}^{te}_{hh}, abTE in [14,24,15,25],PuPd连接符号：-
        \tilde{g}^{te}_{zz}, abTE in [11,21,12,22, 35,16,26],PuPd连接符号：+

        贝塞尔函数的积分：J2 = 2/(kr)*J1(kr) - J0(kr),
        其中 k 是水平径向波数，r是水平距离,
    参数说明：
        zsrc, zrec: 源点和测点的高度               float
        lsrc, lrec: 源点和测点的层号               int
        depth: 层界面的 z 坐标，1D数组，长度 >= 2   (nLayer,)
        etaH, etaV: 水平导纳率，垂直导纳率，        (nFreq, nLayer)
        zetaH, zetaV: 水平阻抗率，垂直阻抗率，      (nFreq, nLayer)
        kappa: 水平波数 kappa,                   (nOff, nLambda),水平距离数*dlf积分点数
        ab: a是接收点方向，b是源点方向，            (nAb,)
    """
    nFreq, nLayer = etaH.shape
    nOff, nLambda = kappa.shape
    nParam = etaH_J.shape[-1]  # = 2*nLayer
    # 程序只实现了电性测点，即EE和EM模式，没有实现磁场模式，即ME和MM模式
    # EE,EM模式对应a<3, ME,MM模式对应a>3
    # 采用互易定理来交换,实现磁场模式
    if mrec:
        if msrc:  #源和场都是磁性的, 交换eta和zeta参数与模式,(MM => EE).
            # G^mm_ab(s, r, e, z) = -G^ee_ab(s, r, -z, -e)
            etaH, zetaH = -zetaH, -etaH
            etaV, zetaV = -zetaV, -etaV
            etaH_J, zetaH_J = -zetaH_J, -etaH_J
            etaV_J, zetaV_J = -zetaV_J, -etaV_J

        else: #源是电性，场是磁性的, 交换测点rec与源点src位置(ME => EM).
            # G^me_ab(s, r, e, z) = -G^em_ba(r, s, e, z)
            zsrc, zrec = zrec, zsrc
            lsrc, lrec = lrec, lsrc
    # Gamma形状 (nFreq, nOff, nLayer, nLambda)
    # 计算 Gamma 及对 etaH,etaV,zetaH 的偏导
    Gamma, dG_detaH, dG_detaV, dG_dzetaH = GammaEval(kappa, etaH, etaV, zetaH)
    
    # 对每个参数 p 组合
    # 使用 np.einsum 对层维度求和：保留层维度 l，形状 (f, o, l, k, p)
    Gamma_J = (np.einsum('f o l k, f l p -> f o l k p', dG_detaH, etaH_J) +
                np.einsum('f o l k, f l p -> f o l k p', dG_detaV, etaV_J) +
                np.einsum('f o l k, f l p -> f o l k p', dG_dzetaH, zetaH_J))

    # print(f"Gamma[0,0,1,0]:{Gamma[0,0,1,0]},Gamma_J[0,0,1,0,1]:{Gamma_J[0,0,1,0,1]}")
    # print(f"差分法：{eval_diff(
    #                        16.62154480127492+16.62154483430782j,
    #                        16.61324025674738+16.613240289796792j,
    #                        1.3982310797938675)}")

    # 同样计算 Gamma_bar_JH
    Gamma_bar, dGb_dzetaH, dGb_dzetaV, dGb_detaH = GammaEval(kappa, zetaH, zetaV, etaH)
    # TE 模式同理保留层维度
    Gamma_bar_J = (np.einsum('f o l k, f l p -> f o l k p', dGb_dzetaH, zetaH_J) +
                    np.einsum('f o l k, f l p -> f o l k p', dGb_dzetaV, zetaV_J) +
                    np.einsum('f o l k, f l p -> f o l k p', dGb_detaH, etaH_J))

    # print(f"Gamma_bar[0,0,1,0]:{Gamma_bar[0,0,1,0]},Gamma_bar_J[0,0,1,0,1]:{Gamma_bar_J[0,0,1,0,1]}")
    # print(f"差分法：{eval_diff(
    #                        16.62154480127492+16.62154483430782j,
    #                        16.61324025674738+16.613240289796792j,
    #                        1.3982310797938675)}")

    (RPlus_TM, RMins_TM, dRpTM_detaH, dRpTM_dGamma,dRmTM_detaH, dRmTM_dGamma) = reflections_with_deriv(depth, etaH, Gamma, lrec, lsrc) # TM模式, 不使用zeta
    (RPlus_TE, RMins_TE,dRpTE_dzetaH, dRpTE_dGamma_bar,dRmTE_dzetaH, dRmTE_dGamma_bar)  = reflections_with_deriv(depth, zetaH, Gamma_bar, lrec, lsrc) # TE模式, 不使用eta
    # ==================== TM 模式 ====================
    # RPlus_TM 对 sigmaH/sigmaV 的导数
    RPlus_TM_J = (np.einsum('f o s k l, f l p -> f o s k p', dRpTM_detaH, etaH_J) +
                np.einsum('f o s k l, f o l k p -> f o s k p', dRpTM_dGamma, Gamma_J))
    # RMins_TM 对 sigmaH/sigmaV 的导数
    RMins_TM_J = (np.einsum('f o s k l, f l p -> f o s k p', dRmTM_detaH, etaH_J) +
                np.einsum('f o s k l, f o l k p -> f o s k p', dRmTM_dGamma, Gamma_J))
    # ==================== TE 模式 ====================
    # 注意：TE 模式下 reflections 输入的是 zetaH 和 Gamma_bar
    RPlus_TE_J = (np.einsum('f o s k l, f l p -> f o s k p', dRpTE_dzetaH, zetaH_J) +
                np.einsum('f o s k l, f o l k p -> f o s k p', dRpTE_dGamma_bar, Gamma_bar_J))

    RMins_TE_J = (np.einsum('f o s k l, f l p -> f o s k p', dRmTE_dzetaH, zetaH_J) +
                np.einsum('f o s k l, f o l k p -> f o s k p', dRmTE_dGamma_bar, Gamma_bar_J))
    
    # print(f"RPlus_TM_J.shape: {RPlus_TM_J.shape}")
    # print(f"RPlus_TM[0,0,0,0]:{RPlus_TM[0,0,0,0]}")
    # print(f"RPlus_TM_J[0,0,0,0,1]:{RPlus_TM_J[0,0,0,0,1]}")
    # print(f"差分法：{eval_diff(
    #                        0.9999369545601693-6.304146522858349e-05j,
    #                        0.9999369230453261-6.307297609715458e-05j,
    #                        1.3982310797938675)}")

    # #计算全反射系数
    #传播系数：上行(up-going)Wu, 下行(down-going)Wd
    Wu, Wd, Wu_J, Wd_J       = propagators_with_deriv(Gamma[:,:,lrec,:], Gamma_J[:,:,lrec,:,:],    depth, zRec=zrec, lRec=lrec)
    WuBar, WdBar, WuBar_J, WdBar_J = propagators_with_deriv(Gamma_bar[:,:,lrec,:], Gamma_bar_J[:,:,lrec,:,:], depth, zRec=zrec, lRec=lrec)

    # print(f"Wu.shape: {Wu.shape}, Wu.norm():{np.linalg.norm(Wu)}, Wu_J.shape: {Wu_J.shape}, Wu_J.norm():{np.linalg.norm(Wu_J)}")
    # print(f"Wu[0,0,0]:{Wu[0,0,0]}")
    # print(f"Wu_J[0,0,0,1]:{Wu_J[0,0,0,1]}")
    # print(f"差分法：{eval_diff(
    #                        1.5512506929854447e-37-8.262361937552243e-37j,
    #                        1.5553280058168664e-37-8.265148995354653e-37j,
    #                        0.013982310797938676)}")


    #整合格林函数
    g_tm_hh = [11,21,12,22]
    g_tm_hz = [13,23, 14,24,15,25]
    g_tm_zh = [31,32]
    g_tm_zz = [33, 34,35]
    g_te_hh = [14,24,15,25]
    g_te_zz = [11,21,12,22, 35,16,26]

    #根据ab判断是否需要计算TM或者TE模式：
    TM_abs = list(set([*g_tm_hh, *g_tm_hz, *g_tm_zh,*g_tm_zz,36]))
    TE_abs = list(set([*g_te_hh, *g_te_zz,36]))
    not_required_TM = [16, 26] #不需要计算TM模式
    not_required_TE = [13, 23, 31, 32, 33, 34, 35] #不需要计算TE模式
    # 预分配导数数组（如果某模式没被计算，保持为零）
    
    # 整合格林函数
    gTM = np.zeros_like(Gamma[:,:,0,:])
    gTE = np.zeros_like(Gamma[:,:,0,:])
    gTM_J = np.zeros((nFreq, nOff, nLambda, nParam), dtype=etaH.dtype)
    gTE_J = np.zeros_like(gTM_J)
    TM_abs = list(set([11,12,21,22,13,23,14,24,15,25,31,32,33,34,35,36]))
    TE_abs = list(set([14,24,15,25,11,21,12,22,35,16,26,36]))
    
    #当ab为36时, G_EM_ZZ, 不会产生磁场(垂直磁偶极子不会产生垂直电场)
    #当ab=63时, G_EM_ZH,   垂直电偶极子不会产生水平磁场
    if ab in [36,63]: 
        return gTM, gTE, gTM_J, gTE_J

    if ab in TM_abs: #收发模式包括tm模式的格林函数
        gTM,gTM_J = getGreenCore_with_deriv(depth, RPlus_TM, RMins_TM, Wu, Wd, Gamma,RPlus_TM_J, RMins_TM_J, Wu_J, Wd_J, Gamma_J, lrec, lsrc, zsrc, zrec, ab, isTMMode=True, xdirect=xdirect)
        
    if ab in TE_abs: #收发模式包括te模式的格林函数
        gTE,gTE_J = getGreenCore_with_deriv(depth, RPlus_TE, RMins_TE, WuBar, WdBar, Gamma_bar,RPlus_TE_J, RMins_TE_J, WuBar_J, WdBar_J, Gamma_bar_J, lrec, lsrc, zsrc, zrec, ab, isTMMode=False, xdirect=xdirect)
    
    # print(f"gTM.shape: {gTM.shape}, gTM.norm():{np.linalg.norm(Wu)},")
    # print(f"gTM_J.shape: {gTM_J.shape}, gTM_J.norm():{np.linalg.norm(gTM_J)}")
    # print(f"gTM[0,0,0]:{gTM[0,0,0]}")
    # print(f"gTM_J[0,0,0,1]:{gTM_J[0,0,0,1]}")
    # print(f"差分法：{eval_diff(
    #                        -1.4104107943418917e-37+1.675365406977649e-36j,
    #                        -1.4179577623121063e-37+1.6760026332382926e-36j,
    #                        0.013982310797938676)}")

    #根据ab组合green函数
    etaH_lrec  = etaH[:,  lrec][:, None, None]
    etaH_lsrc  = etaH[:,  lsrc][:, None, None]
    etaV_lrec  = etaV[:,  lrec][:, None, None]
    etaV_lsrc  = etaV[:,  lsrc][:, None, None]
    zetaH_lrec = zetaH[:, lrec][:, None, None]
    zetaH_lsrc = zetaH[:, lsrc][:, None, None]
    zetaV_lrec = zetaV[:, lrec][:, None, None]
    zetaV_lsrc = zetaV[:, lsrc][:, None, None]

    gamTM_lrec = Gamma[:,:,lrec,:]
    gamTM_lsrc = Gamma[:,:,lsrc,:]
    gamTE_lrec = Gamma_bar[:,:,lrec,:]
    gamTE_lsrc = Gamma_bar[:,:,lsrc,:]
    # ========== 提取各层参数的导数（广播到 f,o,k,p） ==========
    d_etaH_lrec = etaH_J[:, lrec, :][:, None, None, :]   # (f,1,1,p)
    d_etaH_lsrc = etaH_J[:, lsrc, :][:, None, None, :]
    d_etaV_lrec = etaV_J[:, lrec, :][:, None, None, :]
    d_etaV_lsrc = etaV_J[:, lsrc, :][:, None, None, :]
    d_zetaH_lrec = zetaH_J[:, lrec, :][:, None, None, :]
    d_zetaH_lsrc = zetaH_J[:, lsrc, :][:, None, None, :]
    d_zetaV_lrec = zetaV_J[:, lrec, :][:, None, None, :]
    d_zetaV_lsrc = zetaV_J[:, lsrc, :][:, None, None, :]
    
    d_G_lrec = Gamma_J[:, :, lrec, :, :]          # (f,o,k,p)
    d_G_lsrc = Gamma_J[:, :, lsrc, :, :]
    d_Gb_lrec = Gamma_bar_J[:, :, lrec, :, :]   # (f,o,k,p)
    d_Gb_lsrc = Gamma_bar_J[:, :, lsrc, :, :]

    # ========== 根据 ab 组合 green 函数及其导数 ==========
    # 注意：必须先算导数表达式（用到乘法前的旧 gTM/gTE），再做 *= 赋值
    
    if ab in [11, 12, 21, 22]:
        # gTM *= gamTM_lrec / etaH_lrec
        C_TM = gamTM_lrec / etaH_lrec
        dC_TM = (d_G_lrec * etaH_lrec[..., None] - gamTM_lrec[..., None] * d_etaH_lrec) / (etaH_lrec[..., None] ** 2)
        gTM_J = gTM_J * C_TM[..., None] + gTM[..., None] * dC_TM
        gTM *= C_TM
        
        # gTE *= zetaH_lsrc / gamTE_lsrc
        C_TE = zetaH_lsrc / gamTE_lsrc
        dC_TE = (d_zetaH_lsrc * gamTE_lsrc[..., None] - zetaH_lsrc[..., None] * d_Gb_lsrc) / (gamTE_lsrc[..., None] ** 2)
        gTE_J = gTE_J * C_TE[..., None] + gTE[..., None] * dC_TE
        gTE *= C_TE

    elif ab in [14, 15, 24, 25]:
        # gTM *= (etaH_lsrc/etaH_lrec) * gamTM_lrec / gamTM_lsrc
        fact = etaH_lsrc / etaH_lrec
        dfact = (d_etaH_lsrc * etaH_lrec[..., None] - etaH_lsrc[..., None] * d_etaH_lrec) / (etaH_lrec[..., None] ** 2)
        
        C = fact * gamTM_lrec / gamTM_lsrc
        # 对数求导法：dC = C * (dfact/fact + dG_lrec/gam_lrec - dG_lsrc/gam_lsrc)
        dC = C[..., None] * (
            dfact / fact[..., None] +
            d_G_lrec / gamTM_lrec[..., None] -
            d_G_lsrc / gamTM_lsrc[..., None]
        )
        gTM_J = gTM_J * C[..., None] + gTM[..., None] * dC
        gTM *= C
        # gTE 此分支无额外系数，保持 getGreenCore 结果

    elif ab in [13, 23]:
        # gTE 清零
        gTE = np.zeros_like(gTE)
        gTE_J = np.zeros_like(gTE_J)
        
        # gTM *= -fact * gamTM_lrec / gamTM_lsrc
        # fact = etaH_lsrc / etaH_lrec / etaV_lsrc
        fact = etaH_lsrc / etaH_lrec / etaV_lsrc
        # 对数求导法：dfact/fact = d_etaH_lsrc/etaH_lsrc - d_etaH_lrec/etaH_lrec - d_etaV_lsrc/etaV_lsrc
        dfact_over_fact = (
            d_etaH_lsrc / etaH_lsrc[..., None] -
            d_etaH_lrec / etaH_lrec[..., None] -
            d_etaV_lsrc / etaV_lsrc[..., None]
        )
        
        C = -fact * gamTM_lrec / gamTM_lsrc
        dC = C[..., None] * (
            dfact_over_fact +
            d_G_lrec / gamTM_lrec[..., None] -
            d_G_lsrc / gamTM_lsrc[..., None]
        )
        gTM_J = gTM_J * C[..., None] + gTM[..., None] * dC
        gTM *= C

    elif ab in [31, 32]:
        # gTE 清零
        gTE = np.zeros_like(gTE)
        gTE_J = np.zeros_like(gTE_J)
        
        # gTM /= etaV_lrec  =>  C = 1/etaV_lrec
        C = 1.0 / etaV_lrec
        dC = -d_etaV_lrec / (etaV_lrec[..., None] ** 2)
        gTM_J = gTM_J * C[..., None] + gTM[..., None] * dC
        gTM *= C

    elif ab in [34, 35]:
        # gTE 清零
        gTE = np.zeros_like(gTE)
        gTE_J = np.zeros_like(gTE_J)
        
        # gTM *= (etaH_lsrc/etaV_lrec) / gamTM_lsrc
        fact = etaH_lsrc / etaV_lrec
        dfact = (d_etaH_lsrc * etaV_lrec[..., None] - etaH_lsrc[..., None] * d_etaV_lrec) / (etaV_lrec[..., None] ** 2)
        
        C = fact / gamTM_lsrc
        dC = (dfact * gamTM_lsrc[..., None] - fact[..., None] * d_G_lsrc) / (gamTM_lsrc[..., None] ** 2)
        gTM_J = gTM_J * C[..., None] + gTM[..., None] * dC
        gTM *= C

    elif ab in [16, 26]:
        # gTM 清零
        gTM = np.zeros_like(gTM)
        gTM_J = np.zeros_like(gTM_J)
        
        # gTE *= fact/gamTE_lsrc, 其中(fact = zetaH_lsrc/zetaV_lsrc)
        # 【修订B】旧版曾误为 zetaH_lsrc/zetaH_lsrc (恒为1), 导数 dfact 同步
        fact = zetaH_lsrc / zetaV_lsrc
        dfact = (d_zetaH_lsrc * zetaV_lsrc[..., None] - zetaH_lsrc[..., None] * d_zetaV_lsrc) / (zetaV_lsrc[..., None] ** 2)
        C  = fact / gamTE_lsrc
        dC = (dfact * gamTE_lsrc[..., None] - fact[..., None] * d_Gb_lsrc) / (gamTE_lsrc[..., None] ** 2)
        gTE_J = gTE_J * C[..., None] + gTE[..., None] * dC
        gTE *= C

    elif ab in [33, ]:
        # gTE 清零
        gTE = np.zeros_like(gTE)
        gTE_J = np.zeros_like(gTE_J)
        
        # gTM *= (etaH_lsrc/etaV_lsrc/etaV_lrec) / gamTM_lsrc
        fact = etaH_lsrc / etaV_lsrc / etaV_lrec
        dfact_over_fact = (
            d_etaH_lsrc / etaH_lsrc[..., None] -
            d_etaV_lsrc / etaV_lsrc[..., None] -
            d_etaV_lrec / etaV_lrec[..., None]
        )
        
        C = fact / gamTM_lsrc
        dC = C[..., None] * (dfact_over_fact - d_G_lsrc / gamTM_lsrc[..., None])
        # 等价展开：dC = (dfact*gamTM_lsrc - fact*d_G_lsrc) / gamTM_lsrc^2
        gTM_J = gTM_J * C[..., None] + gTM[..., None] * dC
        gTM *= C

    # print(f"gTM.shape: {gTM.shape}, gTM.norm():{np.linalg.norm(Wu)},")
    # print(f"gTM_J.shape: {gTM_J.shape}, gTM_J.norm():{np.linalg.norm(gTM_J)}")
    # print(f"gTM[0,0,0]:{gTM[0,0,0]}")
    # print(f"gTM_J[0,0,0,1]:{gTM_J[0,0,0,1]}")
    # print(f"差分法：{eval_diff(
    #                        -2.1581730604163896e-38+1.8230156416521318e-38j,
    #                        -2.159837680334525e-38+1.8228851827665373e-38j,
    #                        0.013982310797938676)}")

    return gTM, gTE, gTM_J, gTE_J

def wavenumber(zsrc, zrec, lsrc, lrec, depth, etaH, etaV, zetaH, zetaV, lambd, ab, xdirect, msrc, mrec, etaV_J, etaH_J, zetaV_J, zetaH_J):
    r"""
    计算波数域响应J0_kernal,J1_kernal
    """
    nfreq, _ = etaH.shape
    noff, nlambda = lambd.shape
    # Shape of gTM, gTE: (nfreq, noffs, nLambda)
    gTM, gTE, gTM_J, gTE_J=greenFct_with_deriv(zsrc, zrec, lsrc, lrec, depth, etaH, etaV, zetaH, zetaV, lambd, ab, xdirect, msrc, mrec,etaV_J, etaH_J, zetaV_J, zetaH_J)
    
    """调试代码
    if PRINT_TEST_INFO:
    ptGTM, ptGTE= empymod.kernel.greenfct(zsrc, zrec, lsrc, lrec, depth, etaH, etaV, zetaH, zetaV, lambd,ab, xdirect, msrc, mrec)
    boolA,boolB = np.allclose(gTM, ptGTM), np.allclose(gTE, ptGTE)
    if PRINT_TEST_INFO and (not boolA or not boolB):
        print(f"ab={ab}:Gamma 不一致:gTM==ptGTM:{boolA}, gTE==ptGTE:{boolB}")
        print(f"    gTM:{gTM[0,0,0]}, ptGTM:{ptGTM[0,0,0]}")
        print(f"    gTE:{gTE[0,0,0]}, ptGTE:{ptGTE[0,0,0]}")
    """
    
    # 给输出结果预分配空间
    if ab in [11, 22, 24, 15, 33]:
        PJ0 = np.zeros_like(gTM)
    else:
        PJ0 = None
    if ab in [11, 12, 21, 22, 14, 24, 15, 25]:
        PJ0b = np.zeros_like(gTM)
    else:
        PJ0b = None
    if ab not in [33, ]:
        PJ1 = np.zeros_like(gTM)
    else:
        PJ1 = None

    # 计算汉克尔积分里面的结果，gTM+gTE, 所有的积分全部有1/4pi, 故全部在这里除了
    fourpi = 4*np.pi
    Ptotal = (gTM+gTE)/fourpi
    lambd_full = lambd[None,:,:] # (noff, nlambda)==>(1, noff, nlambda)

    # 若为测磁场(ab中，a=[4,5,6]), 则采用互易定理计算 MM/EM 模式转换为 EE/EM 模式, 需要对结果乘以-1
    sign = -1 if mrec else 1 # 测磁场，则为-1，测电场则为1

    # 针对汉克尔编号分组 J0/J0b, J1 => J0, J1 Hankel Transform
    if ab in [11, 12, 21, 22, 14, 24, 15, 25]:    # Eqs 105, 106, 111, 112,(这些公式有J0，J2项目)
        # J2(kr) = 2/(kr)*J1(kr) - J0(kr)         #     119, 120, 123, 124
        # 1/2*J2(kr)k = 1/r * J1(kr) - 1/2J0(kr)k    # 多的1/2是1/8pi = 1/2* 1/4pi
        #             = 1/r * J1(kr) - 1/2J0(kr)k
        if ab in [14, 22]:
            sign *= -1
        PJ0b = sign/2*Ptotal*lambd_full     
        PJ1  = -sign*Ptotal                 #少掉的1/r 后续需要补上
        # J0
        if ab in [11, 22, 24, 15]:
            if ab in [22, 24]:
                sign *= -1
            eightpi = sign*8*np.pi
            PJ0 = (gTM-gTE)*lambd_full/eightpi

    elif ab in [13, 23, 31, 32, 34, 35, 16, 26]:  # Eqs 107, 113, 114, 115,(这些公式只有J1项目)
        if ab in [34, 26]:                        # .   121, 125, 126, 127
            sign *= -1
        dlambda = lambd_full*lambd_full
        PJ1     = sign*Ptotal*dlambda             

    elif ab in [33, ]:                            # Eq 116，(这些公式只有J0项目)
        tlambda = lambd_full*lambd_full*lambd_full
        PJ0 = sign*Ptotal*tlambda                 

    return PJ0, PJ1, PJ0b

def wavenumber_with_deriv(zsrc, zrec, lsrc, lrec, depth, etaH, etaV, zetaH, zetaV, lambd,
                          ab, xdirect, msrc, mrec, etaV_J, etaH_J, zetaV_J, zetaH_J):
    r"""
    计算波数域响应 PJ0, PJ1, PJ0b 及其对模型参数的导数。
    """
    nfreq, _ = etaH.shape
    noff, nlambda = lambd.shape

    # 值和导数
    gTM, gTE, gTM_J, gTE_J = greenFct_with_deriv(
        zsrc, zrec, lsrc, lrec, depth, etaH, etaV, zetaH, zetaV, lambd,
        ab, xdirect, msrc, mrec, etaV_J, etaH_J, zetaV_J, zetaH_J
    )

    # print(f"gTM[0,0,0]:{gTM[0,0,0]}, gTE[0,0,0]:{gTE[0,0,0]}")
    # print(f"gTM差分法：{eval_diff(
    #                        -2.1598360153879503e-38+1.8228853135984518e-38j,
    #                        -2.159837680334525e-38+1.8228851827665373e-38j,
    #                        1.3982310797938676e-05)}, 分析法:{gTM_J[0,0,0,1]}")
    # print(f"gTE差分法：{eval_diff(
    #                        2.159836015677315e-38-1.8228853135734818e-38j,
    #                        2.1598376806245994e-38-1.8228851827424714e-38j,
    #                        1.3982310797938676e-05)}, 分析法:{gTE_J[0,0,0,1]}")

    # 预分配输出（值和导数）
    if ab in [11, 22, 24, 15, 33]:
        PJ0 = np.zeros_like(gTM)
        PJ0_J = np.zeros_like(gTM_J)
    else:
        PJ0 = None
        PJ0_J = None

    if ab in [11, 12, 21, 22, 14, 24, 15, 25]:
        PJ0b = np.zeros_like(gTM)
        PJ0b_J = np.zeros_like(gTM_J)
    else:
        PJ0b = None
        PJ0b_J = None

    if ab not in [33, ]:
        PJ1 = np.zeros_like(gTM)
        PJ1_J = np.zeros_like(gTM_J)
    else:
        PJ1 = None
        PJ1_J = None

    # 公共项：Ptotal 及其导数
    fourpi = 4 * np.pi
    Ptotal = (gTM + gTE) / fourpi
    Ptotal_J = (gTM_J + gTE_J) / fourpi          # 线性组合，直接相加 (gTM_J, gTE_J符号相反,差分法难以验证)

    lambd_full = lambd[None, :, :]                # (1, noff, nlambda)
    # 导数计算时 lambd_full 是常数，只需在最后维广播
    lambd_broadcast = lambd_full[..., None]       # (1, noff, nlambda, 1)

    sign = -1 if mrec else 1

    # ========== 分支 1: J0 + J2(拆分为J0b+J1) ==========
    if ab in [11, 12, 21, 22, 14, 24, 15, 25]:
        if ab in [14, 22]:
            sign *= -1

        # PJ0b = sign/2 * Ptotal * lambd_full
        PJ0b = sign / 2 * Ptotal * lambd_full
        PJ0b_J = sign / 2 * Ptotal_J * lambd_broadcast

        # PJ1 = -sign * Ptotal
        PJ1 = -sign * Ptotal
        PJ1_J = -sign * Ptotal_J

        # PJ0 = (gTM - gTE) * lambd_full / eightpi
        if ab in [11, 22, 24, 15]:
            if ab in [22, 24]:
                sign *= -1
            eightpi = sign * 8 * np.pi
            PJ0 = (gTM - gTE) * lambd_full / eightpi
            PJ0_J = (gTM_J - gTE_J) * lambd_broadcast / eightpi

    # ========== 分支 2: 纯 J1 ==========
    elif ab in [13, 23, 31, 32, 34, 35, 16, 26]:
        if ab in [34, 26]:
            sign *= -1
        dlambda = lambd_full * lambd_full           # (1, noff, nlambda)
        PJ1 = sign * Ptotal * dlambda
        PJ1_J = sign * Ptotal_J * dlambda[..., None]  # (1, noff, nlambda, 1)

    # ========== 分支 3: 纯 J0 ==========
    elif ab in [33, ]:
        tlambda = lambd_full * lambd_full * lambd_full
        PJ0 = sign * Ptotal * tlambda
        PJ0_J = sign * Ptotal_J * tlambda[..., None]

    return PJ0, PJ1, PJ0b, PJ0_J, PJ1_J, PJ0b_J

def guardCrossLayerCancellation(ab, lsrc, lrec, sigmaRec, enforce=True):
    r"""
    【修订C】跨层配置数值守卫 (与 layeredmod.py / C++ layeredmod.h 同款,
    2026-09-04 定量验证, 2026-09-05 核对判据, 详见 layeredmod.h 头注释)

    失效模式: 接收分量为电场 E (ab 十位∈{1,2,3}) + 源/测点不同层
    + 测点层电导率极低 (<1e-10 S/m) 时, 电场核含 1/etaH_rec 大项
    (10 Hz 时可达 1e24, 超出 float64 精度倒数 4.5e15 约 6~8 个数量级),
    大项抵消后的浮点残差淹没真值——该配置在 float64 下不可解,
    不是实现 bug, 任何同精度算法 (DLF/QWE) 都一样.
    判据是【接收分量】(ab 十位), 与源类型无关; 磁场接收全部安全.

    放行(实测安全): 源/测点同层 (含 AEM 空气-空气, σ=1e-20 也准确);
    磁场接收跨层 (≤3e-4); 电场接收跨层但测点层 σ≥1e-10 (~1e-5).

    参数:
        ab       : 收发配置 (须传互易变换前的原始值)
        lsrc/lrec: 源/测点所在层号
        sigmaRec : 测点层水平电导率 [S/m]
        enforce  : True=抛 ValueError (默认); False=仅 RuntimeWarning
    """
    eFieldRec = 1 <= ab // 10 <= 3
    if not eFieldRec or lsrc == lrec or sigmaRec >= 1e-10:
        return
    msg = (f"layeredmod: 电场接收跨层 + 测点层电导率极低(σ_rec={sigmaRec:.1e} < 1e-10) "
           f"的配置在 float64 下存在灾难性抵消, 结果不可信"
           f"(任何 DLF/QWE 积分都一样, 详见 layeredmod.h 头注释). "
           f"请给测点层使用真实空气电导率(≥1e-8), 或显式 enforceGuard=False "
           f"豁免(仅用于验证该数值现象本身).")
    if enforce:
        raise ValueError(msg)
    warnings.warn(msg + " (enforceGuard=False 豁免)", RuntimeWarning)

def GreenLayered_with_deriv(srcList, recList, depth, freqTime, sigmaH, sigmaV, epermH, epermV, mpermH, mpermV, ab, xdirect=False,signal = None, kind='sin', dlf_hankel = empymod.filters.Hankel().key_101_2009, dlf_Fourier = empymod.filters.Fourier().key_81_2009, enableMatrix=False, enforceGuard=True):
    r"""
    层状介质下的电磁场格林函数, 同时返回对模型参数 (sigmaH, sigmaV) 的显式
    伴随雅可比 (链式求导).
    src 是列表： [xArr(nSrc), yArr(nSrc), zSrc], 即要求全部的测点在统一高度, 
    rec 是列表： [xArr(nRec), yArr(nRec), zRec], 即要求全部的源点在统一高度
    src 或者 rec若有多个高度，需要多次调用本函数.

    enforceGuard: 【修订C】跨层数值守卫, 默认 True=失效配置(电场接收跨层+
                  测点层 σ<1e-10)抛 ValueError; False=仅警告(仅用于验证该现象)
    """
    abInput = ab  # 【修订C】守卫需要互易变换前的原始 ab (十位=接收分量)
    # 检查源和接收点的类型, 是否为磁性源和接收点
    # 根据互易定理把磁场计算改为电场计算, 然后乘以-1
    ab, msrc, mrec = check_ab_reciprocity(ab) 

    c = 299792458              # 光速 Speed of light m/s
    mu_0 = 4e-7*np.pi          # 真空的磁导率 Magn. permeability of free space [H/m]
    epsilon_0 = 1./(mu_0*c*c)  # 真空的介电常数 Elec. permittivity of free space [F/m]

    depth = checkDepth(depth)               #depth 形状为 (nLayer,)
    nLayer = depth.shape[0]                 # 层数

    #idSrc/idRec，源点/测点所在层id，int 范围:[0, nLayer-1]
    src, zSrc, idSrc = check_SrcRec(srcList, depth) #zSrc/zRec，源点/测点高度，float
    rec, zRec, idRec = check_SrcRec(recList, depth) #src/rec，源点/测点位置，形状为 (3, nSrc)
    
    if signal is None:#频率域响应，freqTime为频率
        freq = np.atleast_1d(freqTime)              # 频率，形状为 (nFreq,)
        omega = 2*np.pi*freq                    # 角频率， 形状为 (nFreq,)
    else:#时域step-off响应, freqTime为时间点
        omega, timesExtend = get_dlf_points_(dlf_Fourier, freqTime) 
        freq = omega/(2*np.pi)

    nFreq = freq.shape[0]                   # 频率的数量
    omega = 2*np.pi*freq                    # 角频率， 形状为 (nFreq,)
    s     = 1j*omega                        # 拉普拉斯变换， 形状为 (nFreq,)

    #模型参数
    sigmaH = np.atleast_1d(sigmaH)          # 每层水平电导率， 形状为 (nLayer,)
    sigmaV = np.atleast_1d(sigmaV)          # 每层垂直电导率， 形状为 (nLayer,)
    epermH = np.atleast_1d(epermH)          # 每层相对水平介电常数， 形状为 (nLayer,)
    epermV = np.atleast_1d(epermV)          # 每层相对垂直介电常数， 形状为 (nLayer,)
    mpermH = np.atleast_1d(mpermH)          # 每层相对水平磁导率， 形状为 (nLayer,)
    mpermV = np.atleast_1d(mpermV)          # 每层相对垂直磁导率， 形状为 (nLayer,)

    # 【修订C】数值守卫: 电场接收(ab 十位∈{1,2,3}) + 源/测点不同层
    # + 测点层电导率极低(σ_rec<1e-10) => float64 灾难性抵消, 默认拒绝计算
    guardCrossLayerCancellation(abInput, idSrc, idRec, sigmaH[idRec], enforceGuard)

    epsilonH = epermH*epsilon_0             # 每层水平介电常数， 形状为 (nLayer,)
    epsilonV = epermV*epsilon_0             # 每层垂直介电常数， 形状为 (nLayer,)
    muH      = mpermH*mu_0                  # 每层水平磁导率， 形状为 (nLayer,)
    muV      = mpermV*mu_0                  # 每层垂直磁导率， 形状为 (nLayer,)

    # 【修订F】删除调试残留 "dx = sigmaH[1]*1e-8; sigmaH[1] += dx":
    # 该语句在正演前暗中扰动模型, 导致正演值与 GreenLayered 不一致、
    # 且与自身雅可比不自洽.

    # 每层导纳率
    etaH     = sigmaH + 1j*np.outer(omega, epsilonH)     # 水平导纳率， 形状为 (nFreq, nLayer)
    etaV     = sigmaV + 1j*np.outer(omega, epsilonV)     # 垂直导纳率， 形状为 (nFreq, nLayer)
    zetaH    = 1j*np.outer(omega,muH)                    # 水平阻抗率， 形状为 (nFreq, nLayer)
    zetaV    = 1j*np.outer(omega,muV)                    # 垂直阻抗率， 形状为 (nFreq, nLayer)

    nParam = 2 * nLayer # 参数的个数sigmaH+sigmaV
    # 利用广播直接构造
    etaH_J = np.zeros((nFreq, nLayer, nParam), dtype=etaH.dtype)
    etaH_J[:, :, :nLayer] = np.eye(nLayer)[None, :, :]   # (1, nLayer, nLayer) 广播到所有频点

    etaV_J = np.zeros((nFreq, nLayer, nParam), dtype=etaV.dtype)
    etaV_J[:, :, nLayer:] = np.eye(nLayer)[None, :, :]

    zetaH_J = np.zeros((nFreq, nLayer, nParam), dtype=zetaH.dtype)
    zetaV_J = np.zeros((nFreq, nLayer, nParam), dtype=zetaV.dtype)

    #计算发射源到接收点的距离.
    nSrc = src.shape[1] # 发射源的个数
    nRec = rec.shape[1] # 接收点的个数
    # 发射源和测点之间的水平距离 off,r, [m]                  #水平距离， 形状为 (nSrc*nRec, )
    # 发射源和测点之间的和水平角度(x轴逆时针) angle,[rad]      #水平角度， 形状为 (nSrc*nRec, )
    off, angle = get_off_angle(src, rec, nSrc, nRec)
    nOff = off.shape[0] # 水平距离的个数
    ang_fact = angle_factor(angle, ab, msrc, mrec)

    # 【修订D】全空间短路（对齐 empymod fem() 的 isfullspace 早退）:
    # 所有层物性完全一致 => 无界面 => 二次场与其导数恒零, 直接返回,
    # 跳过 DLF 矩阵构建与 Hankel 卷积, 避免退化路径产生 NaN.
    # xdirect=False 时需要波数域直达场, 不短路; ab=36/63 同样恒零.
    uniformModel = all(np.all(v == v[0]) for v in (sigmaH, sigmaV, epermH, epermV, mpermH, mpermV))
    if ab in [36, 63] or (xdirect is not False and uniformModel):
        nParam = 2 * nLayer
        if signal is None:
            return (np.zeros((nFreq, nOff), dtype=np.complex128),
                    np.zeros((nFreq, nOff, nParam), dtype=np.complex128))
        nTimes = np.atleast_1d(freqTime).size
        return (np.zeros((nTimes, nOff), dtype=np.float64),
                np.zeros((nTimes, nOff, nParam), dtype=np.float64))

    # 【修订H】不再无视 dlf_hankel 参数硬编码 key_101_2009, 使用传入参数
    kappa, off_dlf = get_dlf_points_(dlf_hankel, off)         # 滞后卷积所需的水平波数 kappa, 和滞后卷积扩展的水平距离 off_dlf
    kappa   = np.atleast_2d(kappa) # 这里kappa被展开成了1*NLambda了, 只对应一列nOff,需要后续插值出nOff
    nLambda = kappa.size
    #获取汉克尔积分的核
    J0, J1, J0b, J0_J, J1_J, J0b_J =wavenumber_with_deriv(zSrc, zRec, idSrc, idRec, depth, etaH, etaV, zetaH, zetaV, kappa, ab, xdirect, msrc, mrec,etaV_J=etaV_J, etaH_J=etaH_J, zetaV_J=zetaV_J, zetaH_J=zetaH_J,)
    EMField = np.zeros((nFreq, nOff), dtype=np.complex128)
    EMField_J = np.zeros((nFreq, nOff, nParam), dtype=np.complex128)
    J0 = np.zeros_like(J1) if J0 is None else J0
    J1 = np.zeros_like(J0) if J1 is None else J1
    J0b = np.zeros_like(J0) if J0b is None else J0b
    # 导数同样同步处理
    if J0_J is None:
        J0_J = np.zeros_like(J1_J if J1_J is not None else J0b_J if J0b_J is not None else np.zeros((nFreq, nOff, nLambda, nParam)))
    if J1_J is None:
        J1_J = np.zeros_like(J0_J)
    if J0b_J is None:
        J0b_J = np.zeros_like(J0_J)

    #这个方法似乎更加准一点点？
    if enableMatrix:
        zero_base = np.zeros((nFreq, nOff), dtype=np.complex128)
        dlf_j0 = fast_hankel_transform_matrix(dlf_hankel, off_dlf, kappa.squeeze(), 'j0')
        dlf_j1 = fast_hankel_transform_matrix(dlf_hankel, off_dlf, kappa.squeeze(), 'j1')
        interpMatrix = interpHighOrderMatrix(np.log(off), np.log(off_dlf), order=4)
        J0_dlf, J0_dlf_J   = lagged_convMatrix_with_deriv(dlf_j0, interpMatrix, J0, J0_J,  off_dlf) if J0  is not None else zero_base.copy()
        J0b_dlf, J0b_dlf_J = lagged_convMatrix_with_deriv(dlf_j0, interpMatrix, J0b,J0b_J, off_dlf) if J0b is not None else zero_base.copy()
        J1_dlf, J1_dlf_J   = lagged_convMatrix_with_deriv(dlf_j1, interpMatrix, J1, J1_J,  off_dlf) if J1  is not None else zero_base.copy()
        # 正演 + 导数
        EMField, EMField_J = gather_PJ_with_deriv((J0_dlf, J1_dlf, J0b_dlf),(J0_dlf_J, J1_dlf_J, J0b_dlf_J),ang_fact, off, ab)
    else:
        EMField = np.zeros((nFreq, nOff), dtype=np.complex128)
        J0 = np.zeros_like(J1) if J0 is None else J0
        J1 = np.zeros_like(J0) if J1 is None else J1
        J0b = np.zeros_like(J0) if J0b is None else J0b
        for idF in range(nFreq):
            PJ_F = tuple([J0[idF], J1[idF], J0b[idF]])
            EMField[idF] = dlf_lagged(PJ_F, dlf_hankel, off_dlf[::-1], off, ang_fact, ab)
        for idF in range(nFreq):
            PJ_F = tuple([J0[idF], J1[idF], J0b[idF]])
            EMField[idF] = dlf_lagged(PJ_F, dlf_hankel, off_dlf[::-1], off, ang_fact,ab)
            # 导数：对 nParam 循环，每个参数独立走相同的 DLF
            for p in range(nParam):
                PJ_F_J = (J0_J[idF, ..., p], J1_J[idF, ..., p], J0b_J[idF, ..., p])
                EMField_J[idF, :, p] = dlf_lagged(PJ_F_J, dlf_hankel, off_dlf[::-1], off, ang_fact, ab)

    # #如果计算的不是频率域响应, 需要转换成时间域
    if signal is not None:#需要做时频变换
        # EMField = tem_with_deriv(EMField, EMField_J, 2*np.pi*freq, timesExtend, freqTime, signal, dlf_Fourier = dlf_Fourier,kind=kind)
        # outField, transFormMatrix, transFormFunc = tem_matrixFormFunc(EMField, 2*np.pi*freq, timesExtend, freqTime, signal, dlf_Fourier = dlf_Fourier,kind=kind)
        kind = 'cos' if signal < 0 else 'sin'
        fourierTransformMatrix = fast_hankel_transform_matrix(dlf=dlf_Fourier, out_axis=timesExtend, in_axis=omega, type=kind)
        interpMatrix = interpHighOrderMatrix(xWanted=np.log(freqTime), xIn=np.log(timesExtend), order=5)
        outField, outField_J, transFormMatrix, transFormFunc, transFormFunc_J =tem_matrixFormFunc_with_deriv(interpMatrix, fourierTransformMatrix, EMField, EMField_J,  2*np.pi*freq, timesExtend, freqTime, signal,dlf_Fourier=dlf_Fourier, kind=kind)
        EMField = outField
        EMField_J = outField_J

    return EMField, EMField_J



if __name__ == "__main__":
    import numpy as np
    import matplotlib.pyplot as plt
    np.random.seed(0)
    # ========== 1. empymod波数域响应 ==========
    thickness = np.ceil(np.logspace(1, 1.8, 20))
    depth = np.r_[0,[np.sum(thickness[:i]) for i in range(1, len(thickness)+1)]]
    nLayer = len(depth)+1
    sigmaH=sigmaV = 1.0/np.random.rand(nLayer)*1e3
    sigmaH[0]=1e-20
    res = 1.0/np.r_[sigmaH]
    epermV=epermH=np.ones_like(sigmaH)
    mpermV=mpermH=np.ones_like(sigmaH)
    epermV[0]=.0 #必须要加,空气的介电常数为0，不然会出现数值不稳定的情况
    epermH[0]=.0 #必须要加,空气的介电常数为0，不然会出现数值不稳定的情况
    # freq = [1e10]
    freq = np.logspace(-3, 10, 101)
    ab = 11
    EEMode=[11,12,13,21,22,23,31,32,33]
    EMmode=[14,24,34,15,25,35,16,26,36]
    MEmode=[41,42,43,51,52,53,61,62,63]
    MMmode=[44,54,64,45,55,65,46,56,66]
    PRINT_TEST_INFO = False
    for idx in range(1):
        randSrcZ = np.random.rand() * 50 -120
        src = np.r_[0, 0, randSrcZ]
        randRecZ = np.random.rand() * 500
        rec=[[15, 20], [15, -2000], -50]
        TotalTimeMe, TotalTimePy = 0, 0
        # for ab in [*EEMode, *EMmode, *MEmode, *MMmode]:
        for ab in [62]:
            signal = None
            t1 = time.time()
            EMme,EMme_J = GreenLayered_with_deriv(src, rec, depth, freq, sigmaH, sigmaV, epermH, epermV, mpermH, mpermV, ab,xdirect=None,signal=signal,enableMatrix=True)
            t2 = time.time()
            EMpy = empymod.dipole(src, rec, depth, res, freqtime=freq, ab=ab, verb=0, epermH=epermH, epermV=epermV, mpermH=mpermH, mpermV=mpermV,xdirect=None,signal=signal, ht='dlf',htarg={"dlf":empymod.filters.Hankel().key_101_2009,"pts_per_dec":-1},ft='dlf', ftarg={"dlf":empymod.filters.Fourier().key_81_2009,"pts_per_dec":-1})
            t3 = time.time()
            TotalTimeMe += t2-t1
            TotalTimePy += t3-t2
            boolA = np.allclose(EMpy, EMme, rtol=1e-8)
            if not boolA:
                print(f"ab:{ab:2d}:EMpy==EMme:{np.allclose(EMpy, EMme, rtol=1e-6)}, zSrc:{src[2]}, zRec:{rec[2]}")
                print(f"    {EMpy.flatten()[0]},  {EMme.flatten()[0]}")
                print(f"    {EMpy.flatten()[-1]},  {EMme.flatten()[-1]}")
        print(f"第{idx}轮测试结束...,我的实现耗时{TotalTimeMe},empymod耗时{TotalTimePy}")
    print(f"测试结束")
    FreqTimes = np.logspace(-6, -1, 41)
    for idx in range(1):
        randSrcZ = np.random.rand() * 50 -120
        src = np.r_[0, 0, randSrcZ]
        randRecZ = np.random.rand() * 500
        rec=[[15, 20], [15, -2000], -50]
        # rec=[15, 15, -50]
        TotalTimeMe, TotalTimePy = 0, 0
        # for ab in [*EEMode, *EMmode, *MEmode, *MMmode]:
        for ab in [62]:
            t1 = time.time()
            signal = 0
            EMme,_ = GreenLayered_with_deriv(src, rec, depth, FreqTimes, sigmaH, sigmaV, epermH, epermV, mpermH, mpermV, ab,xdirect=None, signal=signal, kind='sin')
            t2 = time.time()
            EMpy = empymod.dipole(src, rec, depth, res, freqtime=FreqTimes, ab=ab, verb=0, epermH=epermH, epermV=epermV, mpermH=mpermH, mpermV=mpermV, xdirect=None, signal=signal, ht='dlf',htarg={"dlf":empymod.filters.Hankel().key_101_2009,"pts_per_dec":-1}, ft='dlf', ftarg={"dlf":empymod.filters.Fourier().key_81_2009,"pts_per_dec":-1})
            
            # EMpy = empymod.bipole(src=[0,0,randSrcZ, 90, 0], rec=[[15, 20], [15, -2000], -50, 0, 90],depth=depth, res=res, freqtime=FreqTimes, signal=signal, aniso=np.ones_like(res), epermH=epermH, epermV=epermV, mpermH=mpermH, mpermV=mpermV, msrc=False, mrec=True, strength=1.0,verb=0, ft='dlf', ftarg={"dlf":empymod.filters.Fourier().key_81_2009,"pts_per_dec":-1})
            t3 = time.time()
            TotalTimeMe += t2-t1
            TotalTimePy += t3-t2
            boolA = np.allclose( EMme,EMpy, rtol=1e-8)
            # if not boolA:
            #     print(f"ab:{ab:2d}:EMpy==EMme:{np.allclose(EMpy, EMme, rtol=1e-6)}, zSrc:{src[2]}, zRec:{rec[2]}")
            #     print(f"    {EMpy[0,0]},  {EMme[0,0]}")
            #     for idy in range(EMpy.shape[0]):
            #         print(f"    {EMpy[idy,0]},  {EMme[idy,0]}")
        print(f"第{idx}轮测试结束...,我的实现耗时{TotalTimeMe},empymod耗时{TotalTimePy}")
    print(f"测试结束")

    plt.loglog(FreqTimes, np.abs(EMpy[:,0]), 'ks-',label="empymod.real")
    plt.loglog(FreqTimes, np.abs(EMme[:,0]), 'rx-',label="me.real")
    plt.legend()
    plt.show()