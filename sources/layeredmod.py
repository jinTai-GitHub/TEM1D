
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
import utils_dlfFWD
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
  【修订A】fields() 中"测点在源层下方且源不在顶层"(lrec>lsrc 且 lsrc!=0)
      分支的环行波指数为 ds+dMins (源->上界面->反射回下界面);
      旧版曾误写为 ds+dPlus, 与 empymod.kernel.fields 核对确认.
      修复前该配置与 empymod 可相差数倍, 修复后一致 (~1e-4).
  【修订B】greenFct() 中 ab=[16,26] 的系数为 zetaH_lsrc/zetaV_lsrc
      (empymod 版本); 旧版曾误写为 zetaH_lsrc/zetaH_lsrc (恒为1).
      仅当磁导率各向异性 (mpermH!=mpermV) 时有差别.
  【修订C】新增跨层数值守卫 guardCrossLayerCancellation + GreenLayered
      新参数 enforceGuard=True: 电场接收(ab 十位∈{1,2,3}) + 源/测点
      不同层 + 测点层电导率极低(<1e-10) 的配置在 float64 下存在灾难性
      抵消, 默认抛 ValueError. 详见 guardCrossLayerCancellation 注释.
  【修订D】GreenLayered 新增全空间短路 (对齐 empymod fem() 的
      isfullspace 早退): 所有层物性完全一致 (无界面 => 二次场恒零)
      且 xdirect!=False 时, 以及 ab_calc∈{36,63} 时, 直接返回零,
      跳过 DLF 矩阵构建与 Hankel 卷积, 避免退化路径产生 NaN.
      补充: fields() 中 dPlus/ds 初始化为 0 (对齐 C++), 修复单层
      全空间 (lsrc==0 同时为 srcAtFirstLayer/srcAtLastLayer) 时
      eq.81.simple 分支引用未定义 dPlus 的 UnboundLocalError.
  【修订E】fields() 中 dMins 增加顶层源防御: lsrc==0 时 depth[0]=-inf,
      dMins=zsrc-(-inf)=+inf; dMins 只在 lsrc>=1 分支被使用, 赋 0 防御.
  注: C++ 版的 findLayer 单层误判修复为 C++ 专有问题 (python 版
      check_SrcRec 用 np.digitize, 单层 depth=[-inf] 行为正确, 无需修改).
=====================================================================
"""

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
    """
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
        # interpMatrix = interpHighOrderMatrix(np.log(out_pts), np.log(int_pts[::-1]), order=9)
        # out_signal = interpMatrix @ out_angle[::-1]
        # out_signal *= ang_fact
        # out_signal += interpMatrix @ out_noang[::-1]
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
        print(f"滤波系数长度:{dlf_length}, 阶跃响应的时刻长度:{step_length}, 输入的频率长度:{freqs_length}")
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
    def transFormFunc(transFormMatrix,inPutField):
        inPutField = inPutField*fact[:,np.newaxis]
        transField = inPutField.real if kind=='cos' else -inPutField.imag
        EMField = transFormMatrix @ transField
        return EMField
    return transFormFunc(transFormMatrix,EMField), transFormMatrix, transFormFunc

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

def calc_rloc(etaH, Gamma, idz, pm):
    r"""
    计算第idz个层的局部反射系数, 包括向上和向下
    plus: True  ==> +符号，从下往上的反射(在本层的下界面), 需要用到 idz, idz+1
    mins: False ==> -符号，从上往下的反射(在本层的上界面), 需要用到 idz, idz-1
    pm: plus or minus, plus=>1, minus=>-1
    return: rloc形状 (nFreq, nOff, nLambda)
    """
    f1 = etaH[:, idz+pm][:, None, None] * Gamma[:, :, idz, :]
    f2 = etaH[:, idz][:, None, None] * Gamma[:, :, idz+pm, :]
    rloc = (f1 - f2) / (f1 + f2)
    return rloc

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
        rnloc = calc_rloc(etaH, Gamma, idz, pm)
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
        rnloc = calc_rloc(etaH, Gamma, idz, pm)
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

def propagators(recLayerGamma, depth, zRec, lRec):
    r"""
    计算在测点所在层的传播系数。eq.74
    参数说明：
        recLayerGamma   : 在测点所在层的传播系数, shape=(frequency, offset, lambda)
        depth           : 层界面, shape=(nLayer,)
        zRec            : 测点高度, float
        lRec            : 测点所在层, int
        Wu              : 上行波(up-going), Wu = exp(-Gamma*(depth[lRec+1] - Zrec))
        Wd              : 下行波(down-going), Wd = exp(-Gamma*(Zrec - depth[lRec]))
    """
    Wu = np.zeros_like(recLayerGamma)
    Wd = np.zeros_like(recLayerGamma)
    nLayer = depth.shape[0]   #层状模型层数
    if lRec !=0:                #测点不在最顶层才有下行波传播系数
        ddepth = zRec - depth[lRec]      # 测点到其所在层的上界面的距离
        Wd = np.exp(-recLayerGamma*ddepth)
    if lRec != nLayer-1:        #测点不在最底层才有上行波传播系数
        ddepth = depth[lRec + 1] - zRec  # 测点到其所在层的下界面的距离
        Wu = np.exp(-recLayerGamma*ddepth)
    return Wu, Wd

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
    # 【修订D-补】dPlus/ds 初始化为 0 (对齐 C++ 版 double dPlus=0.0, ds=0.0):
    # 单层全空间时 lsrc==0 同时满足 srcAtFirstLayer 与 srcAtLastLayer,
    # eq.81.simple 分支会引用 dPlus; 此时无界面 RpSrc=RmSrc=0,
    # Pu/Pd 结果不受初值影响, 仅避免 UnboundLocalError.
    dPlus = 0.0
    ds = 0.0
    if not srcAtLastLayer:#源不在最底层,可以计算dPlus, ds
        dPlus = depth[lsrc+1]-zsrc
        ds = depth[lsrc+1]-depth[lsrc]
        Ms = 1-RmSrc*RpSrc*np.exp(-2*GamSrc*ds)
    # 【修订E】lsrc==0 时 depth[0]==-inf (checkDepth 恒定给顶层补 -inf 上界面),
    # 直接计算 dMins=zsrc-(-inf)=+inf; dMins 只在 lsrc>=1 的分支被实际使用,
    # 此处对顶层源赋 0 防御 (对齐 C++ 版, 避免下游出现 inf/NaN 风险).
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
            # 旧版曾误为 ds+dPlus; 经与 empymod.kernel.fields 核对确认, 修复后一致(~1e-4)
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
    return green, Pu, Pd

def GammaEval(lambd, etaH,etaV, zetaH):
    lamb2 = lambd[None, :, None, :] ** 2  
    etaH  = etaH[:, None, :, None]
    etaV  = etaV[:, None, :, None] 
    zetaH = zetaH[:, None, :, None] 
    return np.sqrt(lamb2*etaH/etaV + zetaH*etaH)
def greenFct(zsrc, zrec, lsrc, lrec, depth, etaH, etaV, zetaH, zetaV, kappa, ab, xdirect, msrc, mrec):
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
        else: #源是电性，场是磁性的, 交换测点rec与源点src位置(ME => EM).
            # G^me_ab(s, r, e, z) = -G^em_ba(r, s, e, z)
            zsrc, zrec = zrec, zsrc
            lsrc, lrec = lrec, lsrc

    Gamma = GammaEval(kappa, etaH,etaV, zetaH)# 形状 (nFreq, nOff, nLayer, nLambda)
    Gamma_bar = GammaEval(kappa, zetaH,zetaV, etaH)# 形状 (nFreq, nOff, nLayer, nLambda)
    #计算全反射系数
    RPlus_TM, RMins_TM = reflections(depth, etaH, Gamma, lrec, lsrc) # TM模式, 不使用zeta
    RPlus_TE, RMins_TE = reflections(depth, zetaH, Gamma_bar, lrec, lsrc) # TE模式, 不使用eta

    """调试代码
    if PRINT_TEST_INFO:
    empyRpTM, empyRmTM = empymod.kernel.reflections(depth, etaH, Gamma, lrec, lsrc)
    empyRpTE, empyRmTE = empymod.kernel.reflections(depth, zetaH, Gamma_bar, lrec, lsrc)
    boolA,boolB,boolC,boolD = np.allclose(RPlus_TM, empyRpTM), np.allclose(RMins_TM, empyRmTM), np.allclose(RPlus_TE, empyRpTE), np.allclose(RMins_TE, empyRmTE)
    if PRINT_TEST_INFO and (not boolA or not boolB or not boolC or not boolD):
        print(f"RpTM:{boolA}; RmTM:{boolB}; RpTE:{boolC}; RmTE:{boolD}")
        print(f"lsrc:{lsrc}, lrec:{lrec}")
        print(f"    RpTM:{RPlus_TM[0,0,0,0]}, empyRpTM:{empyRpTM[0,0,0,0]}")
        print(f"    RpTE:{RPlus_TE[0,0,0,0]}, empyRpTE:{empyRpTE[0,0,0,0]}")
        print(f"    RmTM:{RMins_TM[0,0,0,0]}, empyRmTM:{empyRmTM[0,0,0,0]}")
        print(f"    RmTE:{RMins_TE[0,0,0,0]}, empyRmTE:{empyRmTE[0,0,0,0]}")
    """


    #传播系数：上行(up-going)Wu, 下行(down-going)Wd
    Wu, Wd       = propagators(Gamma[:,:,lrec,:],     depth, zRec=zrec, lRec=lrec)
    WuBar, WdBar = propagators(Gamma_bar[:,:,lrec,:], depth, zRec=zrec, lRec=lrec)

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
        gTM,PuTM,PdTM = getGreenCore(depth, RPlus_TM, RMins_TM, Wu, Wd, Gamma, lrec, lsrc, zsrc, zrec, ab, isTMMode=True, xdirect=xdirect)
    if ab in TE_abs: #收发模式包括te模式的格林函数
        gTE,PuTE,PdTE = getGreenCore(depth, RPlus_TE, RMins_TE, WuBar, WdBar, Gamma_bar, lrec, lsrc, zsrc, zrec, ab, isTMMode=False, xdirect=xdirect)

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
        # 【修订B】empymod 为 zetaH_lsrc/zetaV_lsrc; 旧版曾误为
        # zetaH_lsrc/zetaH_lsrc (恒为1), 仅磁导率各向异性 (mpermH!=mpermV) 时有差别
        fact = zetaH_lsrc/zetaV_lsrc
        gTE *= fact/gamTE_lsrc
    elif ab in [33, ]:
        gTE = np.zeros_like(gTM)
        fact = etaH_lsrc/etaV_lsrc/etaV_lrec
        gTM *= fact/gamTM_lsrc
    return gTM, gTE#, PuTE, PdTE, WuBar, WdBar,Gamma

def wavenumber(zsrc, zrec, lsrc, lrec, depth, etaH,etaV, zetaH, zetaV, lambd, ab, xdirect, msrc, mrec):
    r"""
    计算波数域响应J0_kernal,J1_kernal
    """
    nfreq, _ = etaH.shape
    noff, nlambda = lambd.shape
    # Shape of gTM, gTE: (nfreq, noffs, nLambda)
    gTM, gTE=greenFct(zsrc, zrec, lsrc, lrec, depth, etaH, etaV, zetaH, zetaV, lambd, ab, xdirect, msrc, mrec)
    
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

def guardCrossLayerCancellation(ab, lsrc, lrec, sigmaRec, enforce=True):
    r"""
    【修订C】跨层配置数值守卫 (移植自 C++ 版 layeredmod.h; 2026-09-04 定量验证,
    2026-09-05 核对判据, 详见 layeredmod.h 头注释与 air_rec_test/结论.md)

    失效模式: 接收分量为电场 E (ab 十位∈{1,2,3}) + 源/测点不同层
    + 测点层电导率极低 (<1e-10 S/m) 时, 电场核含 1/etaH_rec 大项
    (10 Hz 时可达 1e24, 超出 float64 精度倒数 4.5e15 约 6~8 个数量级;
    磁源经互易交换后等效为电场源置于低 σ 层, 同样引入该因子),
    大项抵消后的浮点残差淹没真值. 实测 empymod 换 DLF 滤波器长度结果差
    25~670 倍, 换 QWE 自适应积分也对不上——不是本实现的 bug,
    任何同精度算法都一样.

    判据说明: 检查的是【接收分量】(ab 十位∈{1,2,3}), 与源类型无关——
    失效清单含磁源 ab=15/24/35; 磁场接收 (ab 十位∈{4,5,6}) 全部安全.

    放行(实测安全): 源/测点同层 (含 AEM 空气-空气, σ=1e-20 也准确);
    磁场接收跨层 (误差 ≤3e-4); 电场接收跨层但测点层 σ≥1e-10 (一致到 ~1e-5).

    建议: 为 FEM 提供一次场时空气电导率取真实值 (≥1e-8, 与网格空气域一致);
    确需 σ_air→0 极限时用收敛序列 (1e-6/1e-8/1e-10) 外推, 不要单点取 1e-20.

    参数:
        ab       : 收发配置 (须传互易变换前的原始值; 个位=源 1-3 电/4-6 磁,
                   十位=接收 1-3 E/4-6 H)
        lsrc/lrec: 源/测点所在层号
        sigmaRec : 测点层水平电导率 [S/m]
        enforce  : True=失效配置抛 ValueError (默认);
                   False=仅 RuntimeWarning (仅用于验证该数值现象本身)
    """
    eFieldRec = 1 <= ab // 10 <= 3   # 十位=接收分量, 1-3 为电场接收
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

def GreenLayered(srcList, recList, depth, freqTime, sigmaH, sigmaV, epermH, epermV, mpermH, mpermV, ab, xdirect=False,signal = None, kind='sin', dlf_hankel = empymod.filters.Hankel().key_101_2009, dlf_Fourier = empymod.filters.Fourier().key_81_2009, enableMatrix=False, enforceGuard=True):
    r"""
    层状介质下的电磁场格林函数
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

    c = 299792458              # Speed of light m/s
    mu_0 = 4e-7*np.pi          # 真空的磁导率 Magn. permeability of free space [H/m]
    epsilon_0 = 1./(mu_0*c*c)  # 真空的介电常数 Elec. permittivity of free space [F/m]

    depth = checkDepth(depth)               #depth 形状为 (nLayer,)
    nLayer = depth.shape[0]                 # 层数

    #idSrc/idRec，源点/测点所在层id，int 范围:[0, nLayer-1]
    src, zSrc, idSrc = check_SrcRec(srcList, depth) #zSrc/zRec，源点/测点高度，float
    rec, zRec, idRec = check_SrcRec(recList, depth) #src/rec，源点/测点位置，形状为 (3, nSrc)

    #频率
    
    if signal is None:#频率域响应，freqTime为频率
        freq = np.atleast_1d(freqTime)              # 频率，形状为 (nFreq,)
        omega = 2*np.pi*freq                    # 角频率， 形状为 (nFreq,)
    else:#时域step-off响应, freqTime为时间点
        omega, timesExtend = get_dlf_points_(dlf_Fourier, freqTime)
        freq = omega/(2*np.pi)
    nFreq = freq.shape[0]                   # 频率的数量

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

    # 每层导纳率
    etaH     = sigmaH + 1j*np.outer(omega, epsilonH)     # 水平导纳率， 形状为 (nFreq, nLayer)
    etaV     = sigmaV + 1j*np.outer(omega, epsilonV)     # 垂直导纳率， 形状为 (nFreq, nLayer)
    zetaH    = 1j*np.outer(omega,muH)                   # 水平阻抗率， 形状为 (nFreq, nLayer)
    zetaV    = 1j*np.outer(omega,muV)                   # 垂直阻抗率， 形状为 (nFreq, nLayer)
    #计算发射源到接收点的距离.
    nSrc = src.shape[1] # 发射源的个数
    nRec = rec.shape[1] # 接收点的个数
    # 发射源和测点之间的水平距离 off,r, [m]                  #水平距离， 形状为 (nSrc*nRec, )
    # 发射源和测点之间的和水平角度(x轴逆时针) angle,[rad]      #水平角度， 形状为 (nSrc*nRec, )
    off, angle = get_off_angle(src, rec, nSrc, nRec)
    nOff = off.shape[0] # 水平距离的个数
    ang_fact = angle_factor(angle, ab, msrc, mrec)

    # 【修订D】全空间短路（对齐 empymod fem() 的 isfullspace 早退）:
    # 所有层物性完全一致（单层是特例）=> 无界面 => 二次场恒零:
    # 直接返回零, 跳过 DLF 矩阵构建与 Hankel 卷积——把"单层无反射"这个
    # 数学事实显式编码为控制流, 而不是依赖 kernel 在退化输入下"碰巧算对"
    # (退化路径曾产生 NaN). 注意: xdirect=False 时需要波数域直达场, 不短路;
    # ab=36/63 (垂直磁偶极子无垂直电场) 与 empymod 同款一并早退.
    uniformModel = all(np.all(v == v[0]) for v in (sigmaH, sigmaV, epermH, epermV, mpermH, mpermV))
    if ab in [36, 63] or (xdirect is not False and uniformModel):
        if signal is None:
            return np.zeros((nFreq, nOff), dtype=np.complex128)
        return np.zeros((np.atleast_1d(freqTime).size, nOff), dtype=np.float64)

    kappa, off_dlf = get_dlf_points_(dlf_hankel, off)         # 滞后卷积所需的水平波数 kappa, 和滞后卷积扩展的水平距离 off_dlf
    dlf_j0 = fast_hankel_transform_matrix(dlf_hankel, off_dlf, kappa, 'j0')
    dlf_j1 = fast_hankel_transform_matrix(dlf_hankel, off_dlf, kappa, 'j1')
    #获取汉克尔积分的积分核,预分配空间
    # if off.size == 1 and np.ndim(kappa) == 2:
    #     PJ0 = np.zeros((freq.size, kappa.shape[0], kappa.shape[1]),dtype=etaH.dtype)
    #     PJ1 = np.zeros((freq.size, kappa.shape[0], kappa.shape[1]),dtype=etaH.dtype)
    # else:
    #     PJ0 = np.zeros((freq.size, off.size, kappa.size), dtype=etaH.dtype)
    #     PJ1 = np.zeros((freq.size, off.size, kappa.size), dtype=etaH.dtype)
    kappa   = np.atleast_2d(kappa) # 这里kappa被展开成了1*NLambda了, 只对应一列nOff,需要后续插值出nOff

    J0, J1, J0b    = wavenumber(zSrc, zRec, idSrc, idRec, depth, etaH, etaV, zetaH, zetaV, kappa, ab, xdirect, msrc, mrec)
    # 调试代码
    if PRINT_TEST_INFO:
        singal = empymod.kernel.wavenumber(zSrc, zRec, idSrc, idRec, depth, etaH, etaV, zetaH, zetaV, kappa, ab, True, msrc, mrec)
        J0_, J1_, J0b_ = singal
        if (J0 is not None) and not np.allclose(J0, J0_, rtol=1e-10):
            print(f"ab={ab}, J0和empymod不一样")
        if (J1 is not None) and not np.allclose(J1, J1_, rtol=1e-10):
            print(f"ab={ab}, J1和empymod不一样")
            print(f"    J1:{J1[0,0,0]}")
            print(f"    J1_:{J1_[0,0,0]}")
        if (J0b is not None) and not np.allclose(J0b, J0b_, rtol=1e-10):
            print(f"ab={ab}, J0b和empymod不一样")
        # J0, J1, J0b = J0_, J1_, J0b_

    #这个方法似乎更加准一点点？
    if enableMatrix:
        #汉克尔积分和角度因子处理
        zero_base = np.zeros((nFreq, nOff), dtype=np.complex128)
        interpMatrix = interpHighOrderMatrix(np.log(off), np.log(off_dlf), order=4)
        J0_dlf  = lagged_convMatrix(dlf_j0, interpMatrix, J0,  off_dlf) if J0  is not None else zero_base.copy()
        J0b_dlf = lagged_convMatrix(dlf_j0, interpMatrix, J0b, off_dlf) if J0b is not None else zero_base.copy()
        J1_dlf  = lagged_convMatrix(dlf_j1, interpMatrix, J1,  off_dlf) if J1  is not None else zero_base.copy()
        EMField = gather_PJ((J0_dlf,J1_dlf, J0b_dlf), ang_fact, off, ab)
    else:
        EMField = np.zeros((nFreq, nOff), dtype=np.complex128)
        J0 = np.zeros_like(J1) if J0 is None else J0
        J1 = np.zeros_like(J0) if J1 is None else J1
        J0b = np.zeros_like(J0) if J0b is None else J0b
        for idF in range(nFreq):
            PJ_F = tuple([J0[idF], J1[idF], J0b[idF]])
            EMField[idF] = dlf_lagged(PJ_F, dlf_hankel, off_dlf[::-1], off, ang_fact, ab)

    #如果计算的不是频率域响应, 需要转换成时间域
    if signal is not None:#需要做时频变换
        # EMField = tem(EMField, 2*np.pi*freq, timesExtend, freqTime, signal, dlf_Fourier = dlf_Fourier,kind=kind)
        outField, transFormMatrix, transFormFunc = tem_matrixFormFunc(EMField, 2*np.pi*freq, timesExtend, freqTime, signal, dlf_Fourier = dlf_Fourier,kind=kind)
        EMField = outField
    return EMField

def appliedWaveform(signalLM, times_LM, ampFctLM, signalHM=None,times_HM=None, ampFctHM=None,  dlf_Fourier = empymod.filters.Fourier().key_81_2009, ):
    """
    当signal输入是一个dict时，说明输入是全波形信号，
    除了进行时频转换之外，还需要应用时间域卷积实现从step-off到full-waveform的转换,
    考虑到有时候时间域响应可能有多个波形，
    signalDict = {'signal_lm':signalLM, 'signal_hm':signalHM}
    signal_idx = {'nodes': nodes, 'amplitudes': amplitudes, 'signal': signal, 'nquad': nquad}
    参数:
    nodes:      波形时刻, 记录了本波形的波形时刻, 单位为s, nodes<0, 0时刻完全关断;
    amplitudes: 波形的幅值, 记录了本波形的波形幅值, 单位为A;
    signal:     需要与波形进行卷积的信号的类型), 0: Impulse, 1: Step-on, -1: Step-off
    nquad:      波形的分段数
    """
    times_start =None
    for sig in [signalLM, ]:
        if sig is None:
            continue
        nodes_LM   = sig['nodes']
        signal_LM  = sig['signal']
        nquad_LM   = sig.get('nquad', 3) # 默认为3分段,别的三个参数都必须要有吧
        timesADLM  = utils_dlfFWD.adjust_fwRespTimes(dlf_Fourier.base, times_LM, FW_tdem_times_min=times_start, ratio=0.5)
        nodesADLM  = utils_dlfFWD.adjust_waveformTimes(nodes_LM, times_LM)
        timesReqLM = utils_dlfFWD.get_time(timesADLM, nodesADLM, FW_tdem_times_min=times_start)

    if signalHM is None:#只有一个波形,那么似乎可以直接快速返回了，不用拼接之类的了
        amplt_LM = ampFctLM(nodesADLM)# 修正后的时刻的幅值
        covMatLM = utils_dlfFWD.waveform_to_convolution_matrix3(timesReqLM, timesADLM, nodesADLM, amplt_LM, 3)
        interpMatrix_LM = utils_dlfFWD.interpHighOrderMatrix(np.log(times_LM), np.log(timesADLM), order=5)
        signalLM_empy={"nodes":nodesADLM,"amplitudes": ampFctLM(nodesADLM),"signal": signal_LM,"nquad": nquad_LM}
        outLM = interpMatrix_LM@covMatLM
        return outLM, None, timesReqLM, signalLM_empy, None

    for sig in [signalHM, ]:
        if sig is None:
            continue
        nodes_HM   = sig['nodes']
        signal_HM  = sig['signal']
        nquad_HM   = sig.get('nquad', 3) # 默认为3分段,别的三个参数都必须要有吧
        if signalLM is not None:            
            # 找到 times_HM 最小值，在 timesADLM 中的位置, 调整 times_HM 的最小值, 以便与 timesADLM 对齐
            # 若 times_HM.min() 与 timesADLM 中某点几乎重合，直接取该重合点，避免浮点误差导致跳点
            # times_min_indice = np.where(times_HM.min() > timesADLM)[0][-1]
            hm_min = times_HM.min()
            idx = np.searchsorted(timesADLM, hm_min)
            if idx < len(timesADLM) and np.isclose(timesADLM[idx], hm_min):
                times_min_indice = idx
            elif idx > 0 and np.isclose(timesADLM[idx - 1], hm_min):
                times_min_indice = idx - 1
            else:
                times_min_indice = max(0, idx - 1)
            minT_adjusted = timesADLM[times_min_indice]
        timesADHM  = utils_dlfFWD.adjust_fwRespTimes(dlf_Fourier.base, times_HM, FW_tdem_times_min=minT_adjusted, ratio=0.5)
        nodesADHM  = utils_dlfFWD.adjust_waveformTimes(nodes_HM, times_HM)
        timesReqHM = utils_dlfFWD.get_time(timesADHM, nodesADHM, FW_tdem_times_min=minT_adjusted)

    #连接LM和HM,按照前面的生成方法，LM中有一个点的坐标和HM[0]的坐标重合，把他们连接起来
    # 利用有序数组特性，先用 searchsorted 定位，再用 isclose 消除浮点精度误差
    idx = np.searchsorted(timesReqLM, timesReqHM[0])
    if idx < len(timesReqLM) and np.isclose(timesReqLM[idx], timesReqHM[0]):
        timesReqHM_st_indice = idx
    elif idx > 0 and np.isclose(timesReqLM[idx - 1], timesReqHM[0]):
        timesReqHM_st_indice = idx - 1
    else:
        timesReqHM_st_indice = idx
    timesReq = np.concatenate((timesReqLM[:timesReqHM_st_indice], timesReqHM))

    #获取LM和HM的waveform
    amplt_HM = ampFctHM(nodesADHM)# 修正后的时刻的幅值
    amplt_LM = ampFctLM(nodesADLM)# 修正后的时刻的幅值

    #从lm,hm的全部阶跃时刻提取出lm,hm分别需要的阶跃时刻
    lm_extract = np.eye(len(timesReqLM), len(timesReq))
    hm_extract = np.eye(len(timesReqHM), len(timesReq), k=len(timesReq)-len(timesReqHM))
    
    #从阶跃响应时间域卷积到调整后的全波形响应时刻(滤波系数间隔的)
    covMatLM = utils_dlfFWD.waveform_to_convolution_matrix3(timesReqLM, timesADLM, nodesADLM, amplt_LM, 3)
    covMatHM = utils_dlfFWD.waveform_to_convolution_matrix3(timesReqHM, timesADHM, nodesADHM, amplt_HM, 3)

    #从滤波系数间隔插值到需要到任意时刻的全波形响应时刻
    interpMatrix_HM = utils_dlfFWD.interpHighOrderMatrix(np.log(times_HM), np.log(timesADHM), order=5)
    interpMatrix_LM = utils_dlfFWD.interpHighOrderMatrix(np.log(times_LM), np.log(timesADLM), order=5)

    # 获取LM,HM的全波形响应计算矩阵
    outLM = interpMatrix_LM @ covMatLM @ lm_extract
    outHM = interpMatrix_HM @ covMatHM @ hm_extract

    #最后修正一个signal 用来测试：
    signalLM_empy={"nodes":nodesADLM,"amplitudes": ampFctLM(nodesADLM),"signal": signal_LM,"nquad": nquad_LM}
    signalHM_empy={"nodes":nodesADHM,"amplitudes": ampFctHM(nodesADHM),"signal": signal_HM,"nquad": nquad_HM}

    return outLM, outHM, timesReq, signalLM_empy, signalHM_empy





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
    freq = np.logspace(1, 10, 101)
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
            t1 = time.time()
            EMme = GreenLayered(src, rec, depth, freq, sigmaH, sigmaV, epermH, epermV, mpermH, mpermV, ab, xdirect=None,signal=None, enableMatrix=True)
            t2 = time.time()
            EMpy = empymod.dipole(src, rec, depth, res, freqtime=freq, ab=ab, verb=0, epermH=epermH, epermV=epermV, mpermH=mpermH, mpermV=mpermV,xdirect=None,ht='dlf',htarg={"dlf":empymod.filters.Hankel().key_101_2009,"pts_per_dec":-1})
            # EMpy = empymod.bipole(src=[0,0,randSrcZ, 90, 0], rec=[[15, 20], [15, -2000], -50, 0, 90], depth=depth, res=res, freqtime=freq, signal=None, xdirect=None, aniso=np.ones_like(res), epermH=epermH, epermV=epermV, mpermH=mpermH, mpermV=mpermV, msrc=False, mrec=True, strength=1.0, verb=0)
            t3 = time.time()
            TotalTimeMe += t2-t1
            TotalTimePy += t3-t2
            boolA = np.allclose(EMpy, EMme, rtol=1e-8)
            if not boolA:
                print(f"ab:{ab:2d}:EMpy==EMme:{np.allclose(EMpy, EMme, rtol=1e-6)}, zSrc:{src[2]}, zRec:{rec[2]}")
                print(f"    {EMpy.flatten()[0]},  {EMme.flatten()[0]}")
                print(f"    {EMpy.flatten()[-1]},  {EMme.flatten()[-1]}")
        print(f"第{idx}轮测试结束...,我的实现耗时{TotalTimeMe},empymod耗时{TotalTimePy}")
    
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
            EMme = GreenLayered(src, rec, depth, FreqTimes, sigmaH, sigmaV, epermH, epermV, mpermH, mpermV, ab,xdirect=None, signal=signal, kind='sin', enableMatrix=True)
            t2 = time.time()
            # EMpy = empymod.dipole(src, rec, depth, res, freqtime=FreqTimes, ab=ab, verb=0, epermH=epermH, epermV=epermV, mpermH=mpermH, mpermV=mpermV, xdirect=None, signal=signal, ht='dlf',htarg={"dlf":empymod.filters.Hankel().key_101_2009,"pts_per_dec":-1}, ft='dlf', ftarg={"dlf":empymod.filters.Fourier().key_81_2009,"pts_per_dec":-1})
            
            EMpy = empymod.bipole(src=[0,0,randSrcZ, 90, 0], rec=[[15, 20], [15, -2000], -50, 0, 90],depth=depth, res=res, freqtime=FreqTimes, signal=signal, aniso=np.ones_like(res), epermH=epermH, epermV=epermV, mpermH=mpermH, mpermV=mpermV, msrc=False, mrec=True, strength=1.0,verb=0, ft='dlf', ftarg={"dlf":empymod.filters.Fourier().key_81_2009,"pts_per_dec":-1})
            t3 = time.time()
            TotalTimeMe += t2-t1
            TotalTimePy += t3-t2
            boolA = np.allclose( EMme,EMpy, rtol=1e-8)
            if not boolA:
                print(f"ab:{ab:2d}:EMpy==EMme:{np.allclose(EMpy, EMme, rtol=1e-6)}, zSrc:{src[2]}, zRec:{rec[2]}")
                print(f"    {EMpy[0,0]},  {EMme[0,0]}")
                for idy in range(EMpy.shape[0]):
                    print(f"    {EMpy[idy,0]},  {EMme[idy,0]}")
            print(f"    {EMpy[0,0]},  {EMme[0,0]}")
            print(f"    {EMpy[-1,0]},  {EMme[-1,0]}")
        print(f"第{idx}轮测试结束...,我的实现耗时{TotalTimeMe},empymod耗时{TotalTimePy}")
    print(f"测试结束")

    # plt.loglog(FreqTimes, np.abs(EMpy[:,0]), 'ks-',label="empymod.real")
    # plt.loglog(FreqTimes, np.abs(EMme[:,0]), 'rx-',label="me.real")
    # plt.legend()
    # plt.show()

    
    def lmAmpFct(waveTimes):
        return  utils_dlfFWD.get_waveform_of_triangle(waveTimes, -0.4e-3, -0.4e-3 + 0.23e-3, -1e-10, 110.0)
    def hmAmpFct(waveTimes):
        return  utils_dlfFWD.get_waveform_of_trapezoid(waveTimes, [-2.35e-3, -2.35e-3 + 1.21e-3], [-2.35e-3 + 1.32e-3, -1e-10], 440.0)

    signalLM={
        "nodes":  np.linspace(-0.4e-3, 0, 1001),
        "amplitudes": lmAmpFct(np.linspace(-0.4e-3, 0, 1001)),
        "signal": 0,
        "nquad": 3}
    signalHM={
        "nodes":  np.linspace(-2.35e-3, 0, 1001), #波形采样时间
        "amplitudes": hmAmpFct(np.linspace(-2.35e-3, 0, 1001)), #波形幅值
        "signal": 0, #计算什么时间域响应, 0: Impulse, 1: step-on, -1: step-off
        "nquad": 3,#积分点数(目前没啥意义)
        }
    timesLM = np.logspace(-5, -3, 41)
    timesHM = np.logspace(-4, -2, 41)
    covMatLM, convMatHM, stepTimes, signalLM, signalHM = appliedWaveform(signalLM, timesLM, lmAmpFct, signalHM, timesHM, hmAmpFct, dlf_Fourier = empymod.filters.Fourier().key_81_2009)


    dxStepTimes = np.log(stepTimes)[1:]-np.log(stepTimes)[:-1]
    print(f"stepTimes: {stepTimes.shape},dx.min:{dxStepTimes.min()}, dx.max:{dxStepTimes.max()}")
    print(f"covMatLM: {covMatLM.shape}, convMatHM: {convMatHM.shape}")

    FreqTimes = stepTimes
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
            EMme = GreenLayered(src, rec, depth, FreqTimes, sigmaH, sigmaV, epermH, epermV, mpermH, mpermV, ab,xdirect=None, signal=signal, kind='sin', enableMatrix=True)
            t2 = time.time()
            EMmeLM = covMatLM@EMme
            EMmeHM = convMatHM@EMme

            # EMpy = empymod.dipole(src, rec, depth, res, freqtime=FreqTimes, ab=ab, verb=0, epermH=epermH, epermV=epermV, mpermH=mpermH, mpermV=mpermV, xdirect=None, signal=signal, ht='dlf',htarg={"dlf":empymod.filters.Hankel().key_101_2009,"pts_per_dec":-1}, ft='dlf', ftarg={"dlf":empymod.filters.Fourier().key_81_2009,"pts_per_dec":-1})
            EMpyLM = empymod.bipole(src=[0,0,randSrcZ, 90, 0], rec=[[15, 20], [15, -2000], -50, 0, 90],depth=depth, res=res, freqtime=timesLM, signal=signalLM, aniso=np.ones_like(res), epermH=epermH, epermV=epermV, mpermH=mpermH, mpermV=mpermV, msrc=False, mrec=True, strength=1.0,verb=0, ft='dlf', ftarg={"dlf":empymod.filters.Fourier().key_81_2009,"pts_per_dec":-1})

            EMpyHM = empymod.bipole(src=[0,0,randSrcZ, 90, 0], rec=[[15, 20], [15, -2000], -50, 0, 90],depth=depth, res=res, freqtime=timesHM, signal=signalHM, aniso=np.ones_like(res), epermH=epermH, epermV=epermV, mpermH=mpermH, mpermV=mpermV, msrc=False, mrec=True, strength=1.0,verb=0, ft='dlf', ftarg={"dlf":empymod.filters.Fourier().key_81_2009,"pts_per_dec":-1})

            t3 = time.time()
            TotalTimeMe += t2-t1
            TotalTimePy += t3-t2
            boolB = np.allclose(EMmeLM,EMpyLM, rtol=1e-6)
            boolC = np.allclose(EMmeHM,EMpyHM, rtol=1e-6)
            if not boolB:
                print(f"第{idx}轮ab={ab},测试失败...,我的实现结果不一致")
                print(f"    EMmeLM: {EMpyLM[0,0]}, EMpyLM: {EMmeLM[0,0]}")
            if not boolC:
                print(f"第{idx}轮ab={ab},测试失败...,我的实现结果不一致")
                print(f"    EMmeHM: {EMpyHM[0,0]}, EMpyHM: {EMmeHM[0,0]}")
        print(f"第{idx}轮测试结束...,我的实现耗时{TotalTimeMe},empymod耗时{TotalTimePy}")
    print(f"测试结束")


    plt.loglog(timesLM, np.abs(EMpyLM[:,0]),'ks-', label="pyLM")
    plt.loglog(timesHM, np.abs(EMpyHM[:,0]),'ks-', label="pyHM")

    plt.loglog(timesLM, np.abs(EMmeLM[:,0]),'rx--', label="meLM")
    plt.loglog(timesHM, np.abs(EMmeHM[:,0]),'rx--', label="meHM")
    plt.legend()
    plt.show()