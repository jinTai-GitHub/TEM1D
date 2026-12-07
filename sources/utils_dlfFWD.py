# -*- coding: utf-8 -*-
"""
Created on Wed Nov  9 17:03:36 2022
实验1: 说明全波形响应和其他响应的区别。
以及错把全波形响应当作阶跃响应提取频谱的后果

"""
import pandas as pd
import numpy as np
import os,sys
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(project_root)
from scipy.interpolate import InterpolatedUnivariateSpline as iuSpline # 一维样条插值
from scipy.special import roots_legendre
import empymod
import matplotlib.pyplot as plt
import matplotlib as mpl
import scienceplots

plt.rc('font', family='Times New Roman')
# plt.rcParams['font.family'] = 'Microsoft YaHei' # 选择一个支持中文的字体
# plt.rcParams['font.family'] = ['SimHei']  # 使用黑体
plt.rcParams['axes.unicode_minus'] = False#支持负数显示
# from mplfonts import use_font
# use_font('Noto Serif CJK SC')
plt.rcParams['axes.unicode_minus'] = False
mpl.rcParams['mathtext.fontset'] = 'cm' # 使用 Computer Modern 字体集
mpl.rcParams['mathtext.rm'] = 'Times New Roman' # 正常字体
mpl.rcParams['mathtext.it'] = 'Times New Roman:italic' # 斜体
mpl.rcParams['mathtext.bf'] = 'Times New Roman:bold' # 粗体
mpl.rcParams['mathtext.sf'] = 'Times New Roman'  # 数学符号


def fastAdjustXaxis(dlf, fwRespTimes, current_times, FW_tdem_times_min=None, ratio=0.5, ):
    """
    根据给定的数字滤波器, 全波形响应时间, 全波形电流时间;
    调整他们的时间/频率轴 
    1. 调整全波形响应时间
    2. 调整全波形电流时间
    3. 获取阶跃响应时间
    4. 获取滞后卷积的频率点,和滞后卷积后的时间点
    """
    adjusted_fwRespTimes = adjust_fwRespTimes(dlf.base, fwRespTimes, FW_tdem_times_min=FW_tdem_times_min, ratio=ratio)
    adjusted_waveformTimes = adjust_waveformTimes(current_times, fwRespTimes)
    required_stepTimes = get_time(adjusted_fwRespTimes, adjusted_waveformTimes, FW_tdem_times_min=FW_tdem_times_min)
    frequency_needed, stepTimes_extended = get_freqs_lagged_convolution(dlf, required_stepTimes)
    return adjusted_fwRespTimes, adjusted_waveformTimes, required_stepTimes, stepTimes_extended, frequency_needed

def adjust_fwRespTimes(dlf_base, FW_times, ratio=1.0, FW_tdem_times_min=None):
    """
    根据滤波系数调整全波形响应的时间点。
    使得全波形响应的时间间隔和滤波系数的时间间隔一致,或者成倍数

    Parameters
    ----------
    dlf : TYPE
        DESCRIPTION.
    FW_times : TYPE
        DESCRIPTION.
    ratio : TYPE, optional
    Returns
    -------
    None.
    """
    #找到波形的最小时间，并延长一点。使得新序列的间隔与原序列的间隔一致
    if (FW_tdem_times_min is None) or (FW_tdem_times_min > np.min(FW_times)):
        FW_tdem_times_min = np.min(FW_times)

    FW_tdem_times_max = np.max(FW_times)
    FW_tdem_times_eta = np.log(dlf_base[1]/dlf_base[0])
    FW_tdem_times_eta *=ratio
    FW_tdem_times_len = int(np.ceil(np.log(FW_tdem_times_max/FW_tdem_times_min)/FW_tdem_times_eta)) +1 
    FW_tdem_times = FW_tdem_times_min*np.exp(np.arange(FW_tdem_times_len)*FW_tdem_times_eta)
    return FW_tdem_times

def get_time(fwResp_time, waveform_times, FW_tdem_times_min= None):
    """Additional time for ramp.
    获得计算全波形响应所需要的阶跃响应的时间。
    需要注意到, 一般来说我们令波形完全下降到0为原点。
    故 tmin 一般就等于全波形响应的 fwResp_time.min()
    而 tmax 则是 fwResp_time.max() - waveform_times.min()。
    想要使得 stepTimes 间隔与 fwResp_time 间隔一致，则 tmax = fwResp_time.max() - waveform_times.min()。
    简单来说, 要让waveform_times.min()

    Parameters
    ----------
    time : ndarray
        Desired times

    waveform_times : ndarray
        Waveform times

    Returns
    -------
    time_req : ndarray
        Required times
    """
    tmin = np.log10(max(fwResp_time.min()-waveform_times.max(), 1e-10))
    tmax = np.log10(fwResp_time.max()-waveform_times.min()) # 
    # time_req_add2pt = np.logspace(tmin, tmax, fwResp_time.size+2)

    #找到波形的最小时间，并延长一点。使得新序列的间隔与原序列的间隔一致
    if (FW_tdem_times_min is None) or (FW_tdem_times_min > waveform_times.min()):
        logTmin = np.log(max(fwResp_time.min()-waveform_times.max(), 1e-10))
    else:
        # 若已经有输入的 fwResp_time_min, 则直接使用 # 这个是用来对齐多波形的
        logTmin = np.log(FW_tdem_times_min)

    logTmax = np.log(fwResp_time.max()-waveform_times.min()) #
    logDelta = np.log(fwResp_time[1]/fwResp_time[0])
    nPt = int(np.ceil((logTmax-logTmin)/logDelta))+1
    time_req = np.exp(logTmin)*np.exp(np.arange(nPt)*logDelta)

    return time_req

def adjust_waveformTimes(waveform_times, full_waveform_response_times, maxPts=3001):
    """Adjust waveform times for interpolation.
    根据波形的时间以及需要的全波形响应的时间。
    调整波形的时间

    Parameters
    ----------
    waveform_times : ndarray
        Waveform times

    r_time : ndarray
        Waveform times

    Returns
    -------
    """
    #找到波形的最小时间，并延长一点。使得 (FW_tdem_times_max-waveform_times_min) = FW_tdem_times_max* (FW_tdem_times_eta**k)
    waveform_times_min = waveform_times[0]
    waveform_times_min_extend = waveform_times_min
    FW_tdem_times_eta = np.log(full_waveform_response_times[1]/full_waveform_response_times[0])
    k=0
    while True:
        k += 1
        waveform_times_min_extend = full_waveform_response_times[-1]*(1-np.exp(FW_tdem_times_eta)**k)
        if waveform_times_min_extend < waveform_times_min:
            break
    waveform_times_min_extend = full_waveform_response_times[-1]*(1-np.exp(FW_tdem_times_eta)**(k+0))
    
    #找到观测响应的最大最小间隔, 波形电流的时间间隔应该和它相关
    Delta_t_fw_min = full_waveform_response_times[1]-full_waveform_response_times[0]
    Delta_t_fw_max = full_waveform_response_times[-1]-full_waveform_response_times[-2]
    Npt_waveform_times = int(np.ceil((-waveform_times_min_extend)/(2*Delta_t_fw_min))+1)
    Npt_waveform_times = min(Npt_waveform_times, 3001) # 最多5001个点,太多了主要是算积分矩阵慢了
    # 如果电流最小间隔太小，早期全波形数据无法准确还原，阶跃不怎么受这个影响，所以可以参考 Npt_waveform_times，若
    adjusted_waveformTimes = np.linspace(waveform_times_min_extend, 0, Npt_waveform_times) 
    return adjusted_waveformTimes

def get_freqs_lagged_convolution(dlf, stepTimes):
    """
    获取滞后卷积的频率点
    参数：
    -------
    dlf: 滞后卷积的参数
    stepTimes: 阶跃响应的时间点
    返回：
    -------
    freqs_lagged_convolution: 滞后卷积的频率点


    进行频域响应到阶跃响应的分析
    f(r) = sum_i^N f(bi/r)hi/r
    bi = exp(a*i), i= -(N-1)/2,...,(N-1)/2
    l = (N-1)/2, i= -l,-l+1,...,0,1,...,l
    a 是常数步长
    dlf.factor  = exp(a)
    dlf.base = bi
    dlf.cos = hi
    dlf.sin = hi
    r_arr: 阶跃响应的时间点
    """
    a =np.squeeze(np.log(dlf.factor))
    r_arr = stepTimes
    # N = len(dlf.base)
    # l = (N-1)/2
    # bi_arr = np.exp(np.arange(-l, l+1)*a)
    bi_arr = dlf.base
    # print(f"is bi_arr e.q. dlf.base:{np.allclose(bi_arr, dlf.base)}")
    bi_r_min = bi_arr.min()/r_arr.max()
    bi_r_max = bi_arr.max()/r_arr.min()
    # block_counts = int(np.ceil(np.log(bi_r_max/bi_r_min)/a)) +1 # 最小到最大有多少个区间 (会导致需要计算的step响应比原有的多，然后插值)
    block_counts = np.log(bi_r_max/bi_r_min)/a
    if np.isclose(block_counts, np.round(block_counts)):
        block_counts = int(np.round(block_counts))
    else:
        block_counts = int(np.ceil(block_counts)) + 1
    # 计算bi/r的值，延长在尾部，所以，bi_r_max = bi_arr.max()/r_arr_new.min() = exp(l*a + r_arr.len*a)/r_arr_new.min()
    # bi/r 的长度为 bi_r.len =  dlf.len + r_new.len -1
    omega_needed = bi_r_min*np.exp(np.arange(0, block_counts+1, 1)*a)

    #需要的时间点，间隔大概率不等于r,需要插值
    r_extended_len = len(omega_needed) - len(dlf.base) +1
    stepTimes_extended = np.exp(np.arange(r_extended_len-1, -1, -1)*a)
    stepTimes_extended = r_arr.max()/np.exp(np.arange(r_extended_len-1, -1, -1)*a)
    frequency_needed = omega_needed/2/np.pi

    # print(f"stepTimes_input_.min():{stepTimes.min()}, stepTimes_input_.max():{stepTimes.max()}")
    # print(f"stepTimes_extend.min():{stepTimes_extended.min()}, stepTimes_extend.max():{stepTimes_extended.max()}")
    # print(f"omega_needed.min():{omega_needed.min()}, omega_needed.max():{omega_needed.max()}")

    return frequency_needed, stepTimes_extended

#利用这个 dBdt_step_response_fdem 计算阶跃响应
def fdem_to_step_matrix(dlf, step_times, freqs_in, type='sin'):
    """
    构造卷积矩阵，使得 step_respOut = conv_matrix @ freqs_response
    参数:
        dlf: DLF对象
        step_times: 阶跃响应的时刻 (m,)
        freqs_in: 输入的频率 (n,)
        type: 'sin' or 'cos' or 'j0' or 'j1'
        dlf.len + step_times -1 = len(freqs_in)
    """
    dlf_length = len(dlf.base)
    step_length = len(step_times)
    freqs_length = len(freqs_in)
    matrix = np.zeros((step_length,  freqs_length))
    if (dlf_length + step_length -1) != freqs_length:
        print(f"dlf_length:{dlf_length}, step_length:{step_length}, freqs_length:{freqs_length}")
    assert dlf_length + step_length -1 == freqs_length, "dlf_length + step_times -1 != len(freqs_in)"
    start_col = freqs_length - dlf_length
    dlfUsed = np.r_[getattr(dlf, type)] # dlf.sin or dlf.cos
    for i in range(len(step_times)):
        matrix[i, start_col-i:start_col-i+dlf_length] = dlfUsed
    matrix_diag = np.diag(1/step_times)
    matrix = matrix_diag @ matrix
    return matrix *(2/np.pi) # 傅里叶变换对实信号可以变成sin,cos 在0~inf的积分，积分外面乘以 2/np.pi

def Hermite_coeffs(x, x0, x1):
    alpha_0 = (1+2*(x-x0)/(x1-x0))*((x-x1)/(x0-x1))**2
    alpha_1 = (1+2*(x-x1)/(x0-x1))*((x-x0)/(x1-x0))**2
    beta_0 = (x-x0)*((x-x1)/(x0-x1))**2
    beta_1 = (x-x1)*((x-x0)/(x1-x0))**2
    return alpha_0, alpha_1, beta_0, beta_1
def waveform_to_convolution_matrix3(times, times_wanted, wave_time, wave_amp, nquad=3):
    """
    将波形卷积转换为矩阵形式
    
    生成时间域卷积的矩阵： result = matrix @ input_times_response

    Parameters
    ----------
    times : ndarray 输入*阶跃响应*的时间
    times_wanted : ndarray 需要计算的时间
    wave_time : ndarray 波形的时间
    wave_amp : ndarray 波形的幅度

    method
    -------
    计算积分 f(t) = integral_-inf^inf  dIdt(x) * h(t-x) dx
    1. dIdt 为0, 则不需要计算, 由此, 可知，积分区间不是从 -inf 到 inf, 而是波形的时间
    2. dIdt 不为0, 则计算积分, 为此需要计算h(t-x), 即波形的时间与需要计算的时间的差值
    3. 若 t-x < 0, 因为瞬变电磁*阶跃响应*小于0时为0, 则 h(t-x) = 0, 
    4. 若 t-x > 0, 则 h(t-x) 为阶跃响应, 因为 h(t-x) 为离散的，所以需要插值。
    5. 但是智能用线性插值, 返回最终的卷积矩阵matrix, 可以实现 wanted_response = matrix @ input_step_times_response

    Returns
    -------
    convolution_matrix : ndarray
        卷积矩阵，形状为 (len(times_wanted), len(times))
    """
    
    # 创建对数时间插值的基础矩阵
    # 我们需要构建一个矩阵，使得对于任意响应 resp，有:
    # resp_wanted = convolution_matrix @ resp
    
    log_times = np.log10(times)
    log_times_wanted = np.log10(times_wanted)
    convolution_matrix = np.zeros((len(times_wanted), len(times)))
    # Wave time steps.
    dt = np.diff(wave_time)
    dI = np.diff(wave_amp)
    dIdt = dI / dt
    
    # Gauss-Legendre Quadrature
    g_x, g_w = roots_legendre(nquad)

    # Loop over wave segments.
    for i, cdIdt in enumerate(dIdt):
        if cdIdt == 0:
            continue

        # 区间 x_i, x_i+1
        ta = wave_time[i]
        tb = wave_time[i+1]
        #计算 int_ta^tb h(t-x) dx
        # 令 y = t - x, x = t - y, 则 dy = -dx,
        # int_ta^tb h(t-x) dx = -int_(t-tb)^(t-ta) h(y) dy
        # 转化为插值形求积公式
        # int_(t-tb)^(t-ta) h(y) dy = 

        # 计算当前波段对所有输出时间点的积分边界
        # y_lower = t - x_{i+1}, y_upper = t - x_i
        y_lower = times_wanted - wave_time[i+1]  # t - x_{i+1}
        y_upper = times_wanted - wave_time[i]    # t - x_i
        
        # 只考虑 y_upper > 0 的情况（积分上限为正）
        valid_mask = times_wanted > wave_time[i] 
        if not valid_mask.any():
            continue
        
        # 应用掩码
        y_lower_valid = y_lower[valid_mask]
        y_upper_valid = y_upper[valid_mask]
        output_indices = np.where(valid_mask)[0]
        
        # 修正下限：如果 y_lower < 0，设为 0
        y_lower_valid = np.maximum(y_lower_valid, 0.0)
        
        # 修正上限：不能超过响应函数的定义域
        y_upper_valid = np.minimum(y_upper_valid, times.max())
        
        # 确保下限 < 上限
        positive_integral_mask = y_lower_valid <= y_upper_valid
        if not positive_integral_mask.any():
            continue
        
        # 应用二次掩码
        y_lower_final = y_lower_valid[positive_integral_mask]
        y_upper_final = y_upper_valid[positive_integral_mask]
        final_output_indices = output_indices[positive_integral_mask]

        #给出每个积分区间的线性表达式, 采用Gauss-Legendre Quadrature
        #采用拉格朗日插值计算高斯勒让德积分需要的积分点的值 
        # int  int_dx @ g_w.T + int_origin @ ones_like(int_dx)
        int_origin = (y_lower_final+y_upper_final)/2.0
        half_widths = (y_upper_final-y_lower_final)/2.0
        interps = np.outer(half_widths, g_x) + int_origin[:, None] # shape: (len(times_wanted), nquad)
        log_interps_matrix = np.log10(interps)
        fact = -cdIdt * half_widths #负号来源是反转了积分区间
        # 预计算权重因子
        # cdIdt * half_width * g_w（高斯权重）
        weight_factors = np.outer(cdIdt * half_widths, g_w)

        # 对于每个输出时间点，我们需要将积分贡献分配到对应的输入时间点
        for j, (logt_row, f) in enumerate(zip(log_interps_matrix, fact)):
            # 获取当前输出时间点在 ind_a 中的实际索引
            output_idx = np.where(positive_integral_mask)[0]
            output_idx = final_output_indices[j]
            # 对每个高斯积分点
            # 线性插值获得响应值(将权重分配到矩阵对应的位置)
            for k, (logt, gw) in enumerate(zip(logt_row, g_w)):
                # 找到 logt 在 log_times 中的位置
                # 使用线性插值确定权重
                if logt <= log_times[0]:
                    # 在第一个点之前，使用第一个点
                    convolution_matrix[output_idx, 0] += f * gw
                elif logt >= log_times[-1]:
                    # 在最后一个点之后，使用最后一个点
                    convolution_matrix[output_idx, -1] += f * gw
                else:
                    # 在两个点之间，进行线性插值
                    idx = np.searchsorted(log_times, logt)
                    t_low = log_times[idx - 1]
                    t_high = log_times[idx]
                    
                    # 分配到相邻的两个点
                    # alpha = (logt - t_low) / (t_high - t_low)
                    # convolution_matrix[output_idx, idx - 1] += (1 - alpha) * f * gw
                    # convolution_matrix[output_idx, idx] += alpha * f * gw

                    # #两点三次插值
                    a0,a1,b0,b1 = Hermite_coeffs(logt, log_times[idx - 1], log_times[idx])
                    convolution_matrix[j, idx - 1] += f * gw * a0 
                    convolution_matrix[j, idx] += f * gw * a1
                    if idx == 1:
                        convolution_matrix[j, 0] += -f * gw * b0  /(log_times[1] - log_times[0])
                        convolution_matrix[j, 1] += f * gw * b0 /(log_times[1] - log_times[0])
                    else:
                        convolution_matrix[j, idx - 2] += -f * gw * b0  /(log_times[idx]- log_times[idx - 2])
                        convolution_matrix[j, idx] += f * gw * b0 /(log_times[idx]- log_times[idx - 2])

                    if idx == len(log_times) - 1:
                        convolution_matrix[j, -2] += -f * gw * b1 /(log_times[-1] - log_times[-2])
                        convolution_matrix[j, -1] += f * gw * b1 /(log_times[-1] - log_times[-2])
                    else:
                        convolution_matrix[j, idx - 1] += -f * gw * b1 /(log_times[idx + 1] - log_times[idx -1])
                        convolution_matrix[j, idx + 1] += f * gw * b1 /(log_times[idx + 1] - log_times[idx -1])
    return convolution_matrix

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

def get_waveform_of_trapezoid(times_wanted, waveform_trapezoid_ramp_on, waveform_trapezoid_ramp_off, waveform_trapezoid_amplitude=1.0):
    """
    计算梯形发射波形在指定时间点的波形值
    参数:
    times_wanted: 需要计算的时间点数组, 单位：秒
    waveform_trapezoid_ramp_on: 发射波形的上升沿时间, 单位：秒
    waveform_trapezoid_ramp_off: 发射波形的下降沿时间, 单位：秒
    waveform_trapezoid_amplitude: 发射波形的幅值, 单位: A

    返回:
    waveform: 波形值数组, 单位: A
    """
    t1, t2, t3, t4 = waveform_trapezoid_ramp_on[0], waveform_trapezoid_ramp_on[1], waveform_trapezoid_ramp_off[0], waveform_trapezoid_ramp_off[1]
    waveform = np.zeros_like(times_wanted)
    for i, t in enumerate(times_wanted):
        if t < t1:
            waveform[i] = 0.0
        elif t1 <= t < t2:
            waveform[i] = waveform_trapezoid_amplitude * (t - t1) / (t2 - t1)
        elif t2 <= t < t3:
            waveform[i] = waveform_trapezoid_amplitude
        elif t3 <= t < t4:
            waveform[i] = waveform_trapezoid_amplitude * (t4 - t) / (t4 - t3)
        else:
            waveform[i] = 0.0
    return waveform

def get_waveform_of_triangle(times_wanted, startTime, topTime, endTime, waveform_trapezoid_amplitude=1.0):
    """
    计算三角发射波形在指定时间点的波形值
    参数:
    times_wanted: 需要计算的时间点数组, 单位：秒
    startTime: 发射波形的起始时间, 单位：秒
    topTime: 发射波形的顶点时间, 单位：秒
    endTime: 发射波形的结束时间, 单位：秒
    """
    waveform = np.zeros_like(times_wanted)
    for i, t in enumerate(times_wanted):
        if startTime <= t < topTime:
            waveform[i] = waveform_trapezoid_amplitude * (t - startTime) / (topTime - startTime)
        elif topTime <= t < endTime:
            waveform[i] = waveform_trapezoid_amplitude * (endTime - t) / (endTime - topTime)
        else:
            waveform[i] = 0.0
    return waveform

def get_waveform_of_halfSin(times_wanted, startTime, endTime, waveform_trapezoid_amplitude=1.0):
    """
    计算半正弦发射波形在指定时间点的波形值
    参数:
    times_wanted: 需要计算的时间点数组, 单位：秒
    startTime: 发射波形的起始时间, 单位：秒
    endTime: 发射波形的结束时间, 单位：秒
    """
    waveform = np.zeros_like(times_wanted)
    condition = (startTime <= times_wanted) & (times_wanted < endTime)
    waveform =np.where(condition,
            waveform_trapezoid_amplitude * np.sin(np.pi * (times_wanted - startTime) / (endTime - startTime)),
            0.0)
    return waveform

def get_waveform_of_step_off(times_wanted, upTime, downTime, waveform_trapezoid_amplitude=1.0):
    """
    计算阶跃关断发射波形在指定时间点的波形值
    参数:
    times_wanted: 需要计算的时间点数组, 单位：秒
    upTime: 发射波形的上升时间, 单位：秒
    downTime: 发射波形的下降时间, 单位：秒
    waveform_trapezoid_amplitude: 发射波形的幅值, 单位: A
    返回:
    waveform: 波形值数组, 单位: A
    """
    condition = (times_wanted > upTime) & (times_wanted < downTime)
    waveform = np.where(condition, waveform_trapezoid_amplitude, 0)
    return waveform

def jacobi_loglog(lnx, jacobi):
    """
    计算双对数域的雅可比矩阵.
    其中 x=exp(lnx), lny=ln(y**2), y=jacobi @ x
    参数:
    lnx: 双对数域的x值
    jacobi: 雅可比矩阵
    返回:
    jacobi_loglog: lny对lnx的雅可比矩阵
    """
    #双对数域雅可比矩阵, y=ln(y**2), x = ln(x)
    x = np.exp(lnx)
    y = jacobi @ x
    lny = np.log(y**2)
    plny_py2 = np.diag(1.0/(y**2))
    py2_py = np.diag(2*y)
    py_px = jacobi
    px_plnx = np.diag(x)
    jacobi_pLny_pLnx = plny_py2 @ py2_py @ py_px @ px_plnx
    return jacobi_pLny_pLnx


if __name__ == '__main__':
    # 获取滤波系数
    dlf_key81_2009  = empymod.filters.Fourier().key_81_2009
    # 根据滤波系数的间隔调整全波形响应的时刻
    fwRespTimes = np.logspace(-6,-2, 81)
    adjusted_fwRespTimes = adjust_fwRespTimes(dlf_key81_2009.base, fwRespTimes, ratio=0.5)
    #全波形电流时间并调整，是得
    waveform_times = np.linspace(-2.35e-3, 0, 1001)
    adjusted_waveformTimes = adjust_waveformTimes(waveform_times, fwRespTimes)
    #计算需要的阶跃响应时刻
    required_stepTimes = get_time(adjusted_fwRespTimes, adjusted_waveformTimes)

    #调整需要的阶跃响应时刻, 并计算滞后卷积的频率点
    frequency_needed, stepTimes_extended = get_freqs_lagged_convolution(dlf_key81_2009, required_stepTimes)

    print(f"adjusted_fwRespTimes:{adjusted_fwRespTimes[0]}~{adjusted_fwRespTimes[-1]}, len:{len(adjusted_fwRespTimes)}, delta_log:{np.log(adjusted_fwRespTimes[1]/adjusted_fwRespTimes[0])}")
    print(f"required_stepTimes:{required_stepTimes[0]}~{required_stepTimes[-1]}, len:{len(required_stepTimes)}, delta_log:{np.log(required_stepTimes[1]/required_stepTimes[0])}")
    print(f"stepTimes_extended:{stepTimes_extended[0]}~{stepTimes_extended[-1]}, len:{len(stepTimes_extended)}, delta_log:{np.log(stepTimes_extended[1]/stepTimes_extended[0])}")
    print(f"frequency_needed:{frequency_needed[0]}~{frequency_needed[-1]}, len:{len(frequency_needed)}, delta_log:{np.log(frequency_needed[1]/frequency_needed[0])}")
    
    # 获取时频转换矩阵 frequency_needed=> stepTimes_extended
    dlfmatrix_sin = fdem_to_step_matrix(dlf_key81_2009, stepTimes_extended, frequency_needed, type='sin')
    dlfmatrix_cos = fdem_to_step_matrix(dlf_key81_2009, stepTimes_extended, frequency_needed, type='cos')

    #获取高阶线性插值矩阵 stepTimes_extended=> required_stepTimes
    interpMatrix = interpHighOrderMatrix(np.log(required_stepTimes), np.log(stepTimes_extended), order=5)

    #生成4种波形
    current_stepOff = get_waveform_of_step_off(adjusted_waveformTimes, -10e-3, -1e-10, 1.0)
    current_trapezoid = get_waveform_of_trapezoid(adjusted_waveformTimes, [-2e-3, -1.75e-3], [-0.25e-3, -1e-10], 1.0)
    current_triangle = get_waveform_of_triangle(adjusted_waveformTimes, -2e-3, -1e-3, -1e-10,  1.0)
    current_halfSin = get_waveform_of_halfSin(adjusted_waveformTimes, -2e-3, -1e-10, 1.0)
    


    #获取卷积矩阵 required_stepTimes=> adjusted_fwRespTimes
    covMat_stepOff   = waveform_to_convolution_matrix3(required_stepTimes, adjusted_fwRespTimes, adjusted_waveformTimes, current_stepOff, 3)
    covMat_trapezoid = waveform_to_convolution_matrix3(required_stepTimes, adjusted_fwRespTimes, adjusted_waveformTimes, current_trapezoid, 3)
    covMat_triangle = waveform_to_convolution_matrix3(required_stepTimes, adjusted_fwRespTimes, adjusted_waveformTimes, current_triangle, 3)
    covMat_halfSin  = waveform_to_convolution_matrix3(required_stepTimes, adjusted_fwRespTimes, adjusted_waveformTimes, current_halfSin, 3)


    #计算频谱
    # 系统参数
    coil_radius = 15  # 电偶极子半径, 单位：米
    coil_height = -30  # 电偶极子高度, 单位：米

    # 模型参数
    model_depth_empymod = np.r_[ 100, 200, 500]# 地层深度, 单位：米
    model_res = np.r_[ 100, 10, 100, 1000] # 地层电阻率, 单位：欧姆·米

    model_depth_addAir = np.r_[0, model_depth_empymod]  # 地层深度, 单位：米
    model_res_addAir = np.r_[1e20, model_res]  # 地层电阻率, 单位：欧姆·米
    current_strength = 1.0 # 电流强度, 单位：安培
    empymod_input={
            'src': [coil_radius, 0, coil_height, 90, 0], # 发射源：点偶极源，位于半径上
            'rec': [0, 0, coil_height, 0, 90], # 接收点，位于中心， Z方向
            'depth': model_depth_addAir,     # 深度模型
            'res': model_res_addAir,      # 提供的电阻率模型
            'freqtime': frequency_needed, # 需要计算的频率
            'strength': current_strength*2*np.pi*coil_radius, # 源强度，电流充满整个线圈，为电流强度乘以线圈长度，乘以匝数
            'epermH': np.zeros_like(model_res_addAir), # 相对介电常数
            'mrec': True, # 接收器是磁偶极子 (磁场 H)
        }
    empymod_input_air = empymod_input.copy()
    empymod_input_air['depth'] = np.r_[0]  # 全空气背景
    empymod_input_air['res'] = np.r_[1e20,1e20] # 全空气背景
    empymod_input_air['epermH'] = np.r_[0.0,0.0] # 全空气背景


    #计算一个背景阶跃响应，用作反演初始值
    H_spectra = empymod.model.bipole(signal=None, **empymod_input)
    H_spectra_air = empymod.model.bipole(signal=None, **empymod_input_air)
    
    H_spectra_sec = H_spectra-H_spectra_air

    B_spcetra_sec = H_spectra_sec* 4e-7*np.pi # 转成二次磁感应强度


    #雅可比矩阵(正演矩阵)
    jacobi_stepOff_real =  covMat_stepOff @ interpMatrix @ dlfmatrix_cos 
    jacobi_tropezoid_real =  covMat_trapezoid @ interpMatrix @ dlfmatrix_cos 
    jacobi_triangle_real =  covMat_triangle @ interpMatrix @ dlfmatrix_cos 
    jacobi_halfSin_real =  covMat_halfSin @ interpMatrix @ dlfmatrix_cos 

    jacobi_stepOff_imag = - covMat_stepOff @ interpMatrix @ dlfmatrix_sin 
    jacobi_tropezoid_imag = - covMat_trapezoid @ interpMatrix @ dlfmatrix_sin 
    jacobi_triangle_imag = - covMat_triangle @  interpMatrix @ dlfmatrix_sin 
    jacobi_halfSin_imag = - covMat_halfSin @ interpMatrix @ dlfmatrix_sin 

    fwResp_stepOff_real = jacobi_stepOff_real @ B_spcetra_sec.real
    fwResp_tropezoid_real = jacobi_tropezoid_real @ B_spcetra_sec.real
    fwResp_triangle_real = jacobi_triangle_real @ B_spcetra_sec.real
    fwResp_halfSin_real = jacobi_halfSin_real @ B_spcetra_sec.real

    fwResp_stepOff_imag = jacobi_stepOff_imag @ B_spcetra_sec.imag
    fwResp_tropezoid_imag = jacobi_tropezoid_imag @ B_spcetra_sec.imag
    fwResp_triangle_imag = jacobi_triangle_imag @ B_spcetra_sec.imag
    fwResp_halfSin_imag = jacobi_halfSin_imag @ B_spcetra_sec.imag


    #print 八个矩阵的条件数
    #绘制4种波形
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7, 3), dpi=300)
    
    def getDiff(time, resp):
        dResp = np.diff(resp)
        dTime = np.diff(time)
        time_mid = time[:-1] + dTime/2
        return time_mid, dResp/dTime

    import matplotlib.ticker as ticker
    with plt.style.context(['science','no-latex']):
        ax1.plot(adjusted_waveformTimes*1e3, current_stepOff, linestyle='-', color='k', label='step-off wave')
        ax1.plot(adjusted_waveformTimes*1e3, current_trapezoid, linestyle='--', label='trapezoid wave')
        ax1.plot(adjusted_waveformTimes*1e3, current_halfSin, linestyle='-.', label='half-sine wave')
        ax1.plot(adjusted_waveformTimes*1e3, current_triangle, linestyle=':', label='triangle wave')

        ax1.set_xlabel('Time (ms)', fontfamily='Times New Roman')
        ax1.set_ylabel('Current (A)', fontfamily='Times New Roman')
        ax1.set_xlim(adjusted_waveformTimes[0]*1e3, 0.1)
        # dtime, dFW_stepOff_real = getDiff(adjusted_fwRespTimes, fwResp_stepOff_imag)
        # dtime, dFW_tropezoid_real = getDiff(adjusted_fwRespTimes, fwResp_tropezoid_imag)
        # dtime, dFW_triangle_real = getDiff(adjusted_fwRespTimes, fwResp_triangle_imag)
        # dtime, dFW_halfSin_real = getDiff(adjusted_fwRespTimes, fwResp_halfSin_imag)

        # ax2.plot(dtime, 1e9*np.abs(dFW_stepOff_real),  linestyle='-', label='step off waveform')
        # ax2.plot(dtime, 1e9*np.abs(dFW_tropezoid_real),linestyle='--', label='trapezoid waveform')
        # ax2.plot(dtime, 1e9*np.abs(dFW_triangle_real), linestyle='-.', label='triangle waveform')
        # ax2.plot(dtime, 1e9*np.abs(dFW_halfSin_real),  linestyle=':', label='half-sine waveform')

        
        ax2.plot(adjusted_fwRespTimes, 1e9*np.abs(fwResp_stepOff_imag), linestyle='-', color='k', label='step off wave')
        ax2.plot(adjusted_fwRespTimes, 1e9*np.abs(fwResp_tropezoid_imag),linestyle='--', label='trapezoid wave')
        ax2.plot(adjusted_fwRespTimes, 1e9*np.abs(fwResp_halfSin_imag), linestyle='-.',   label='half-sine wave')
        ax2.plot(adjusted_fwRespTimes, 1e9*np.abs(fwResp_triangle_imag), linestyle=':', label='triangle wave')

        ax2.set_xlabel('Time (s)', fontfamily='Times New Roman')
        ax2.set_ylabel(r'dB$_z$/dt (nT/s)', fontfamily='Times New Roman')
        ax2.set_xscale('log')
        ax2.set_yscale('log')
        ax2.set_ylim(1e-4, 1e6)
        # ax2.legend()

        ax1.grid(True, color='gray', which='both', linestyle='--', linewidth=0.5, alpha=0.5)
        ax2.grid(True, color='gray', which='both', linestyle='--', linewidth=0.5, alpha=0.5)

        # 在图的下方10%单独绘制一个子图添加图例
        lines_labels = [ax.get_legend_handles_labels() for ax in [ax1]]
        lines, aggregated_labels = [sum(lol, []) for lol in zip(*lines_labels)]
        fig.legend(lines, aggregated_labels, 
                loc='lower left', bbox_to_anchor=(0.1, -0.05), ncol=4, frameon=False)
        
        fig.tight_layout()
        # fig.savefig('figure/paper_01.png', bbox_inches='tight', dpi=1200)
    plt.show()
