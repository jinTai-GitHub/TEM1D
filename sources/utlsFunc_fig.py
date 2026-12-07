import numpy as np
import pandas as pd
import os, sys
import utlsFunc_io
import utlsFunc_cmd
import matplotlib as mpl
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import matplotlib.collections as mcol
from matplotlib.legend_handler import HandlerLineCollection, HandlerTuple
from matplotlib.lines import Line2D
import matplotlib.ticker as ticker

plt.rc('font', family='Times New Roman')
# plt.rcParams['font.family'] = 'Microsoft YaHei' # 选择一个支持中文的字体
plt.rcParams['axes.unicode_minus'] = False#支持负数显示
# from mplfonts import use_font
# use_font('Noto Serif CJK SC')
plt.rcParams['axes.unicode_minus'] = False
mpl.rcParams['mathtext.fontset'] = 'cm' # 使用 Computer Modern 字体集
mpl.rcParams['mathtext.rm'] = 'Times New Roman' # 正常字体
mpl.rcParams['mathtext.it'] = 'Times New Roman:italic' # 斜体
mpl.rcParams['mathtext.bf'] = 'Times New Roman:bold' # 粗体
mpl.rcParams['mathtext.sf'] = 'Times New Roman'  # 数学符号
from scipy.ndimage import gaussian_filter, uniform_filter

def plotLine(inDataPdFrame, lineCountsDict, outFigure):
    LineColors = [
        '#1E90FF',  # DodgerBlue
        '#FF69B4',  # HotPink
        '#00FA9A',  # MediumSpringGreen
        '#FF8C00',  # DarkOrange
        '#8A2BE2',  # BlueViolet
        '#FFD700',  # Gold
        '#32CD32',  # LimeGreen
        '#DC143C',  # Crimson
        '#9370DB',  # MediumPurple
        '#FF4500',  # OrangeRed
        '#20B2AA',  # LightSeaGreen
        '#BA55D3',  # MediumOrchid
        '#FF1493'   # DeepPink
    ]
    # 绘制每个测线的点数数量
    fig, ax = plt.subplots(figsize=(4, 3), dpi=300)
    from matplotlib.ticker import ScalarFormatter
    with plt.style.context(['science', 'no-latex']):
        for lineKey in lineCountsDict.keys():
            line = inDataPdFrame[inDataPdFrame['Line']==int(lineKey)]
            ax.scatter(line['lon'], line['lat'], c=LineColors[int(lineKey)%len(LineColors)], 
                    s=1, label=f"Line {lineKey} ({lineCountsDict[lineKey]})")
            # ax.text(line['lon'].iloc[0], line['lat'].iloc[0], s=lineKey ,verticalalignment="bottom", horizontalalignment="left", fontsize=8)
        ax.set_xlabel("Longitude (°)")
        ax.set_ylabel("Latitude (°)")
        ax.grid(True, linestyle='--', alpha=0.2)
        # 设置轴刻度不使用科学计数法
        ax.get_yaxis().set_major_formatter(ScalarFormatter(useOffset=False))
        ax.get_xaxis().set_major_formatter(ScalarFormatter(useOffset=False))
        ax.legend(fontsize=6, title_fontsize=7, markerscale=2,loc='upper left',  bbox_to_anchor=(1, 1))
    plt.tight_layout()
    #创建文件夹
    if not os.path.exists(os.path.dirname(outFigure)):
        os.makedirs(os.path.dirname(outFigure))
    plt.savefig(outFigure, dpi=300, bbox_inches='tight', pad_inches=0.1)

def dataSmooth(terine, xCoord, thickness, datas):
    """
    对数据进行地形平滑
    terine: 地形高程数组 shape (n,)
    xCoord: 测线X坐标数组 shape (n,)
    thickness: 模型层厚数组 shape (m-1,), 最后一层为无限厚度，所以没有
    datas: 数据数组 shape (n, m)
    """
    # 将每层分成两层，厚度为原来的一半
    appedded_thickness = np.r_[thickness, thickness[-1]] #取最后一层厚度为倒数第二层
    half_thickness = appedded_thickness / 2.0
    # 拼接两个厚度数组
    new_thickness = np.empty((len(half_thickness)*2,))
    new_thickness[::2] = half_thickness
    new_thickness[1::2] = half_thickness
    #数据量也需要翻倍, Z方向上插值
    datas_doubleZ = np.empty((datas.shape[0], datas.shape[1]*2))
    datas_doubleZ[:,1::2] = datas
    datas_doubleZ[:,0] = datas[:,0] #第一列不变
    #插值平滑一下
    datas_doubleZ[:,2::2] = (datas[:,1:] + datas[:,:-1]) / 2.0

    #将数据变成 biggerGrid(n+1， m+1),提升绘图是准确性
    plt_x = np.zeros(datas_doubleZ.shape)
    plt_y = np.zeros(datas_doubleZ.shape)

    plt_y[:,0] = terine #从地形开始一层一层往下复制坐标
    for idThick in range(1, len(new_thickness)):
        plt_y[:,idThick] = plt_y[:,idThick-1] - new_thickness[idThick-1]

    big_gridx = np.zeros((plt_x.shape[0]+1, plt_x.shape[1]+1))
    big_gridy = np.zeros((plt_x.shape[0]+1, plt_x.shape[1]+1))
    big_gridx[0,: ] = xCoord[0]-0.5*(xCoord[1]-xCoord[0])
    big_gridx[-1,: ] = xCoord[-1]+0.5*(xCoord[-1]-xCoord[-2])
    for idPt in range(len(xCoord)-1):
        big_gridx[idPt+1,:] = xCoord[idPt]+0.5*(xCoord[idPt+1]-xCoord[idPt])
    big_gridy[1:-1, 0] = 0.5*terine[1:]+0.5*terine[:-1]
    big_gridy[0,    0] = terine[0] + 0.5*(terine[1]-terine[0])
    big_gridy[-1,   0] = terine[-1]- 0.5*(terine[-1]-terine[-2])
    for idDep in range(len(new_thickness)):
        big_gridy[:,idDep+1] = big_gridy[:,idDep] - new_thickness[idDep]

    return big_gridx, big_gridy, datas_doubleZ

def plotInvMod(params_dict):
    #读取并生成模型厚度
    layer_thicknesses=params_dict['model_layer_thicknesses']
    #拼接出数据中模型参数对应的列名
    mod_header = [f"Dep_{i+1}" for i in range(len(layer_thicknesses))]
    mod_header.append(f"Dep_{len(layer_thicknesses)}" )
    #读取反演结果文件夹中的全部_inv.csv文件，绘制反演模型图
    inDir = params_dict['fig_inv_file_dir_in']
    outDir = params_dict['fig_inv_file_dir_out']
    if not os.path.exists(outDir):
        os.makedirs(outDir)
    invResultFiles = [f for f in os.listdir(inDir) if f.endswith('_inv.csv')]
    print(f"找到反演结果文件数量:{len(invResultFiles)}")
    #读取csv表格数据
    lineDataFrames=[pd.read_csv(os.path.join(inDir, f)) for f in invResultFiles]
    #对每个文件对应的测线绘制反演的二维图
    distance_airplane_to_coils = params_dict.get('system_distance_airplane_to_coils', 36)  # 飞机到吊舱的距离，单位：米
    print(f"飞机到吊舱的距离:{distance_airplane_to_coils} 米")

    for i, lineDataFrame in enumerate(lineDataFrames):
        lineName = invResultFiles[i].replace('_inv.csv','')
        saveFigName = os.path.join(outDir, f"{lineName}_invMod.png")
        print(f"正在绘制测线:{lineName} 的反演模型图")
        #读取这个测线的数据
        xCoords = lineDataFrame['utmy'].values # 东坐标
        yCoords = lineDataFrame['utmx'].values # 北坐标
        galts = np.r_[lineDataFrame['galt'].values] # 飞机的GPS高度
        Ralts = np.r_[lineDataFrame['Ralt'].values] # 雷达高度计（飞机距离地面减去飞机与吊舱高度后得到的吊舱距离地面高度）
        zCoord_terrain = galts - Ralts - distance_airplane_to_coils #测线对应的地形高程
        rhosValues = lineDataFrame[mod_header].values # 电阻率值
        print(f"terine shape:{zCoord_terrain.shape}, rhos shape:{rhosValues.shape}, thickness shape:{layer_thicknesses.shape}")
        big_gridx, big_gridy, rhos_smooth = dataSmooth(zCoord_terrain, xCoords, layer_thicknesses, rhosValues)
        # 使用高斯滤波平滑矩阵
        smoothed_data_gaussian = gaussian_filter(rhos_smooth, sigma=2)
        #绘制反演模型图
        fig, ax = plt.subplots(figsize=(6, 1), dpi=300)
        clb=ax.pcolormesh(big_gridx, big_gridy, np.log10(smoothed_data_gaussian), cmap='jet', vmin=0, vmax=3.5)
        clb = fig.colorbar(clb,label=r"lg($\rho$) ($\Omega \cdot$m)")
        clb.set_ticks([0, 0.5, 1, 1.5, 2, 2.5, 3,3.5])
        ax.set_xlabel(r"Distance (m)")
        ax.set_ylabel("Depth (m)")      
        fig.savefig(saveFigName, dpi=600, bbox_inches='tight')

        #RMS
        fig, ax = plt.subplots(figsize=(6, 1), dpi=600)
        RMS_xArr = lineDataFrame['RMS'].values
        xArr = lineDataFrame['utmy'].values - 4370257.214662
        ax.plot(xArr, RMS_xArr)
        # ax.plot(lat, RMS, color='black')
        ax.set_xlabel(r"Distance (m)")
        ax.set_ylabel("RMS")
        ax.grid(True)
        ax.set_ylim([-0.5,3.5])
        ax.set_yticks(np.arange(0, 2.1, 1))
        ax.legend(bbox_to_anchor=(1, 1.4),frameon=False, ncol=6, fontsize='small')
        fig.savefig(os.path.join(outDir, f"{lineName}_RMS.png"), dpi=600, bbox_inches='tight')
        #dataCompare
        fig, ax = plt.subplots(figsize=(8, 4), dpi=600)
        xArr = lineDataFrame['utmy'].values - 4370257.214662
        usedCoulmn = params_dict['system_usedCoulmn']
        system_rx_time_keys = params_dict['system_rx_time_keys'][usedCoulmn]
        reCoverDataColumns = [f"re{system_rx_time_keys[id_ch]}" for id_ch in range(len(system_rx_time_keys))]
        for id_ch in range(len(system_rx_time_keys)):
            ax.semilogy(xArr, np.abs(lineDataFrame[system_rx_time_keys[id_ch]].values), label=system_rx_time_keys[id_ch])
            ax.scatter(xArr, np.abs(lineDataFrame[reCoverDataColumns[id_ch]].values), s=2)
        ax.set_xlabel(r"Distance (m)")
        ax.set_ylabel("dB/dt (nT/s)")
        ax.grid(True)
        ax.legend(bbox_to_anchor=(1, 1.0),frameon=False, ncol=2, fontsize='small')
        fig.savefig(os.path.join(outDir, f"{lineName}_dataCompare.png"), dpi=600, bbox_inches='tight')

if __name__ == '__main__':
    print(f"filename:{__file__}")
    params_dict, description_dict, args = utlsFunc_cmd.load_parameters(
        default_param_file='./test_params_dict.json',
        program_description='航空瞬变电磁测试数据剖面绘图程序 - 根据反演结果绘制剖面、RMS、数据对比图'
    )
    utlsFunc_cmd.print_program_header("航空瞬变电磁测试数据剖面绘图程序", args)

    plotInvMod(params_dict)
    print(f"绘图函数,没有测试")
