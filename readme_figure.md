反演模型图绘制文档
功能概述
本模块用于绘制航空电磁法反演结果的可视化图表，包括反演模型图、RMS误差图和数据对比图。

输入参数说明
params_dict 参数字典
python
{
    'model_layer_thicknesses': list,  # 模型层厚度列表（单位：米）
    'fig_inv_file_dir_in': str,       # 输入文件目录路径
    'fig_inv_file_dir_out': str,      # 输出图片目录路径
    'system_distance_airplane_to_coils': float,  # 飞机到吊舱距离（默认36米）
    'system_usedCoulmn': list,        # 使用的数据列索引
    'system_rx_time_keys': list       # 接收时间键值列表
}
输入文件要求
数据文件格式
文件格式：CSV文件
文件名：必须以 _inv.csv 结尾

必需数据列：
utmx: 东坐标
utmy: 北坐标
galt: GPS高度
Ralt: 雷达高度计读数
RMS: RMS误差值
Dep_1 到 Dep_N: 各层电阻率ρ数据
zoff_1 到 zoff_N: 各层原始数据
rezoff_1 到 rezoff_N: 各层反演后重建的数据

输出图表说明
1. 反演模型图 ({测线名}_invMod.png)
使用数据：坐标、GPS高度、雷达高度计读数、电阻率数据
图表特征：
颜色映射：jet色彩，对数坐标
色标范围：0-3.5 (lg(ρ))
横轴：测线测点距离 (米), 算例中采用北向距离
纵轴：深度 (米)
数据处理流程：
计算地形高程：地形高程 = GPS高度 - 雷达高度 - 飞机到吊舱距离
数据平滑处理
高斯滤波平滑 (σ=2)
对数转换后绘制

2. RMS误差图 ({测线名}_RMS.png)
使用数据：坐标、RMS误差值
图表特征：
横轴：距离 (米)，纵轴：RMS  ,算例中采用北向距离

3. 数据对比图 ({测线名}_dataCompare.png)
使用数据：坐标、zoff_1 到 zoff_N、rezoff_1 到 rezoff_N
图表特征：
Y轴：对数坐标
显示原始数据和重建数据对比
横轴：距离 (米)，纵轴：dB/dt (nT/s)
图例位置：右上角