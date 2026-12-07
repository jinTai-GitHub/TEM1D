import json
import os,sys
import numpy as np

def test_dict_gen():
    rho_back = 1500 # 背景电阻率/初始模型电阻率 单位：欧姆·米
    rx_time_values = np.r_[0.000205729166666667,0.000210937500000000,0.000216145833333333,0.000221354166666667,0.000226562500000000,0.000234375000000000,0.000244791666666667,0.000260416666666667,0.000283854166666667,0.000312500000000000,0.000354166666666667,0.000411458333333333,0.000489583333333333,0.000598958333333333,0.000747395833333333,0.000953125000000000,0.00123697916666667,0.00162500000000000,0.00215885416666667,0.00289583333333333,0.00391145833333333,0.00530989583333333,0.00723437500000000,0.00988541666666667]
    usedCoulmn=slice(0,22,1) # 使用的接收点时间序列
    rho_lowwer_bound = 1 # 电阻率反演的下限 单位：欧姆·米
    rho_upper_bound = 3162 # 电阻率反演的上限 单位：欧姆·米
    depth_min = 5.0  # 第一层厚度
    depth_max = 500.0  # 最后一层厚度
    geometric_factor = 1.15  # 层厚度增长率
    ref_mod_num = 40 # 预反演，从初始模型反演出ref_mod_num个参考模型
    ref_mod_inv_process = 60 # 预反演并行节点数量，一般设置为ref_mod_num的整数倍
    inv_pts_perNode = 1 #正式反演时，每个进程一次处理1个接收点的数据，太多了不一定好，可能会更慢
    inv_num_process = 60 # 正式反演并行节点数量
    ramp_on = np.r_[-2.35e-3, (1.21-2.35)*1e-3]  # 发射波形的上升沿时间, 单位：秒
    ramp_off = np.r_[(1.32-2.35)*1e-3, 0.0]  # 发射波形的下降沿时间, 单位：秒
    n_turns=4 # 发射线圈匝数
    radius=15 # 发射线圈半径，单位：米
    distance_airplane_to_coils = 36 # 飞机到吊舱的距离，单位：米

    rx_time_keys = ['zoff1','zoff2','zoff3','zoff4','zoff5', 'zoff6','zoff7', 'zoff8', 'zoff9', 'zoff10', 'zoff11', 'zoff12', 'zoff13', 'zoff14', 'zoff15', 'zoff16', 'zoff17', 'zoff18', 'zoff19', 'zoff20', 'zoff21', 'zoff22', 'zoff23', 'zoff24']
    
    # 项目root路径
    source_dir = os.path.dirname(os.path.abspath(__file__))
    root_dir = os.path.dirname(source_dir)
    #测试数据路径 plit 路径
    split_inDataFile =os.path.join(root_dir, 'datas', '250815_data2', 'T06_0815_25Hz_out_timeline_nh_noearly_timeline_cutline.txt')
    split_outDirPath = os.path.join(root_dir, 'datas', '250815_data2', 'split_lines')
    #反演 路径
    file_dir_in = os.path.join(root_dir, 'datas', '250815_data2', 'split_lines')
    file_dir_out = os.path.join(root_dir, 'datas', '250815_data2', 'split_lines', 'inv_results')

    #fig 路径
    fileFig_dir_in = file_dir_out # 反演输入文件夹路径
    fileFig_dir_out = os.path.join(file_dir_out, 'figs') # 反演输出文件夹路径
    #变成相对路径
    change_to_relative_path=True
    if change_to_relative_path:
        split_inDataFile = os.path.relpath(split_inDataFile)
        split_outDirPath = os.path.relpath(split_outDirPath)
        file_dir_in = os.path.relpath(file_dir_in)
        file_dir_out = os.path.relpath(file_dir_out)
        fileFig_dir_in = os.path.relpath(fileFig_dir_in)
        fileFig_dir_out = os.path.relpath(fileFig_dir_out)
    else:
        split_inDataFile = os.path.abspath(split_inDataFile)
        split_outDirPath = os.path.abspath(split_outDirPath)
        file_dir_in = os.path.abspath(file_dir_in)
        file_dir_out = os.path.abspath(file_dir_out)
        fileFig_dir_in = os.path.abspath(fileFig_dir_in)
        fileFig_dir_out = os.path.abspath(fileFig_dir_out)

    model_depth_min = 5
    model_depth_max = 500
    model_geometric_factor = 1.15
    layer_thicknesses = [model_depth_min]
    while np.sum(layer_thicknesses) < model_depth_max:
        layer_thicknesses.append( model_geometric_factor * layer_thicknesses[-1])
    layer_thicknesses=np.array(layer_thicknesses)
    
    inv_obs_data_uncertainties = 0.05 # 观测数据的标准差为obs*inv_obs_data_uncertainties，认为观测数据是平均值,根据观测数据噪声水平确定这个值，越大越容易收敛，但是数据拟合得就差
    
    overlap_obs_data_num =5 #每条测线的上进行数据叠加的点数，例如10，则将每10个点的观测各类数据取平均值叠加，值越大，最后反演的数据量约小，反演速度越快

    #打包成dict
    params_dict={
        #分割数据文件,输入输出的数据放前面
        'split_inDataFile':split_inDataFile, # 输入文件路径
        'split_outDirPath':split_outDirPath, # 输出文件夹路径
        #输入输出,输入输出的数据放前面
        'io_inv_file_dir_in':file_dir_in, # 反演输入文件夹路径
        'io_inv_file_dir_out':file_dir_out, # 反演输出文件夹路径
        #fig example,输入输出的数据放前面
        'fig_inv_file_dir_in':fileFig_dir_in, # 反演输入文件夹路径
        'fig_inv_file_dir_out':fileFig_dir_out, # 反演输出文件'
        #叠加抽道
        'overlap_obs_data_num':overlap_obs_data_num, #每条测线上进行数据叠加的点数，例如10，则将每10个点的观测各类数据取平均值叠加，值越大，最后反演的数据量约小，反演速度越快
        #系统参数
        'system_ramp_on':ramp_on, # 发射波形的上升沿时间, 单位：秒 
        'system_ramp_off':ramp_off,  # 发射波形的下降沿时间, 单位：秒 ramp_on[0]<ramp_on[1]<ramp_off[0]<ramp_off[1]=0
        'system_n_turns':n_turns,    # 发射线圈匝数
        'system_radius':radius,   # 发射线圈半径，单位：米
        'system_rx_time_keys':rx_time_keys, # 接收点时间序列名称
        'system_rx_time_values':rx_time_values, # 接收点时间序列数值
        'system_usedCoulmn':usedCoulmn, # 使用的接收点时间序列
        'system_distance_airplane_to_coils':distance_airplane_to_coils, # 飞机到吊舱的距离，单位：米
        #模型参数
        'model_rho_back':rho_back, # 背景电阻率/初始模型电阻率 单位：欧姆·米
        'model_rho_lowwer_bound':rho_lowwer_bound, # 电阻率反演的下限 单位：欧姆·米
        'model_rho_upper_bound':rho_upper_bound, # 电阻率反演的上限 单位：欧姆·米
        'model_layer_thicknesses':layer_thicknesses, # 模型每层厚度, 模型总层数为len(model_layer_thicknesses)+1
        'model_nlayers':len(layer_thicknesses)+1, # 模型总层数, 模型总层数为len(model_layer_thicknesses)+1
        #反演参数
        'inv_preInv_num_mod':ref_mod_num, # 预反演，从初始模型反演出ref_mod_num个参考模型
        'inv_preInv_num_process':ref_mod_inv_process, # 预反演并行节点数量，一般设置为ref_mod_num的整数倍
        'inv_formalInv_pts_perNode':inv_pts_perNode, #正式反演时，每个进程一次处理1个接收点的数据，太多了不一定好，可能会更慢
        'inv_formalInv_num_process':inv_num_process, # 正式反演并行节点数量
        #控制反演表现的参数
        'inv_obs_data_uncertainties':inv_obs_data_uncertainties, # 观测数据的标准差为obs*inv_obs_data_uncertainties，认为观测数据是平均值,根据观测数据噪声水平确定这个值，越大越容易收敛，但是数据拟合得就差
        'inv_maxIter':30, # 最大迭代次数 example 30
        'inv_maxIterLS':20, # 最大线性搜索次数 example 20
        'inv_tolCG':1e-3, # 线性搜索的容差 example 1e-3
        'inv_beta0_ratio':1e0, # beta0的初始值(数据拟合项与正则化项权衡) example 1e0
        'inv_max_irls_iterations':20, # irls最大迭代次数 example 30
        'inv_minGNiter':1, # GN最小迭代次数 example 1
        'inv_coolEpsFact':4, # 降温系数 example 4
        'inv_update_beta':True, # 是否更新beta example True
    }

    descript_dict={
        #分割数据文件
        'split_inDataFile':'分割数据测线,输入文件路径,输入文件路径', # 输入文件路径
        'split_outDirPath':'分割数据测线,输出文件夹路径,会将输入文件分割成多个文件，每个文件包含一个测线的数据, 后缀_split.txt', # 输出文件夹路径
        #输入输出
        'io_inv_file_dir_in':'反演输入文件夹路径，会读取这个文件夹中全部后缀为_split.txt的文件，并进行反演', # 反演输入文件夹路径
        'io_inv_file_dir_out':'反演输出文件夹路径，反演结果会保存到这个文件夹中， 后缀_inv.csv', # 反演输出文件夹路径
        #fig example
        'fig_inv_file_dir_in':'绘图example, 输入文件夹路径，会读取这个文件夹中全部后缀为_inv.csv的文件，并进行绘图', # 反演输入文件夹路径
        'fig_inv_file_dir_out':'反演成果图example, 反演输出文件夹路径，绘图结果会输出到这个文件夹中， 后缀为_inv.png', # 反演输出文件夹路径
        
        #数据叠加去噪
        'overlap_obs_data_num':'数据叠加去噪,每条测线上进行数据叠加的点数，例如10，则将每10个点的观测各类数据取平均值叠加,例如10，就将每10个点的观测各类数据取平均值叠加',
        #系统参数
        'system_ramp_on':'发射波形上升沿时间, 单位：秒, 例如：[-2.35e-3, (1.21-2.35)*1e-3], 取值范围:ramp_on[0]<ramp_on[1]<ramp_off[0]<ramp_off[1]=0', # 发射波形的上升沿时间, 单位：秒
        'system_ramp_off':'发射波形下降沿时间, 单位：秒, 例如：[(1.32-2.35)*1e-3, 0.0], 取值范围:ramp_on[0]<ramp_on[1]<ramp_off[0]<ramp_off[1]=0',  # 发射波形的下降沿时间, 单位：秒
        'system_n_turns':'发射线圈匝数, 整数, n_turns>0',    # 发射线圈匝数
        'system_radius':'发射线圈半径，单位：米, 浮点数, system_radius>0',   # 发射线圈半径，单位：米
        'system_rx_time_keys':'接收点时间序列名称,一个列表,记录了，原始数据中哪些列是接收点时间序列, 取值范围：与观测数据文件一致', # 接收点时间序列名称
        'system_rx_time_values':'接收点时间序列数值，一个列表,记录了，观测时间的时刻点, 单位：秒， 取值范围：与观测系统参数一致,', # 接收点时间序列数值
        'system_usedCoulmn':'使用的接收点时间序列, slice(start, stop, step), 从system_rx_time_keys中切片出某些时刻用于数据反演, 取值范围：与system_rx_time_keys一致', 
        'system_distance_airplane_to_coils':'飞机到吊舱的距离，单位：米, 浮点数, system_distance_airplane_to_coils>0', # 飞机到吊舱的距离，单位：米
        #模型参数
        'model_rho_back':'背景电阻率/初始模型电阻率 单位：欧姆·米, 浮点数, model_rho_back>0', # 背景电阻率/初始模型电阻率 单位：欧姆·米
        'model_rho_lowwer_bound':'电阻率反演的下限 单位：欧姆·米, 浮点数, 0<model_rho_lowwer_bound<model_rho_upper_bound', # 电阻率反演的下限 单位：欧姆·米
        'model_rho_upper_bound':'电阻率反演的上限 单位：欧姆·米, 浮点数, 0<model_rho_lowwer_bound<model_rho_upper_bound', # 电阻率反演的上限 单位：欧姆·米
        'model_layer_thicknesses':'模型每层厚度, 模型总层数为len(model_layer_thicknesses)+1, 浮点数,均大于0', # 模型每层厚度, 模型总层数为len(model_layer_thicknesses)+1
        'model_nlayers':'模型总层数, 模型总层数为len(model_layer_thicknesses)+1, 整数, model_nlayers>0', # 模型总层数, 模型总层数为len(model_layer_thicknesses)+1
        #反演参数
        'inv_preInv_num_mod':'预反演，从初始模型 model_rho_back 反演出 ref_mod_num 个参考模型, 整数, inv_preInv_num_mod>0', # 预反演，从初始模型反演出ref_mod_num个参考模型
        'inv_preInv_num_process':'预反演并行节点数量，一般设置为 ref_mod_num 的整数倍', # 预反演并行节点数量，一般设置为ref_mod_num的整数倍
        'inv_formalInv_pts_perNode':'正式反演时，每个进程一次处理1个接收点的数据，太多了不一定好，可能会更慢, 整数, inv_formalInv_pts_perNode>0', #正式反演时，每个进程一次处理1个接收点的数据，太多了不一定好，可能会更慢
        'inv_formalInv_num_process':'正式反演并行节点数量，不要大于cpu核心数, 整数, inv_formalInv_num_process>0', # 正式反演并行节点数量
        #控制反演表现的参数
        'inv_obs_data_uncertainties':'观测数据的标准差为obs*inv_obs_data_uncertainties，认为观测数据是平均值,根据观测数据噪声水平确定这个值，越大越容易收敛，但是数据拟合得就差,',
        'inv_maxIter':'最大迭代次数 example 30, 整数, inv_maxIter>0', # 最大迭代次数 example 30
        'inv_maxIterLS':'最大线性搜索次数 example 20, 整数, inv_maxIterLS>0', # 最大线性搜索次数 example 20
        'inv_tolCG':'线性搜索的容差 example 1e-3, 浮点数, inv_tolCG>0', # 线性搜索的容差 example 1e-3
        'inv_beta0_ratio':'beta0的初始值(数据拟合项与正则化项权衡) example 1e0, 浮点数, inv_beta0_ratio>0', # beta0的初始值(数据拟合项与正则化项权衡) example 1e0
        'inv_max_irls_iterations':'irls最大迭代次数 example 30, 整数, inv_max_irls_iterations>0', # irls最大迭代次数 example 30
        'inv_minGNiter':'GN最小迭代次数 example 1,  整数, inv_minGNiter>0', # GN最小迭代次数 example 1
        'inv_coolEpsFact':'降温系数 example 4, 浮点数, inv_coolEpsFact>1', # 降温系数 example 4
        'inv_update_beta':'是否更新beta example True, 布尔值, inv_update_beta=True or inv_update_beta=False', # 是否更新beta example True

    }
    return params_dict, descript_dict

def enhanced_write_params_to_json(params_dict, descript_dict, filename):
    """
    增强版：写入参数到JSON，包含类型信息
    """
    serializable_dict = {}
    type_info = {}
    
    for key, value in params_dict.items():
        if isinstance(value, np.ndarray):
            serializable_dict[key] = value.tolist()
            type_info[key] = 'ndarray'
        elif isinstance(value, slice):
            serializable_dict[key] = {
                'start': value.start,
                'stop': value.stop,
                'step': value.step
            }
            type_info[key] = 'slice'
        elif isinstance(value, (np.int_, np.intc, np.intp, np.int8, np.int16, 
                               np.int32, np.int64, np.uint8, np.uint16, 
                               np.uint32, np.uint64)):
            # 处理numpy标量类型
            serializable_dict[key] = int(value)
            type_info[key] = 'int'
        elif isinstance(value, (np.float16, np.float32, np.float64)):
            serializable_dict[key] = float(value)
            type_info[key] = 'float'
        else:
            serializable_dict[key] = value
            type_info[key] = type(value).__name__
    
    # 保存类型信息
    output_data = {
        'data': serializable_dict,
        'description': descript_dict,
        'type_info': type_info,
    }
    
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)

def enhanced_read_params_from_json(filename):
    """
    增强版：从JSON读取参数，根据类型信息恢复
    """
    with open(filename, 'r', encoding='utf-8') as f:
        loaded_data = json.load(f)
    
    descript_dict = loaded_data['description']
    data = loaded_data['data']
    type_info = loaded_data.get('type_info', {})
    
    restored_dict = {}
    
    for key, value in data.items():
        data_type = type_info.get(key, 'unknown')
        
        if data_type == 'ndarray':
            restored_dict[key] = np.array(value)
        elif data_type == 'slice':
            if isinstance(value, dict):
                restored_dict[key] = slice(value['start'], value['stop'], value['step'])
            else:
                restored_dict[key] = np.array(value)
        else:
            restored_dict[key] = value
    
    return restored_dict, descript_dict

def verify_params(original, loaded):
    """
    验证读取的参数是否与原始参数一致
    """
    print("参数验证结果:")
    
    for key in original:
        if key in loaded:
            orig_val = original[key]
            load_val = loaded[key]
            
            if isinstance(orig_val, np.ndarray) and isinstance(load_val, np.ndarray):
                if np.allclose(orig_val, load_val):
                    print(f"✓ {key}: 数组数据一致")
                else:
                    print(f"✗ {key}: 数组数据不一致")
            elif orig_val == load_val:
                print(f"✓ {key}: 数据一致")
            else:
                print(f"✗ {key}: 数据不一致")
        else:
            print(f"✗ {key}: 缺失参数")

if __name__ == '__main__':
    print(f"filename:{__file__}")
    print("工具函数文件")
    print("测试 写入和读取json文件")
    # 写入json文件
    print("测试 写入...")
    params_dict, descript_dict = test_dict_gen()
    json_file = "./test_params_dict.json"
    enhanced_write_params_to_json(params_dict,descript_dict, json_file)
    print("测试 写入完成")

    # 读取json文件
    print("测试 读取...")
    params_dict_read,descript_dict_read = enhanced_read_params_from_json(json_file)
    print("测试 读取完成")
    # 打印读取的内容
    for key, value in params_dict_read.items():
        print(f"{key}: {value}")
    # 验证参数是否一致
    print("测试 验证...")
    verify_params(params_dict, params_dict_read)
    print("测试完成")

    split_keys=['split_inDataFile', 'split_outDirPath']
    inv_keys=['io_inv_file_dir_in','io_inv_file_dir_out','overlap_obs_data_num',
              'system_ramp_on','system_ramp_off','system_n_turns','system_radius',
              'system_rx_time_keys','system_rx_time_values','system_usedCoulmn',
              'system_distance_airplane_to_coils','model_rho_back','model_rho_lowwer_bound',
              'model_rho_upper_bound','model_layer_thicknesses','model_nlayers',
              'inv_preInv_num_mod','inv_preInv_num_process','inv_formalInv_pts_perNode',
              'inv_formalInv_num_process','inv_obs_data_uncertainties','inv_maxIter',
              'inv_maxIterLS','inv_tolCG','inv_beta0_ratio','inv_max_irls_iterations',
              'inv_minGNiter','inv_coolEpsFact','inv_update_beta']
    fig_keys=['fig_inv_file_dir_in', 'fig_inv_file_dir_out', 'system_rx_time_keys', 'system_usedCoulmn',
              'system_distance_airplane_to_coils', 'model_layer_thicknesses'] 

    #从原来的数据中提取对应部分的key和value组成三个新的字典
    params_dict_split = {key: params_dict[key] for key in split_keys if key in params_dict}
    params_dict_inv = {key: params_dict[key] for key in inv_keys if key in params_dict}
    params_dict_fig = {key: params_dict[key] for key in fig_keys if key in params_dict}

    descript_dict_split = {key: descript_dict[key] for key in split_keys if key in descript_dict}
    descript_dict_inv = {key: descript_dict[key] for key in inv_keys if key in descript_dict}
    descript_dict_fig = {key: descript_dict[key] for key in fig_keys if key in descript_dict}

    # 保存新的字典到新的json文件中
    json_file_split = "./test_params_dict_split.json"
    json_file_inv = "./test_params_dict_inv.json"
    json_file_fig = "./test_params_dict_fig.json"
    enhanced_write_params_to_json(params_dict_split,descript_dict_split, json_file_split)
    enhanced_write_params_to_json(params_dict_inv,descript_dict_inv, json_file_inv)
    enhanced_write_params_to_json(params_dict_fig,descript_dict_fig, json_file_fig)