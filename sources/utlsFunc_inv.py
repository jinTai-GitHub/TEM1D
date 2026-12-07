import numpy as np
import pandas as pd
import os,sys
# os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"
import utlsFunc_io
import utlsFunc_cmd
# SimPEG, discretize/
import discretize
from discretize import utils
import simpeg.electromagnetics.time_domain as tdem
from scipy.ndimage import gaussian_filter, uniform_filter
# from simpeg.utils import plot_1d_layer_model, download, mkvc
from simpeg import (
    maps,
    data,
    data_misfit,
    regularization,
    optimization,
    inverse_problem,
    inversion,
    directives,
)
# discretize functionality
from discretize import TensorMesh
import multiprocessing
#########################################################
######global_values

######global_values
#########################################################

def setup_inversion(params_dict, data_obj, simulation_L2,  reference_conductivity_model, norms=[0, 0]): 
    #生成全部层厚度数组
    layer_thicknesses=params_dict['model_layer_thicknesses']
    regularization_mesh = discretize.TensorMesh([(np.r_[layer_thicknesses, layer_thicknesses[-1]])], origin="0")    
    dmis = data_misfit.L2DataMisfit(simulation=simulation_L2, data=data_obj)
    dmis.W = 1.0 / data_obj.standard_deviation
    reg = regularization.WeightedLeastSquares(
        regularization_mesh,
        length_scale_x=10.0,
        reference_model=reference_conductivity_model,
        reference_model_in_smooth=False,
    )

    opt = optimization.ProjectedGNCG(maxIter=params_dict['inv_maxIter'], # 最大迭代次数 example 30
                                     lower=np.log(1.0/params_dict['model_rho_upper_bound']), # 电导率反演的下限
                                     upper=np.log(1.0/params_dict['model_rho_lowwer_bound']), # 电导率反演的上限
                                     maxIterLS=params_dict['inv_maxIterLS'], # 最大线性搜索次数 example 20
                                     tolCG=params_dict['inv_tolCG'],# 线性搜索的容差 example 1e-3
                                     )
    inv_prob = inverse_problem.BaseInvProblem(dmis, reg, opt)
    
    # Defining a starting value for the trade-off parameter (beta) between the data
    # misfit and the regularization.
    starting_beta = directives.BetaEstimate_ByEig(beta0_ratio=params_dict['inv_beta0_ratio'])
    # Options for outputting recovered models and predicted data for each beta.
    # save_iteration = directives.SaveOutputEveryIteration(save_txt=False)
    save_iteration = directives.SaveOutputDictEveryIteration()

    # Directives for the IRLS
    update_IRLS = directives.Update_IRLS(
        max_irls_iterations=params_dict['inv_max_irls_iterations'], # 最大irls迭代次数 example 20,
        minGNiter=params_dict['inv_minGNiter'], # 最小GN迭代次数 example 1, 
        coolEpsFact=params_dict['inv_coolEpsFact'], # 降温系数 example 4, 
        update_beta=params_dict['inv_update_beta'], # 是否更新beta example True
    )

    # Updating the preconditionner if it is model dependent.
    update_jacobi = directives.UpdatePreconditioner()

    # Add sensitivity weights
    sensitivity_weights = directives.UpdateSensitivityWeights()

    # The directives are defined as a list.
    directives_list = [
        sensitivity_weights,
        starting_beta,
        save_iteration,
        update_IRLS,
        update_jacobi,
    ]
    
    # Here we combine the inverse problem and the set of directives
    inv = inversion.BaseInversion(inv_prob, directives_list)
    return inv, save_iteration

def inv_process_(params_dict,dobs, Ralt, current_in,reference_log_mod):
    #生成全部层厚度数组
    layer_thicknesses=params_dict['model_layer_thicknesses']
    regularization_mesh = discretize.TensorMesh([(np.r_[layer_thicknesses, layer_thicknesses[-1]])], origin="0")
    usedCoulmn = params_dict['system_usedCoulmn']
    rx_times_big = params_dict['system_rx_time_values'][usedCoulmn]
    n_layers = len(layer_thicknesses) + 1  # Number of layers
    log_conductivity_map = maps.ComboMap([maps.ExpMap(nP=n_layers)])
    rectangular_waveform_big = tdem.sources.TrapezoidWaveform(
        ramp_on=np.r_[params_dict['system_ramp_on']], ramp_off=np.r_[params_dict['system_ramp_off']]
    )
    #开始处理
    uncertainties = params_dict['inv_obs_data_uncertainties'] * np.abs(dobs) * np.ones(np.shape(dobs))
    # uncertainties[21:] *=3
    # uncertainties[:3] *=3
    receiver_list = [
        tdem.receivers.PointMagneticFluxTimeDerivative(
            np.array([0.0, 0.0, Ralt]),  # or (N, 3) numpy.ndarray
            rx_times_big,
            orientation="z"
            )
    ]

    #源有两个
    source_list = [
        tdem.sources.CircularLoop(
            receiver_list=receiver_list,
            location = np.array([0.0, 0.0, Ralt]),
            waveform = rectangular_waveform_big,
            current = current_in , n_turns=params_dict['system_n_turns'],
            radius=params_dict['system_radius'],
        ),
    ]
    survey = tdem.Survey(source_list)
    
    simulation_L2 = tdem.Simulation1DLayered(
        survey=survey, thicknesses=layer_thicknesses, sigmaMap=log_conductivity_map
    )

    data_object = data.Data(survey, dobs=dobs, standard_deviation=uncertainties)
    # Starting model is log-conductivity values (S/m)
    # starting_conductivity_model = np.log(1./rho_back -minSigma)*np.ones(n_layers)
    starting_conductivity_model = reference_log_mod.copy()
    # Reference model is also log-resistivity values (S/m)
    reference_conductivity_model = starting_conductivity_model.copy()
    invl2,save_iteration = setup_inversion(params_dict,data_object,  simulation_L2, reference_conductivity_model, [2, 2])
    recovered_model_l2 = invl2.run(starting_conductivity_model)

    #导出反演迭代过程
    n_iter = save_iteration.opt.iter
    phi_ds = [save_iteration.outDict[i]['phi_d'] for i in range(1, n_iter)]# 数据拟合差
    phi_ms = [save_iteration.outDict[i]['phi_m'] for i in range(1, n_iter)]# 模型拟合差
    betas =  [save_iteration.outDict[i]['beta'] for i in range(1, n_iter)]# beta
    RMS = np.sqrt(phi_ds)/np.sqrt(dobs.shape[0]) # RMS =1.0时,phi_d = dataLen*dataLen*RMS, 认为非常收敛了
    #最优情况
    if (len(phi_ds) > 0):
        id_min_phid = np.argmin(phi_ds) # 认为RMS最小的为 最优情况
        m_final = save_iteration.outDict[id_min_phid+1]['m'] # 最优时模型
        d_final = simulation_L2.make_synthetic_data(m_final)# 最优时的数据
        rel_diff = np.abs((dobs - d_final.dclean)/dobs) # 相对误差arr
        # 噪声,当前反演结果认为有多大的噪声, 似乎也可以理解为综合反演误差？
        noise_level = rel_diff.mean()
        RMS_final = RMS[id_min_phid]
    else:
        m_final = recovered_model_l2
        d_final = simulation_L2.make_synthetic_data(m_final)
        rel_diff = np.abs((dobs - d_final.dclean)/dobs)
        noise_level = rel_diff.mean()
        RMS_final = np.linalg.norm((dobs - d_final.dclean)/uncertainties)/np.sqrt(dobs.shape[0])
    return m_final, d_final, RMS_final, noise_level

def inv_process_wrapper(args):
    (params_dict,data_chunk, ralt_chunk, current_chunk, ref_log_mods_chunk, n_layers) = args
    recovered_model_chunk = np.zeros((data_chunk.shape[0], n_layers))
    recovered_data_chunk = np.zeros((data_chunk.shape[0], data_chunk.shape[1]))
    RMS_chunk = np.zeros(data_chunk.shape[0])
    noise_chunk = np.zeros(data_chunk.shape[0])
    ralt_chunk = np.atleast_1d(ralt_chunk)
    current_chunk = np.atleast_1d(current_chunk)
    for i in range(ralt_chunk.shape[0]):
        m_final, d_final, RMS_final, noise_level = inv_process_(params_dict, data_chunk[i,:], ralt_chunk[i], current_chunk[i], ref_log_mods_chunk[i,:])
        recovered_model_chunk[i] = m_final
        recovered_data_chunk[i] = d_final.dclean
        RMS_chunk[i] = RMS_final
        noise_chunk[i] = noise_level
    return recovered_model_chunk, recovered_data_chunk, RMS_chunk, noise_chunk

def overlap_line(Line, overlap_num=10):
    #将Line1~6 的数据每50行进行一个叠加求平均
    ptCount = Line.shape[0]
    ptUsed = int(ptCount/overlap_num)*overlap_num
    rowsNum = int(ptUsed/overlap_num)
    new_df = pd.DataFrame()
    block_averages=[]
    for j in range(rowsNum):
        start_idx = j * overlap_num
        end_idx = (j + 1) * overlap_num
        block = Line.iloc[start_idx:end_idx]
        block_averages.append(block.mean(axis=0, numeric_only=True).to_dict())  # 转换为字典
    # 一次性创建新的DataFrame
    overlap_line = pd.DataFrame(block_averages)
    return overlap_line

def smooth_data_mat(data, sigma=1):
    smoothed_data_gaussian = np.zeros(data.shape)
    for i in range(data.shape[1]):
        smoothed_data_gaussian[:, i] = gaussian_filter(data[:, i], sigma=sigma)
    return smoothed_data_gaussian

def read_data(params_dict,fileName):
    print(fileName)
    line = pd.read_table(fileName)
    line.columns = line.columns.str.strip()
    line = overlap_line(line, overlap_num=params_dict['overlap_obs_data_num'])
    Ralt = line['Ralt'].to_numpy()
    data = -1.0*line[time_sers_selected].to_numpy()*1e-9 # nT/s=> T/s
    # data = smooth_data_mat(data, sigma=1)
    line[time_sers_selected] = -1.0*data*1e9 # T/s => nT/s
    lon = line['lon'].to_numpy()
    lat = line['lat'].to_numpy()
    utmx = line['utmx'].to_numpy()
    utmy = line['utmy'].to_numpy()
    glat = line['galt'].to_numpy()
    current = line['current_peak'].to_numpy()
    return line, Ralt, data, lon, lat, utmx, utmy, glat, current

if __name__ =="__main__":
    multiprocessing.freeze_support()  # 添加这一行
    print(f"filename:{__file__}")
    params_dict, description_dict, args = utlsFunc_cmd.load_parameters(
        default_param_file='./test_params_dict.json',
        program_description='航空瞬变电磁一维反演程序 - 将测线数据反演为电阻率剖面信息'
    )
    utlsFunc_cmd.print_program_header("航空瞬变电磁一维反演程序", args)

    # eval from params
    rx_time_keys = params_dict['system_rx_time_keys']
    usedCoulmn = params_dict['system_usedCoulmn']
    rx_times_big = params_dict['system_rx_time_values'][usedCoulmn]
    time_sers_selected = rx_time_keys[usedCoulmn]
    reCoverDataColumn = [f"re{col}" for col in rx_time_keys][usedCoulmn]

    #生成全部层厚度数组
    layer_thicknesses=params_dict['model_layer_thicknesses']

    #生成全部模型参数对应名称
    modColunms = [f"Dep_{i+1}" for i in range(len(layer_thicknesses))]
    modColunms.append(f"Dep_{len(layer_thicknesses)}" )
    #层数量
    n_layers = len(layer_thicknesses) + 1  # Number of layers
    print(f"模型长度:{n_layers}, 反演最大深度（倒数第二层下界面）:{np.sum(layer_thicknesses)}")

    #定义波形
    ramp_on_read =np.r_[params_dict['system_ramp_on']]
    ramp_off_read =np.r_[params_dict['system_ramp_off']]
    rectangular_waveform_big = tdem.sources.TrapezoidWaveform(
        ramp_on=ramp_on_read, ramp_off=ramp_off_read
    )

    
    #处理..........
    #找到这个文件夹下全部.csv文件
    file_dir_in = params_dict['io_inv_file_dir_in']
    file_dir_out = params_dict['io_inv_file_dir_out']
    if not os.path.exists(file_dir_out):
        os.makedirs(file_dir_out)
    file_list = [f for f in os.listdir(file_dir_in) if f.endswith('_split.txt')]

    for idFile in range(len(file_list)):
        fileName = os.path.join(file_dir_in, file_list[idFile])
        out_filename = os.path.join(file_dir_out, file_list[idFile].replace('.txt', '_inv.csv'))

        print(f"fileName:{fileName}, \nout_filename:{out_filename}")
        line, Ralt, time_data, lon, lat, utmx, utmy, glat, current = read_data(params_dict,fileName)

        #预先反演一组模型
        args_list = []
        ref_mod_num = 15 # 越多，背景模型越多，太少可能出问题，太多又没意义
        ref_log_models = np.zeros((Ralt.shape[0], n_layers))
        block_size = int(Ralt.shape[0]/ref_mod_num)
        block_size += 1 if Ralt.shape[0]%ref_mod_num else 0
        for i in range(ref_mod_num):
            st_pt = i*block_size
            ed_pt = min((i+1)*block_size, Ralt.shape[0])
            data_mean = np.mean(time_data[st_pt:ed_pt], axis=0)[np.newaxis, :]
            ralt_mean = np.atleast_1d(np.mean(Ralt[st_pt:ed_pt]))
            current_mean = np.atleast_1d(np.mean(current[st_pt:ed_pt]))
            ref_lg_model = np.log(1./params_dict['model_rho_back'])*np.ones(n_layers)[np.newaxis, :]
            args_list.append((params_dict,data_mean, ralt_mean, current_mean, ref_lg_model, n_layers))
        
        num_process = min(ref_mod_num, 60)
        with multiprocessing.Pool(processes=num_process) as pool:
            # ref_lgSigma_results_tuple = pool.map(inv_process_wrapper, args_list)
            all_results = pool.map(inv_process_wrapper, args_list)
            # 5. 合并结果
            model_blocks = [res[0] for res in all_results]
            data_blocks = [res[1] for res in all_results]
            rms_blocks = [res[2] for res in all_results]
            noise_blocks = [res[3] for res in all_results]

        #将ref_results 的维度扩展到 Ralt.shape[0]
        for i, model in enumerate(model_blocks):
            st_pt = i*block_size
            ed_pt = min((i+1)*block_size, Ralt.shape[0])
            ref_log_models[st_pt:ed_pt, :] = np.ones((ed_pt-st_pt, 1))@model.reshape(1, n_layers)

        chunk_size = 1 # num_process
        # # 创建参数列表
        num_process = 60
        args_list = []
        results_all = np.zeros((Ralt.shape[0], n_layers))
        for start in range(0, Ralt.shape[0], chunk_size):
            end = min(start + chunk_size, Ralt.shape[0])
            data_chunk = time_data[start:end]
            ralt_chunk = Ralt[start:end]
            current_chunk = current[start:end]
            ref_log_models_chunk =ref_log_models[start:end]
            args_list.append((params_dict,data_chunk, ralt_chunk, current_chunk, ref_log_models_chunk, n_layers))
        with multiprocessing.Pool(processes=num_process) as pool:
            # 使用多进程计算每个接收点的电磁场
            all_results = pool.map(inv_process_wrapper, args_list)
            # 5. 合并结果
            model_blocks = [res[0] for res in all_results]
            data_blocks = [res[1] for res in all_results]
            rms_blocks = [res[2] for res in all_results]
            noise_blocks = [res[3] for res in all_results]

            results_logSigma = np.vstack(model_blocks)
            reCoverData = np.vstack(data_blocks)
            RMS_all = np.concatenate(rms_blocks)
            noise_all = np.concatenate(noise_blocks)

            results_all = 1.0/np.exp(results_logSigma)
        
        out_put_df = pd.DataFrame(results_all)
        out_put_df.columns = modColunms
        out_put_df.insert(0, 'noise', noise_all)
        out_put_df.insert(0, 'RMS', RMS_all)
        oriData_pd = pd.DataFrame(time_data*-1.0, columns=time_sers_selected) # T/s => nT/s
        reCoverData_pd = pd.DataFrame(reCoverData*1e9, columns=reCoverDataColumn) # T/s => nT/s
        out_DataFrame = pd.concat([line,out_put_df, reCoverData_pd], axis=1)
        out_DataFrame.to_csv(out_filename, index=False)
