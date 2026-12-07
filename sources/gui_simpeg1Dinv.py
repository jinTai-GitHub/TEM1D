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
from SimPEG import data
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
    update_IRLS = directives.UpdateIRLS(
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



def setup_L2_inversion(params_dict, data_object, simulation_L2,  reference_conductivity_model): 
    #定义数据误差
    dmis_L2 = data_misfit.L2DataMisfit(simulation=simulation_L2, data=data_object)
    #定义一维单元宽度
    layer_thicknesses=params_dict['model_layer_thicknesses']
    layer_thicknesses = np.r_[layer_thicknesses, layer_thicknesses[-1]]
    h = np.flipud(layer_thicknesses)

    #定义正则化网格
    regularization_mesh = TensorMesh([h], "N")

    #正则化项
    reg_L2 = regularization.WeightedLeastSquares(
            regularization_mesh,
            length_scale_x=10.0,
            reference_model=reference_conductivity_model,
            reference_model_in_smooth=False,
        )

    #目标函数
    opt_L2 = optimization.ProjectedGNCG(maxIter=params_dict['inv_maxIter'], # 最大迭代次数 example 30
                                     lower=np.log(1.0/params_dict['model_rho_upper_bound']), # 电导率反演的下限
                                     upper=np.log(1.0/params_dict['model_rho_lowwer_bound']), # 电导率反演的上限
                                     maxIterLS=params_dict['inv_maxIterLS'], # 最大线性搜索次数 example 20
                                     tolCG=params_dict['inv_tolCG'],# 线性搜索的容差 example 1e-3
                                     )
    #反演问题
    inv_prob_L2 = inverse_problem.BaseInvProblem(dmis_L2, reg_L2, opt_L2)

    #定义反演指令
    update_jacobi = directives.UpdatePreconditioner(update_every_iteration=True)
    starting_beta = directives.BetaEstimate_ByEig(beta0_ratio= params_dict['inv_beta0_ratio'])
    beta_schedule = directives.BetaSchedule(coolingFactor=params_dict['inv_coolingFacter'], 
                                            coolingRate=params_dict['inv_coolingRate'])
    target_misfit = directives.TargetMisfit(chifact=params_dict['inv_chiFact'])
    save_iteration = directives.SaveOutputDictEveryIteration()

    directives_list_L2 = [update_jacobi, starting_beta, beta_schedule, target_misfit, save_iteration]
    # directives_list_L2 = [save_iteration, beta_schedule]
    # Here we combine the inverse problem and the set of directives
    inv = inversion.BaseInversion(inv_prob_L2, directives_list_L2)
    return inv, save_iteration

def inv_process_(params_dict, hm_dobs, lm_dobs, Ralt, hm_current_in, lm_current_in, reference_log_mod):
    #生成全部层厚度数组
    layer_thicknesses=params_dict['model_layer_thicknesses']
    n_layers = len(layer_thicknesses) + 1  # Number of layers
    
    log_conductivity_map = maps.ComboMap([maps.ExpMap(nP=n_layers)])
    regularization_mesh = discretize.TensorMesh([(np.r_[layer_thicknesses, layer_thicknesses[-1]])], origin="0")
    hm_times = params_dict['hm_times']
    lm_times = params_dict['lm_times']
    hm_waveform = params_dict['hm_waveform']
    lm_waveform = params_dict['lm_waveform']
    #开始处理
    
    rec_hm = tdem.receivers.PointMagneticFluxTimeDerivative(
            np.array([0.0, 0.0, Ralt]),# or (N, 3) numpy.ndarray
            hm_times,orientation="z")
    rec_lm = tdem.receivers.PointMagneticFluxTimeDerivative(
            np.array([0.0, 0.0, Ralt]),# or (N, 3) numpy.ndarray
            lm_times,orientation="z"
    )

    #源有两个
    src_hm= tdem.sources.CircularLoop(
            receiver_list=rec_hm,
            location = np.array([0.0, 0.0, Ralt]),
            waveform = hm_waveform,
            current = hm_current_in , n_turns=params_dict['system_n_turns'],
            radius=params_dict['system_radius'],
        )
    src_lm = tdem.sources.CircularLoop(
            receiver_list=rec_lm,
            location = np.array([0.0, 0.0, Ralt]),
            waveform = lm_waveform,
            current = lm_current_in , n_turns=params_dict['system_n_turns'],
            radius=params_dict['system_radius'],
        )
    uncertainties_ratio = params_dict['inv_obs_data_uncertainties']

    if False:
        survey = tdem.Survey([src_lm, src_hm])
        dobs = np.r_[lm_dobs, hm_dobs]
        std_hm = uncertainties_ratio * np.abs(hm_dobs) * np.ones(np.shape(hm_dobs))
        std_lm = uncertainties_ratio * np.abs(lm_dobs) * np.ones(np.shape(lm_dobs))
        uncertainties = np.r_[std_lm, std_hm]
    else:
        survey = tdem.Survey([src_hm])
        dobs = np.r_[hm_dobs]
        std_hm = uncertainties_ratio * np.abs(hm_dobs) * np.ones(np.shape(hm_dobs))
        std_lm = uncertainties_ratio * np.abs(lm_dobs) * np.ones(np.shape(lm_dobs))
        uncertainties = np.r_[std_hm]

    
    simulation_L2 = tdem.Simulation1DLayered(
        survey=survey, thicknesses=layer_thicknesses, sigmaMap=log_conductivity_map
    )

    data_object = data.Data(survey, dobs=dobs, standard_deviation=uncertainties)
    # Starting model is log-conductivity values (S/m)
    # starting_conductivity_model = np.log(1./rho_back -minSigma)*np.ones(n_layers)
    starting_conductivity_model = reference_log_mod.copy()
    # Reference model is also log-resistivity values (S/m)
    reference_conductivity_model = starting_conductivity_model.copy()
    invl2,save_iteration = setup_L2_inversion(params_dict, data_object,  simulation_L2, reference_conductivity_model)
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
    
    if not False:
        simulation_out = tdem.Simulation1DLayered(
            survey=tdem.Survey([src_lm, src_hm]), thicknesses=layer_thicknesses, sigmaMap=log_conductivity_map
        )
        d_final = simulation_out.make_synthetic_data(m_final)
    
    lm_final = d_final.dclean[:np.shape(lm_dobs)[0]]
    hm_final = d_final.dclean[np.shape(lm_dobs)[0]:]
    return m_final, lm_final, hm_final, RMS_final, noise_level

def inv_process_wrapper(args):
    (params_dict, 
     hm_data_chunk, lm_data_chunk, ralt_chunk, 
     hm_current_chunk, lm_current_chunk, 
     ref_log_mods_chunk, n_layers) = args
    hm_current_chunk = np.atleast_1d(hm_current_chunk)
    lm_current_chunk = np.atleast_1d(lm_current_chunk)

    #数据整合 obsData = np.r_[lm_data_row, hm_data_row]
    obsDataCols = np.shape(hm_data_chunk)[1] + np.shape(lm_data_chunk)[1] #观测数据列数

    recovered_model_chunk = np.zeros((hm_data_chunk.shape[0], n_layers))
    recovered_data_lm_chunk = np.zeros((lm_data_chunk.shape[0], np.shape(lm_data_chunk)[1]))
    recovered_data_hm_chunk = np.zeros((hm_data_chunk.shape[0], np.shape(hm_data_chunk)[1]))
    RMS_chunk = np.zeros(hm_data_chunk.shape[0])
    noise_chunk = np.zeros(hm_data_chunk.shape[0])
    ralt_chunk = np.atleast_1d(ralt_chunk)
    
    for i in range(ralt_chunk.shape[0]):
        m_final, lm_final, hm_final, RMS_final, noise_level = inv_process_(params_dict, 
                                                                hm_data_chunk[i,:],lm_data_chunk[i,:], ralt_chunk[i],
                                                                hm_current_chunk[i], lm_current_chunk[i],
                                                                ref_log_mods_chunk[i,:])
        recovered_model_chunk[i] = m_final
        recovered_data_lm_chunk[i] = lm_final
        recovered_data_hm_chunk[i] = hm_final
        RMS_chunk[i] = RMS_final
        noise_chunk[i] = noise_level
    return recovered_model_chunk, recovered_data_lm_chunk, recovered_data_hm_chunk, RMS_chunk, noise_chunk

if __name__ =="__main__":
    pass