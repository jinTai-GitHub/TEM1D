from gui_workspace import ATEMData
import pandas as pd
import numpy as np
import gui_utls
import sys,os
from typing import Dict, List, Any, Callable
import gui_workspace,gui_dataEditor
import utils_dlfFWD,csem_inv
from concurrent.futures import ProcessPoolExecutor
import shutil
import numpy as np
from scipy.ndimage import median_filter

# 预先注册所有可用函数
REGISTERED_FUNCTIONS = {}

def register(name):
    def decorator(func):
        REGISTERED_FUNCTIONS[name] = func
        return func
    return decorator

@register("split_lines_v1")
def run_split_lines(input_data: List[ATEMData], split_outDirPath: str, *, callBack: Callable=None, workspace: gui_workspace.Workspace=None, **kwargs):
    """
    分割原始数据，得到多条测线的数据
    callback: 进度回调函数 (progress: float, message: str)
    """
    print(f"(split_lines_v1): 输入数据数量:{len(input_data)}")
    print(f"input_data:{input_data}, type:{type(input_data)}")
    print(f"callBack:{callBack}, type:{type(callBack)}")
    # 创建输出目录
    if not os.path.exists(split_outDirPath):
        os.makedirs(split_outDirPath)

    # 计算总工作量
    total_lines = sum(len(set(item.data['Line,(num)'].values)) for item in input_data)
    processed_lines = 0
    success = True
    splitsPath=[]
    for dataItem in input_data:
        pd_data = dataItem.data
        line_cols = pd_data['Line,(num)'].values
        lineColumnsSet = set(line_cols)
        
        for line in lineColumnsSet:
            lineData = pd_data[pd_data['Line,(num)'] == line]
            linePath = os.path.join(split_outDirPath, f"{line}.txt")
            splitsPath.append(linePath)
            if gui_utls.save_ATEM_raw_data(linePath, lineData) == "error":
                success = False
                msg = f"(split_lines_v1): name:{line}, 分割失败"
                if callBack:
                    callBack(processed_lines / total_lines, msg)  # 进度0-1
                else:
                    print(msg)
            else:
                processed_lines += 1
                progress = processed_lines / total_lines  # 0.0-1.0
                msg = f"(split_lines_v1): {line} 完成, 保存到: {linePath}"
                if callBack:
                    callBack(progress, msg)
                else:
                    print(msg)
    print(f"(split_lines_v1): 分割完成, status:{success}")

    # 添加到工作区
    for file_path in splitsPath:
        display_name = os.path.basename(file_path).split(".")[0]
        # shutil.copy(file_path, workspace.path)
        workspace.add_raw_data(file_path, display_name, auto_save=True)
    return success


@register("atem_inversion1D_v1")
def run_atem_inversion1D(callBack: Callable=None, workspace: gui_workspace.Workspace=None, **kwargs):
    """
    把输入数据 input_data
    callback: 进度回调函数 (progress: float, message: str)
    """
    def _print(progress, msg):
        if callBack:
            callBack(progress, msg)
            print(f"{progress}%",msg)
        else:
            print(f"{progress}%",msg)
    #重命名
    params_dict = kwargs
    #================================================================
    import gui_simpeg1Dinv
    import multiprocessing
    import simpeg.electromagnetics.time_domain as tdem
    multiprocessing.freeze_support()  # 添加这一行
    #================================================================

    #获取时间
    for key, value in kwargs.items():
        msg = f"key: {key}, value: {value}"
        _print(0, msg)

    inATEMdataList = params_dict['input_data']
    _print(0, f"(atem_inversion1D_v1): 输入数据数量:{len(inATEMdataList)}")
    hm_usedCoulmn_dict = params_dict['system_hm_usedCoulmn']
    lm_usedCoulmn_dict = params_dict['system_lm_usedCoulmn']

    hm_usedCoulmn = slice(hm_usedCoulmn_dict['start'], hm_usedCoulmn_dict['stop'], hm_usedCoulmn_dict['step'])
    lm_usedCoulmn = slice(lm_usedCoulmn_dict['start'], lm_usedCoulmn_dict['stop'], lm_usedCoulmn_dict['step'])
    _print(0, f"(atem_inversion1D_v1): hm_usedCoulmn:{hm_usedCoulmn}, lm_usedCoulmn:{lm_usedCoulmn}")
    #模型每一层的厚度
    layer_thicknesses = params_dict['model_layer_thicknesses']
    modColumn = [f"mod_{idx},({thick})" for idx, thick in enumerate(layer_thicknesses)]
    modColumn.append(f"mod_{len(layer_thicknesses)},({layer_thicknesses[-1]})")
    
    #层数量
    n_layers = len(layer_thicknesses) + 1  # Number of layers
    _print(0, f"(atem_inversion1D_v1): 模型长度:{n_layers}, 最大反演深度:{np.sum(layer_thicknesses)} m")
    #反演参数
    linesCount = len(inATEMdataList)
    for i, dataItem in enumerate(inATEMdataList):
        outfilename = os.path.join(params_dict['io_inv_file_dir_out'],
            f"{dataItem.name.split('.')[0]}_{params_dict['io_inv_file_name_suffix']}.txt"
        )
        _print(i/linesCount, f"(atem_inversion1D_v1): 开始反演:{dataItem.name}, 输出文件:{outfilename}")
        hm_times = dataItem.hm_times[hm_usedCoulmn]
        lm_times = dataItem.lm_times[lm_usedCoulmn]
        hm_keys = dataItem.hm_columns[hm_usedCoulmn]
        lm_keys = dataItem.lm_columns[lm_usedCoulmn]
        reHm_columns = [f"re{col}" for col in hm_keys]
        reLm_columns = [f"re{col}" for col in lm_keys]

        hm_waveform_on = params_dict['system_hm_ramp_on']
        hm_waveform_off = params_dict['system_hm_ramp_off']
        lm_waveform_on = params_dict['system_lm_ramp_on']
        lm_waveform_off = params_dict['system_lm_ramp_off']
        hm_waveform = tdem.sources.TrapezoidWaveform(ramp_on=np.r_[hm_waveform_on], ramp_off=np.r_[hm_waveform_off])
        lm_waveform = tdem.sources.TrapezoidWaveform(ramp_on=np.r_[lm_waveform_on], ramp_off=np.r_[lm_waveform_off]) #三角波也当作梯形波处理


        #把数据做叠加提高稳定性
        _print(i/linesCount, f"(atem_inversion1D_v1): 叠加数据")
        data_pd_overlap = gui_utls.overlap_ATEM_raw_data(dataItem.data, overlap_num=params_dict['overlap_obs_data_num'])
        _print(i/linesCount, f"(atem_inversion1D_v1): 叠加数据,完成")
        Ralt = data_pd_overlap['Ralt,(m)'].to_numpy()
        lon = data_pd_overlap['lon,(DEG.MM.SS.SS)'].to_numpy()
        lat = data_pd_overlap['lat,(DEG.MM.SS.SS)'].to_numpy()
        utmx = data_pd_overlap['utmx,(m)'].to_numpy()
        utmy = data_pd_overlap['utmy,(m)'].to_numpy()
        glat = data_pd_overlap['galt,(m)'].to_numpy()
        hm_current = data_pd_overlap['current,(A)'].to_numpy()
        hm_response = -1.0*1e-9*data_pd_overlap[hm_keys].to_numpy() # nT/s => T/s
        lm_current = data_pd_overlap['current_small,(A)'].to_numpy()
        lm_response = -1.0*1e-9*data_pd_overlap[lm_keys].to_numpy() # nT/s => T/s

        _print(i/linesCount, f"(atem_inversion1D_v1): 预先反演一组模型,作为参考模型")
        #预先反演一组模型
        args_list = []
        params_dict_for_line = params_dict.copy()
        params_dict_for_line['hm_times'] = hm_times
        params_dict_for_line['lm_times'] = lm_times
        params_dict_for_line['hm_waveform'] = hm_waveform
        params_dict_for_line['lm_waveform'] = lm_waveform

        if False:
            ref_mod_num = 15 # 越多，背景模型越多，太少可能出问题，太多又没意义
            ref_log_models = np.zeros((Ralt.shape[0], n_layers))
            block_size = int(Ralt.shape[0]/ref_mod_num)
            block_size += 1 if Ralt.shape[0]%ref_mod_num else 0
            for i in range(ref_mod_num):
                st_pt = i*block_size
                ed_pt = min((i+1)*block_size, Ralt.shape[0])
                ralt_mean = np.atleast_1d(np.mean(Ralt[st_pt:ed_pt]))
                hm_current_mean = np.atleast_1d(np.mean(hm_current[st_pt:ed_pt]))
                lm_current_mean = np.atleast_1d(np.mean(lm_current[st_pt:ed_pt]))
                hm_data_mean = np.mean(hm_response[st_pt:ed_pt], axis=0)[np.newaxis, :]
                lm_data_mean = np.mean(lm_response[st_pt:ed_pt], axis=0)[np.newaxis, :]

                ref_lg_model = np.log(1./params_dict_for_line['model_rho_back'])*np.ones(n_layers)[np.newaxis, :]
                args_list.append((params_dict_for_line, 
                                hm_data_mean, lm_data_mean, ralt_mean, 
                                hm_current_mean, lm_current_mean,
                                ref_lg_model, n_layers))
            
            #获取cpu核心数量
            num_process = multiprocessing.cpu_count()-2
            num_process = min(num_process, params_dict['inv_formalInv_num_process'])
            _print(i/linesCount, f"(atem_inversion1D_v1): 使用{num_process}个cpu进行预反演")
            with multiprocessing.Pool(processes=num_process) as pool:
                # ref_lgSigma_results_tuple = pool.map(inv_process_wrapper, args_list)
                all_results = pool.map(
                    gui_simpeg1Dinv.inv_process_wrapper, args_list)
                # 5. 合并结果
                model_blocks = [res[0] for res in all_results]
                lm_data_blocks = [res[1] for res in all_results]
                hm_data_blocks = [res[2] for res in all_results]
                rms_blocks = [res[3] for res in all_results]
                noise_blocks = [res[4] for res in all_results]
        
            #将ref_results 的维度扩展到 Ralt.shape[0]
            for i, model in enumerate(model_blocks):
                st_pt = i*block_size
                ed_pt = min((i+1)*block_size, Ralt.shape[0])
                ref_log_models[st_pt:ed_pt, :] = np.ones((ed_pt-st_pt, 1))@model.reshape(1, n_layers)
            

        #正式反演
        chunk_size = 1 # num_process
        # # 创建参数列表
        num_process = multiprocessing.cpu_count()-2
        num_process = min(num_process, params_dict['inv_formalInv_num_process'])
        _print(i/linesCount, f"(atem_inversion1D_v1): 使用{num_process}个cpu进行正式反演")
        args_list = []
        results_all = np.zeros((Ralt.shape[0], n_layers))
        for start in range(0, Ralt.shape[0], chunk_size):
            end = min(start + chunk_size, Ralt.shape[0])
            ralt_chunk = Ralt[start:end]
            hm_data_chunk = hm_response[start:end]
            lm_data_chunk = lm_response[start:end]
            hm_current_chunk = hm_current[start:end]
            lm_current_chunk = lm_current[start:end]
            # ref_log_models_chunk =ref_log_models[start:end]
            ref_log_models_chunk = np.log(1./params_dict_for_line['model_rho_back'])*np.ones(n_layers)[np.newaxis, :]
            args_list.append((params_dict_for_line,
                              hm_data_chunk,lm_data_chunk, ralt_chunk, 
                              hm_current_chunk, lm_current_chunk,
                              ref_log_models_chunk, n_layers))
        with multiprocessing.Pool(processes=num_process) as pool:
            # 使用多进程计算每个接收点的电磁场
            all_results = pool.map(gui_simpeg1Dinv.inv_process_wrapper, args_list)
            # 5. 合并结果
            model_blocks = [res[0] for res in all_results]
            lm_data_blocks = [res[1] for res in all_results]
            hm_data_blocks = [res[2] for res in all_results]
            rms_blocks = [res[3] for res in all_results]
            noise_blocks = [res[4] for res in all_results]

            results_logSigma = np.vstack(model_blocks)
            reCover_lmData = np.vstack(lm_data_blocks)
            reCover_hmData = np.vstack(hm_data_blocks)
            RMS_all = np.concatenate(rms_blocks)
            noise_all = np.concatenate(noise_blocks)
            results_all = 1.0/np.exp(results_logSigma)
        
        out_put_df = pd.DataFrame(results_all)
        out_put_df.columns=modColumn
        out_put_df.insert(0, 'noise,(num)', noise_all)
        out_put_df.insert(0, 'RMS,(num)', RMS_all)
        reCover_hmData_pd = pd.DataFrame(reCover_hmData*1e9, columns=reHm_columns) # T/s => nT/s
        reCover_lmData_pd = pd.DataFrame(reCover_lmData*1e9, columns=reLm_columns) # T/s => nT/s
        out_DataFrame = pd.concat([data_pd_overlap, out_put_df, reCover_hmData_pd, reCover_lmData_pd], axis=1)
        
        if gui_utls.save_ATEM_raw_data(outfilename, out_DataFrame) == "error":
            _print(0, f"保存文件失败: {outfilename}")
            return False
        display_name = os.path.basename(outfilename).split(".")[0]
        workspace.add_raw_data(outfilename, display_name=display_name, auto_save=True)
        #log 一些信息
        _print(i/linesCount, f"反演完成，结果保存到{outfilename}")
    return True


@register("atem_inversion1D_v2")
def run_atem_inversion1D_v2(callBack: Callable=None, workspace: gui_workspace.Workspace=None, **kwargs):
    """
    把输入数据 input_data
    callback: 进度回调函数 (progress: float, message: str)
    """
    def _print(progress, msg):
        if callBack:
            callBack(progress, msg)
            print(f"{progress}%",msg)
        else:
            print(f"{progress}%",msg)
    #重命名
    params_dict = kwargs
    #================================================================
    import gui_simpeg1Dinv
    import multiprocessing
    import simpeg.electromagnetics.time_domain as tdem
    multiprocessing.freeze_support()  # 添加这一行
    #================================================================

    inATEMdataList = params_dict['input_data']
    _print(0, f"(ATEM1DINV): 输入数据数量:{len(inATEMdataList)}")
    hm_usedCoulmn_dict = params_dict['system_hm_usedCoulmn']
    lm_usedCoulmn_dict = params_dict['system_lm_usedCoulmn']

    hm_usedCoulmn = slice(hm_usedCoulmn_dict['start'], hm_usedCoulmn_dict['stop'], hm_usedCoulmn_dict['step'])
    lm_usedCoulmn = slice(lm_usedCoulmn_dict['start'], lm_usedCoulmn_dict['stop'], lm_usedCoulmn_dict['step'])
    _print(0, f"(ATEM1DINV): hm_usedCoulmn:{hm_usedCoulmn}, lm_usedCoulmn:{lm_usedCoulmn}")
    #模型每一层的厚度
    layer_thicknesses = params_dict['model_layer_thicknesses']
    outModColumns = [f"mod_{idx},({thick})" for idx, thick in enumerate(layer_thicknesses)]
    outModColumns.append(f"mod_{len(layer_thicknesses)},({layer_thicknesses[-1]})")
    
    #两个波形的信息
    hm_waveform_on  = params_dict['system_hm_ramp_on']
    hm_waveform_off = params_dict['system_hm_ramp_off']
    lm_waveform_on  = params_dict['system_lm_ramp_on']
    lm_waveform_off = params_dict['system_lm_ramp_off']
    radius          = params_dict['system_radius']       #发射线圈半径 m
    n_turns         = params_dict['system_n_turns']      #发射线圈匝数 m

    #层数量
    n_layers = len(layer_thicknesses) + 2  # Number of layers, thickness 少了空气层和最下面的层，都是infty的厚度
    _print(0, f"(ATEM1DINV): 模型长度:{n_layers}, 最大反演深度:{np.sum(layer_thicknesses)} m")


    _print(0, f"(ATEM1DINV): 定义波形")
    #定义LM,和HM信号
    lm_waveform_nodes = np.linspace(lm_waveform_on[0], 0, 1001) #波形采样时间
    hm_waveform_nodes = np.linspace(hm_waveform_on[0], 0, 1001) #波形采样时间

    #定义梯形波波形
    lmAmpFct = get_unitAmpFct(lm_waveform_on, lm_waveform_off)
    hmAmpFct = get_unitAmpFct(hm_waveform_on, hm_waveform_off)

    _print(0, f"(ATEM1DINV): 初始化模型参数")
    #定义反演类对象
    epermV=epermH=np.ones(n_layers)
    epermV[0]=0.0
    epermH[0]=0.0
    mpermV=mpermH=np.ones(n_layers)
    sigma = np.ones(n_layers)*0.01
    
    depth = np.r_[0,np.cumsum(layer_thicknesses)]
    print(f"depth:{depth}, len(depth):{len(depth)}, n_layers:{n_layers}")
    print(f"layer_thicknesses:{layer_thicknesses}, len(layer_thicknesses):{len(layer_thicknesses)}")
    print(f"outModColumns:{outModColumns}")

    #反演参数
    enableDualWaveform =True

    linesCount = len(inATEMdataList)
    ProgressBar_dLine = 1.0/linesCount

    for idFile, dataItem in enumerate(inATEMdataList): #遍历所有的输入数据
        currentProcess = idFile*ProgressBar_dLine

        print(f"dataItem:{dataItem}, type:{type(dataItem)}")
        hm_times        = dataItem.hm_times[hm_usedCoulmn]                 #数据采集时间
        lm_times        = dataItem.lm_times[lm_usedCoulmn]                 #数据采集时间
        hm_keys         = dataItem.hm_columns[hm_usedCoulmn]
        lm_keys         = dataItem.lm_columns[lm_usedCoulmn]
        reHm_columns    = [f"re{col}" for col in hm_keys]
        reLm_columns    = [f"re{col}" for col in lm_keys]

        signalLM={"nodes":  lm_waveform_nodes,
                "ampFct": lmAmpFct,
                "amplitudes": lmAmpFct(lm_waveform_nodes),
                "signal": 0, # : 0: Impulse(dH/dt), 1: step-on, -1: step-off
                "time" :  lm_times,
                "nquad": 3}
        signalHM={
            "nodes":  np.linspace(-2.35e-3, 0, 1001), #波形采样时间
            "ampFct": hmAmpFct,
            "amplitudes": hmAmpFct(np.linspace(-2.35e-3, 0, 1001)), #波形幅值
            "signal": 0, #计算什么时间域响应, 0: Impulse(dH/dt), 1: step-on, -1: step-off
            "time" :  hm_times,
            "nquad": 3#积分点数(目前没啥意义)
            }
        

        #若不启用双波则只用信号更好的HM
        times =  np.r_[lm_times, hm_times] 
        reBuildColumns = reLm_columns+reHm_columns
        if not enableDualWaveform:
            signalLM = signalHM
            signalHM = None
            times    = hm_times
            reBuildColumns = reHm_columns

        ATEM1DINV = csem_inv.LayeredEM(src=[15,0,-50], rec=[15,0,-50], depth=depth, freqtime=times, ab=62, sigmaH=sigma, sigmaV=sigma, epermH=epermH, epermV=epermV, mpermH=mpermH, mpermV=mpermV, signal=0) #这里的信息之后会更新,随便设置的没啥意义
        
        outfilename = os.path.join(params_dict['io_inv_file_dir_out'],
            f"{dataItem.name.split('.')[0]}_{params_dict['io_inv_file_name_suffix']}.txt"
        )
        _print(currentProcess, f"(atem_inversion1D_v2): 开始反演:{dataItem.name}, 输出文件:{outfilename}")

        #把数据做叠加提高稳定性


        _print(currentProcess, f"(ATEM1DINV): 叠加数据")
        data_pd_overlap = gui_utls.overlap_ATEM_raw_data(dataItem.data, overlap_num=params_dict['overlap_obs_data_num'])
        _print(currentProcess, f"(ATEM1DINV): 叠加数据,完成")
        hm_response = data_pd_overlap[hm_keys].to_numpy()
        lm_response = data_pd_overlap[lm_keys].to_numpy()
        hm_mask     = np.zeros_like(hm_response)
        lm_mask     = np.zeros_like(lm_response)
        if dataItem.maskEnabled:
            #若是这个数据中带有mask, 则这里单独利用mask数据重新做叠加.
            #之后替换 obsResp
            _print(currentProcess, f"(ATEM1DINV): 叠加数据,启用mask")
            (_lm_data, _lm_mask), (_hm_data, _hm_mask) = dataItem.getMaskedData()
            lm_response, lm_mask = overlap_ATEM_data_with_mask(_lm_data, _lm_mask, overlap_num=params_dict['overlap_obs_data_num'])
            hm_response, hm_mask = overlap_ATEM_data_with_mask(_hm_data, _hm_mask, overlap_num=params_dict['overlap_obs_data_num'])
            #数据维度#nRec,nCh# 现在需要在nRec上做叠加, 
            _print(currentProcess, f"(ATEM1DINV): 叠加数据,完成mask, lm坏点:{np.count_nonzero(lm_mask)}, hm坏点:{np.count_nonzero(hm_mask)}")


        Ralt = data_pd_overlap['Ralt,(m)'].to_numpy()                #观测点高度
        lon = data_pd_overlap['lon,(DEG.MM.SS.SS)'].to_numpy()       #观测点经度
        lat = data_pd_overlap['lat,(DEG.MM.SS.SS)'].to_numpy()       #观测点纬度
        utmx = data_pd_overlap['utmx,(m)'].to_numpy()                #观测点x坐标
        utmy = data_pd_overlap['utmy,(m)'].to_numpy()                #观测点y坐标
        glat = data_pd_overlap['galt,(m)'].to_numpy()                #观测点海拔
        #响应信息
        hm_current = data_pd_overlap['current,(A)'].to_numpy()       #HM波电流峰值
        hm_response *= 1.0*1e-9                                     #HM响应, dBdt:  nT/s => T/s
        hm_response /= (4e-7*np.pi)                                  #dBdt => dH/dt

        lm_current = data_pd_overlap['current_small,(A)'].to_numpy() #LM波电流峰值
        lm_response *= 1.0*1e-9                                     #LM响应, dBdt: nT/s => T/s
        lm_response /= (4e-7*np.pi)                                  #dBdt => dH/dt

        obsResp     = np.hstack((lm_response, hm_response)) if enableDualWaveform else hm_response

        #行数不变，列数变成两者的和
        # obsStd      = 0.05*obsResp                                   #观测数据的标准差

        processBar_dPt = 1.0/obsResp.shape[0]
        sigmaInit = np.ones(n_layers-1)*0.01*1.01
        sigmaRef  = np.ones(n_layers-1)*0.01

        sigmaOut  = np.zeros((obsResp.shape[0], n_layers-1))   #预分配反演结果的空间
        yPredOut  = np.zeros_like(obsResp)                     #重建数据
        rhoOut    = np.zeros_like(sigmaOut)                     #预分配反演结果的空间
        rmsOut    = np.zeros((obsResp.shape[0], 1))            #预分配反演结果的空间
        print(f"rhoOut shape:    {rhoOut.shape}")           # 应该是 (nPt, nLayer)
        print(f"outModColumns:   {len(outModColumns)} 个")   # 应该等于 nLayer
        print(f"yPredOut shape:  {yPredOut.shape}")         # 应该是 (nPt, nTimeCh)
        print(f"reBuildColumns:  {len(reBuildColumns)} 个")  # 应该等于 nTimeCh
        enableParallel=True
        if enableParallel:
            _print(currentProcess, f"(atem_inversion1D_v2): 开始并行反演")
            # ---------- 构造任务列表 ----------
            tasks = []
            signalLM_receipt={"nodes":  lm_waveform_nodes,
                "waveform_on": lm_waveform_on,
                "waveform_off": lm_waveform_off,
                "amplitudes": lmAmpFct(lm_waveform_nodes),
                "signal": 0, # : 0: Impulse(dH/dt), 1: step-on, -1: step-off
                "time" :  lm_times,
                "nquad": 3}
            signalHM_receipt={
                "nodes":  np.linspace(-2.35e-3, 0, 1001), #波形采样时间
                "waveform_on": hm_waveform_on,
                "waveform_off": hm_waveform_off,
                "amplitudes": hmAmpFct(np.linspace(-2.35e-3, 0, 1001)), #波形幅值
                "signal": 0, #计算什么时间域响应, 0: Impulse(dH/dt), 1: step-on, -1: step-off
                "time" :  hm_times,
                "nquad": 3#积分点数(目前没啥意义)
                }
            for idRow in range(obsResp.shape[0]):
                tasks.append((
                    idRow,               # 0
                    obsResp[idRow],      # 1
                    Ralt[idRow],         # 2
                    lm_current[idRow],   # 3
                    hm_current[idRow],   # 4
                    depth, times,        # 5,6
                    sigmaInit, sigmaRef, # 7,8
                    sigma,               # 9
                    epermH, epermV, mpermH, mpermV,  # 10,11,12,13
                    signalLM_receipt, signalHM_receipt,  # 14,15
                    enableDualWaveform,  # 16
                    radius, n_turns,      # 17,18
                    lm_mask[idRow], hm_mask[idRow],     # 19,20
                ))
            # ---------- 并行执行 ----------
            # max_workers 建议设成你的物理核心数，留一个给系统
            # 例如 8 核 CPU 设 6~7
            n_workers = 12  
            with ProcessPoolExecutor(max_workers=n_workers) as executor:
                # map 会按 tasks 顺序返回结果，不用担心乱序
                results = list(executor.map(invert_one_point, tasks))

            # ---------- 回填结果 ----------
            for idRow, sigmaIdRow, rmsIdRow, yPred in results:
                sigmaOut[idRow] = sigmaIdRow
                rmsOut[idRow]   = rmsIdRow
                yPredOut[idRow] = yPred
            currentProcess += ProgressBar_dLine #反演完了更新进度条
        else:
            _print(currentProcess, f"(atem_inversion1D_v2): 开始串行反演")
            for idRow in range(obsResp.shape[0]):
                currentProcess += processBar_dPt
                yObs    = obsResp[idRow] #观测数据
                yStd    = 0.05*yObs     #观测数据的标准差
                amptiLM = 2*np.pi*radius*n_turns*lm_current[idRow] #LM波的峰值(A),最终的正演响应会乘上这个数值,有时候用来修正数据的
                amptiHM = 2*np.pi*radius*n_turns*hm_current[idRow] #HM波的峰值(A),最终的正演响应会乘上这个数值,有时候用来修正数据的
                src     = [radius, 0.0, -np.abs(Ralt[idRow])] #正演时的源位置, x轴上y方向的源 b=2
                rec     = [0,        0, -np.abs(Ralt[idRow])] #正演时的接收位置(正中心), z方向磁场, a=6

                # print(f"yObs : {[f"{item:.3f}" for item in yObs]}")
                
                ATEM1DINV.setSrc(src)
                ATEM1DINV.setRec(rec)
                
                ATEM1DINV.appliedWaveform(signalLM=signalLM, signalHM=signalHM)
                if enableDualWaveform:
                    ATEM1DINV.setAmptitude(amptiLM=amptiLM, amptiHM=amptiHM)
                else:
                    ATEM1DINV.setAmptitude(amptiLM=amptiHM, amptiHM=None)
                #正式反演
                _print(currentProcess, f"(atem_inversion1D_v2): Line:{idFile}, Point:{idRow}, 开始反演...")
                sigmaIdRow,rmsIdRow = ATEM1DINV.inversion(yObs, yStd, sigmaInit, sigmaRef, ratio=1e-6, tol=1e-3, maxIter=20)
                sigmaOut[idRow] = sigmaIdRow
                rmsOut[idRow]   = rmsIdRow
                yPred           = ATEM1DINV.eval(sigmaIdRow)
                # print(f"yPred: {[f"{item:.3f}" for item in yPred]}")
                yPredOut[idRow] = yPred
                _print(currentProcess, f"(atem_inversion1D_v2): Line:{idFile}, Point:{idRow}, 反演完成:{rmsIdRow}")

        
        rhoOut = 1.0/sigmaOut
        yPredOut   = (4e-7*np.pi)*yPredOut*1e9 # dHdt=>dBdt(T/s) => dBdt(nT/s)
        out_put_df = pd.DataFrame(rhoOut, columns=outModColumns)
        out_put_df.insert(0, 'RMS,(num)', rmsOut)
        out_put_df.insert(0, 'Ralt,(m)', Ralt)
        reBuild_pd = pd.DataFrame(yPredOut, columns=reBuildColumns)
        out_DataFrame = pd.concat([data_pd_overlap, out_put_df, reBuild_pd], axis=1)
        if gui_utls.save_ATEM_raw_data(outfilename, out_DataFrame) == "error":
            _print(currentProcess, f"保存文件失败: {outfilename}")
            return False
        display_name = os.path.basename(outfilename).split(".")[0]
        workspace.add_raw_data(outfilename, display_name=display_name, auto_save=True)
        #log 一些信息
        _print(currentProcess, f"反演完成，结果保存到{outfilename}")


    return True


# ============================================================
# 获取梯形波的波形，封装成静态函数
# ============================================================
def get_unitAmpFct(waveform_on, waveform_off):
    """
    获取梯形波的波形
    """
    def _ampFct(waveTimes):
        return  utils_dlfFWD.get_waveform_of_trapezoid(waveTimes, waveform_on, waveform_off, 1.0) #电流峰值设置为0.0
    return _ampFct

# ============================================================
# 把单个测点的反演逻辑包成纯函数，
# run_atem_inversion1D_v2 的子程序
# 所有参数都通过 args 传进来，不在全局变量里读
# ============================================================
def invert_one_point(args):
    """
    args 元组顺序必须和下面 tasks 的 append 顺序一致
    """
    (idRow, yObsIn, Ralt_i, lm_i, hm_i,
    depth, timesIn, sigmaInit, sigmaRef,
    sigma, epermH, epermV, mpermH, mpermV,
    signalLM_r, signalHM_r, enableDualWaveform,
    radius, n_turns, lmMask, hmMask) = args

    lmAmpFct = get_unitAmpFct(signalLM_r['waveform_on'], signalLM_r['waveform_off'])
    hmAmpFct = get_unitAmpFct(signalHM_r['waveform_on'], signalHM_r['waveform_off'])
    signalLM_r['ampFct'] = lmAmpFct
    signalHM_r['ampFct'] = hmAmpFct
    lm_timesIn = signalLM_r['time']
    hm_timesIn = signalHM_r['time']

    # ---- 构造源、接收、振幅（和原来一模一样）----
    src = [radius, 0.0, -np.abs(Ralt_i)]
    rec = [0.0,   0.0, -np.abs(Ralt_i)]
    amptiLM = 2 * np.pi * radius * n_turns * lm_i
    amptiHM = 2 * np.pi * radius * n_turns * hm_i

    #根据 lmMask 和 hmMask 重新设置times
    if enableDualWaveform:
        times_mask = np.r_[lmMask, hmMask]
        times      = timesIn[times_mask == 0]   #只保留 mask 为 0（有效）的时间道
        yObs       = yObsIn[times_mask == 0]    #只保留 mask 为 0（有效）的时间道的观测数据
        lm_times   = lm_timesIn[lmMask == 0]    #只保留 mask 为 1（无效）的时间道
        hm_times   = hm_timesIn[hmMask == 0]
        signalLM_r['time'] = lm_times
        signalHM_r['time'] = hm_times
        
    else:
        times_mask = np.r_[hmMask]
        times = timesIn[times_mask == 0]
        yObs  = yObsIn[times_mask == 0]
        hm_times   = hm_timesIn[hmMask == 0]
        signalHM_r['time'] = hm_times

    # ---- 在 worker 进程内部重新创建实例（关键！）----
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

    # ---- 反演 ----
    yStd = 0.05 * yObs
    sigmaIdRow, rmsIdRow = inv.inversion(
        yObs, yStd, sigmaInit, sigmaRef,
        ratio=1e-6, tol=1e-3, maxIter=20
    )

    #切换时间为输入的时间
    inv.setFreqtime(timesIn) 
    if enableDualWaveform:#重新appliedWaveform
        signalLM_r['time'] = lm_timesIn
        signalHM_r['time'] = hm_timesIn
        inv.appliedWaveform(signalLM=signalLM_r, signalHM=signalHM_r)
    else:
        signalHM_r['time'] = hm_timesIn
        inv.appliedWaveform(signalLM=signalHM_r, signalHM=None)

    #正演出在timesIn上的结果
    yPred = inv.eval(sigmaIdRow)

    # 只返回可序列化的裸数据
    return idRow, sigmaIdRow, rmsIdRow, yPred

@register("mask_invalid_v1")
def mask_invalid_v1(callBack: Callable=None, workspace: gui_workspace.Workspace=None, **kwargs):
    """
    把ATEM数据预处理:
    1. 时间序列应该被平滑后再进行反演处理，不然很多质量很差的数据根本无法反演也根本不切实际
    参数:
        data_pd: pandas.DataFrame, 包含本测点数据的DataFrame, 其中columns应该是复合的名称和单位，例如:
                'Line,(num)','Ralt,(m)',
    """
    #输入数据可能不是List[ATEMData]，而是一个单独的ATEMData，因此需要进行判断
    ATEMDataItem = kwargs['input_data']
    outFilePath  = kwargs['outDirPath']
    os.makedirs(outFilePath) if not os.path.exists(outFilePath) else None
    ATEMDataItem = [ATEMDataItem] if not isinstance(ATEMDataItem, list) else ATEMDataItem        
    
    for idx,atemData in enumerate(ATEMDataItem):
        
        saveFileName = f"{atemData.name}.npz"
        savePath = os.path.join(outFilePath, saveFileName)
        print(f"第{idx}个数据开始预处理..., dataname:{atemData.name}, savePath:{savePath}")

        #测试用，首先绘制一下当前的图像,横轴是数据的行号, 纵轴是数据的值，采用semilogy
        dataSet = atemData.get_time_series(None) #输入None表示获取全部数据
        (hmTimes, hmData),(lmTimes, lmData) = dataSet
        lmData, flag, anchor = atem_denoise_v3(lmData, lmTimes, 
                                      spatial_window=5, 
                                      mad_factor=3.5,
                                      diff_std_threshold=0.8)
        hmData, flag, anchor = atem_denoise_v3(hmData, hmTimes, 
                                      spatial_window=5, 
                                      mad_factor=3.5,
                                      diff_std_threshold=0.8)
        accepted, masks = gui_dataEditor.ATEMMultiMomentDialog.edit_masks(
            [hmData, lmData],
            [hmTimes, lmTimes],
            labels=['大磁矩(HM)', '小磁矩(LM)']
        )
        if accepted:
            hm_mask, lm_mask = masks
            print(f"大磁矩坏点数: {hm_mask.sum()}, 小磁矩坏点数: {lm_mask.sum()}")

        # 保存masks到指定路径
        np.savez(savePath, lm_times=lmTimes, lm_data=lmData, lm_mask=lm_mask, 
                 hm_times=hmTimes, hm_data=hmData, hm_mask=hm_mask)
        
        #增加数据到workspace中
        atemData.set_mask_file(savePath)
        workspace.update_raw_data(atemData.name, atemData.path, atemData.maskPath)
        if False: #测试用
            dataSet = np.load(savePath)
            lmTimes, lmData, lm_mask, hmTimes, hmData, hm_mask = dataSet['lm_times'], dataSet['lm_data'], dataSet['lm_mask'], dataSet['hm_times'], dataSet['hm_data'], dataSet['hm_mask']
    return True

def atem_denoise_v3(data, times, spatial_window=5, mad_factor=3.0,
                    diff_std_threshold=0.8, anchor_min_width=3):
    """
    基于对数差分（衰减率）空间一致性的 ATEM 去噪。
    
    Parameters
    ----------
    data : (nRec, nChannel) ndarray
    times : (nChannel,) 时间道中心时间（单位无所谓，只要单调增）
    spatial_window : int
        空间滑动窗口，建议 5~7（奇数）
    mad_factor : float
        Hampel 阈值，建议 3.0~4.0
    diff_std_threshold : float
        差分层空间标准差阈值。超过此值认为该层（如 LM 早期）整体不可靠
    anchor_min_width : int
        稳定锚点窗口最小宽度（通道数）
        
    Returns
    -------
    clean : (nRec, nChannel)
    flag : (nRec, nChannel) int
        0=正常, 1=原始值空间异常, 2=重建后修正, 3=差分不可靠被强制约束
    anchor : (left_ch, right_ch)
        使用的稳定锚点通道索引范围
    """
    nRec, nCh = data.shape
    clean     = data.copy().astype(float)           #清洗数据预分配
    flag      = np.zeros_like(data, dtype=int)      #标记数据做了什么处理
    anchor    = (0, nCh-1)                         #稳定锚点, 默认全通道都是好数据
    anchor_left_ch, anchor_right_ch = anchor

    # ========== 0. 去除无效数据(负数,通过插值把负数补全) ==========
    data_std = np.std(data, axis=0)
    data_mean = np.mean(data, axis=0)
    data_normlized = np.abs(data - data_mean) / data_std

    invalid_nega = data_normlized >=2.5
    # invalid_nega = data <= 0                   #数据中有负数，需要进行处理

    flag[invalid_nega] +=1                      #标记数据中有负数

    # 用于插值, 数据的行列坐标,
    row_axis = np.arange(nRec)       #行对应测点位置，认为均匀分布的.
    col_axis = np.log(times)         #列对应时间，应在对数尺度分析
    row_grid = row_axis[:, np.newaxis] + np.zeros_like(col_axis)[np.newaxis, :]
    col_grid = np.zeros_like(row_axis)[:, np.newaxis] + col_axis[np.newaxis, :]

    #生成已有的表现良好的数据
    data_clean = data.copy()
    valid_data = data_clean[~invalid_nega]
    valid_row_axis = row_grid[~invalid_nega]
    valid_col_axis = col_grid[~invalid_nega]
    valid_Xobs = np.column_stack((valid_row_axis, valid_col_axis))
    
    #非法的数据进行插值补充
    unval_row_axis = row_grid[invalid_nega]
    unval_col_axis = col_grid[invalid_nega]
    unval_Xpred = np.column_stack((unval_row_axis, unval_col_axis))

    from scipy.interpolate import RBFInterpolator
    interpolator = RBFInterpolator(valid_Xobs, valid_data, neighbors=50)
    recov_data = interpolator(unval_Xpred)
    data_clean[invalid_nega] = recov_data

    print(f"(atem_denoise_v3): 插值补充完成,unvalXpred:{unval_Xpred.shape}, dataClean.max={data_clean.max()}, dataClean.min={data_clean.min()}")

    # ========== 0. 去除无效数据(负数,通过插值把负数补全) ==========
    # 记录原始非正数位置（<=0 的都视为无效，因为 0 取 log 也会出问题）
    invalid = data <= 0                         # 原始无效位置
    flag[invalid] = 1                           # 标记原始无效位置

    for idCh in range(nCh):
        valid = ~invalid[:, idCh]      # 该列中有效的（正数）位置
        if not valid.any():
            continue                   # 整列都坏，无法插值，保持原样
        idx_all = np.arange(nRec)
        idx_valid = idx_all[valid]
        val_valid_log = np.log10(clean[valid, idCh])  # 已知值
        
        # 对无效位置（非正数）做线性插值
        clean[~valid, idCh] = np.power(10, np.interp(idx_all[~valid], idx_valid, val_valid_log))

    clean_data = clean


    return clean_data, flag, (anchor_left_ch, anchor_right_ch)


def overlap_ATEM_data_with_mask(data, mask, overlap_num=10):
    """
    重叠ATEM数据和mask,数据的维度为(nRec, nCh)
    做数据的叠加处理, 每 overlap_num 个点叠加成一个点
    若是需要迭代的 overlap_num 个点中有一些mask标明其是无效点, 那么叠加式使用剩下的点叠加, mask标记为有效
    若是需要叠加的点全部为无效点，那么叠加后的数据mask标记为无效
    Parameters
    ----------
    _hm_data : np.ndarray
        重叠后的数据
    _hm_mask : np.ndarray
        重叠后的mask
    """
    nRec, nCh = data.shape
    outNRec = nRec // overlap_num
    outNRec += 1 if nRec % overlap_num != 0 else 0

    outData = np.zeros((outNRec, nCh))
    outMask = np.zeros((outNRec, nCh))

    for i in range(outNRec):
        start = i * overlap_num
        end = min((i + 1) * overlap_num, nRec)
        
        chunk_data = data[start:end, :]   # (chunk_size, nCh)
        chunk_mask = mask[start:end, :]   # (chunk_size, nCh)
        
        for j in range(nCh):
            valid = (chunk_mask[:, j] == 0)  # True 表示有效点
            n_valid = np.count_nonzero(valid)
            
            if n_valid == 0:
                # 全部无效：mask 标记为无效（1）, 数据就先不管了吧
                outData[i, j] = np.mean(chunk_data[valid, j])
                outMask[i, j] = 1
            else:
                # 仅用有效点求平均，mask 标记为有效（0）
                outData[i, j] = np.mean(chunk_data[valid, j])
                outMask[i, j] = 0

    return outData, outMask



