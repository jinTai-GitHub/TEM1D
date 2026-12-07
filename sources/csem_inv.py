import empymod
import numpy as np
import layeredmod
import utils_gaussNewton
import utils_greenJacobi, utils_dlfFWD

"""
=====================================================================
修订记录 (与 C++ 移植版 octreeEM/src/forward/layeredmod.h 同步, 2026-09):
  【修订C】_eval()/jacobian_with_deriv() 透传 enforceGuard 参数到底层
      GreenLayered/GreenLayered_with_deriv (经 kwargs 配置, 默认 True):
      电场接收(ab 十位∈{1,2,3}) + 跨层 + 测点层 σ<1e-10 的配置在
      float64 下存在灾难性抵消, 底层默认抛 ValueError.
      注: 本模块 eval() 默认给第 0 层(空气)插入 σ=1e-20, 仅当
      【电场接收 + 源/测点不同层 + 测点位于空气层】时才会触发守卫——
      AEM 空气-空气同层配置 (含 σ=1e-20) 与磁场接收跨层均实测安全.
  【修订I】ECpatrialX() 修正为与 expSigma() 实现互洽的导数
      dSigma/dX = (maxSigma-minSigma)*exp(X); 旧版误用了 sigmoid 形式
      (b-a)*e^X/(1+e^X)^2 (与 expSigma 的实现 sigma=a+(b-a)*e^X 不
      匹配), 导致反演雅可比链 J = J1*J2 中的 J2 错误.
  【修订J】expSigma() 增加 X 截断 (clip 到 ±700) 防止 exp 溢出,
      对齐原 docstring 中 C++ 伪代码的饱和意图; |X|<700 时行为不变.
  【修订K】__init__/setSrc/setRec 中保存 check_SrcRec 返回的测点/源
      点数 (_nSrc/_nRec), 修复 nSrc/nRec 属性对 list 输入调用
      .shape[1] 报 AttributeError 的问题.
  【修订L】jacobian_with_deriv() 展平雅可比时改用 order='F', 与 eval()
      的 flatten(order='F') 保持一致; 旧版默认 C 序, nOff>1 时雅可比
      与观测数据错位.
=====================================================================
"""

class LayeredEM:
    def __init__(self, src, rec, depth, freqtime, ab, signal, signalLM=None, signalHM=None, **kwargs):
        # 这些参数保持为普通 Python 或 numpy 类型，但内部函数会转为 np
        self.depth      = np.asarray(depth, dtype=np.float64)
        self.signal     = signal
        self.signalLM   = signalLM
        self.signalHM   = signalHM
        self.amptiLM    = 1.0 #LM波的峰值(A),最终的正演响应会乘上这个数值,有时候用来修正数据的
        self.amptiHM    = 1.0 #HM波的峰值(A),最终的正演响应会乘上这个数值,有时候用来修正数据的
        self.src        = src #List变量
        self.rec        = rec #List变量
        self.freqtime   = np.asarray(freqtime, dtype=np.float64)   # 频率也可能是标量
        self.ab         = ab
        self.kwargs     = kwargs   # 例如介电常数等固定参数
        self.minSigma   = self.kwargs.get('minSigma', 5e-4)
        self.maxSigma   = self.kwargs.get('maxSigma', 1e-1)
        # 【修订C】跨层数值守卫开关, 透传给底层正演/雅可比 (默认 True)
        self.enforceGuard = self.kwargs.get('enforceGuard', True)
        #计算维度
        # 【修订K】保存标准化后的源/测点数, 供 nSrc/nRec 属性使用
        src3d,zSrc,idSrc =layeredmod.check_SrcRec(src,self.depth)
        rec3d,zRec,idRec =layeredmod.check_SrcRec(rec,self.depth)
        self._nSrc = src3d.shape[1]
        self._nRec = rec3d.shape[1]
    @property
    def nFreq(self):
        return len(self.freqtime)
    @property
    def nModel(self):
        return len(self.depth)
    @property
    def nData(self):
        return self.nSrc*self.nRec*self.nFreq
    @property
    def nSrc(self):
        return self._nSrc
    @property
    def nRec(self):
        return self._nRec
    def setSrc(self, src):
        self.src = src
        src3d,zSrc,idSrc =layeredmod.check_SrcRec(src, self.depth)
        self._nSrc = src3d.shape[1]
    def setRec(self, rec):
        self.rec = rec
        rec3d,zRec,idRec =layeredmod.check_SrcRec(rec, self.depth)
        self._nRec = rec3d.shape[1]

    def setAmptitude(self, amptiLM=1.0, amptiHM=1.0):
        self.amptiLM = amptiLM
        self.amptiHM = amptiHM

    def setFreqtime(self, freqtime):
        self.freqtime = freqtime

    def appliedWaveform(self, signalLM=None, signalHM=None):
        if signalLM is not None:
            self.signalLM = signalLM
            lmAmpFct = signalLM['ampFct']
            timesLM = signalLM['time']

            #可能只有一个波形输入
            self.signalHM = signalHM if signalHM is not None else None
            timesHM = signalHM['time'] if signalHM is not None else None
            hmAmpFct = signalHM['ampFct'] if signalHM is not None else None

            covMatLM, convMatHM, stepTimes, _, _ = layeredmod.appliedWaveform(signalLM, timesLM, lmAmpFct, signalHM, timesHM, hmAmpFct, dlf_Fourier = empymod.filters.Fourier().key_81_2009)
            self.covMatLM = covMatLM
            self.convMatHM = convMatHM #可能为None
            self.freqtime = stepTimes
            strPrint = "双波"if signalHM is not None else "单波"
            print(f"LayeredEM: 切换为{strPrint}全波形模式..., covMatLM: {covMatLM.shape}, convMatHM: {convMatHM.shape if convMatHM is not None else None}, stepTimes: {stepTimes.shape}")
        else:
            self.signalLM = None
            self.signalHM = None

    def setSigmaRange(self, minSigma, maxSigma):
        self.minSigma = minSigma
        self.maxSigma = maxSigma

    def logSigma(self, sigma):
        """做对数变换，施加上下限
        X = log((sigma - minSigma) / (maxSigma - minSigma))
        """
        return np.log((sigma - self.minSigma)) - np.log(self.maxSigma - self.minSigma)

    def expSigma(self, X):
        """逆变换
        sigma = minSigma + (maxSigma - minSigma) * np.exp(X)
        /*分子分母除以exp(x),极大时趋近于 b*/
        if(x>700) return b - (b - a)*std::exp(-x); /*分子分母除以exp(x),极大时趋近于 b*/
        else if(x<-700) return a + (b - a)*std::exp(x);
        else return (a + b*(std::exp(x)))/(1 + std::exp(x));

        【修订J】X 截断到 ±700 防止 exp 溢出 (对齐上方 docstring 的饱和意图);
        正常工作区间 |X|<<700, 截断不改变正常行为.
        """
        X = np.clip(np.asarray(X, dtype=np.float64), -700.0, 700.0)
        result = self.minSigma + (self.maxSigma - self.minSigma) * np.exp(X)
        return result

    def ECpatrialX(self, X):
        """
        计算sigma 对 X 的导数, 与 expSigma 的实现 sigma=a+(b-a)*exp(X) 互洽:
        out = (maxSigma - minSigma) * exp(X)

        【修订I】旧版误写为 (b-a)*exp(X)/(1+exp(X))^2 ——那是 sigmoid 形式
        sigma=(a+b*e^X)/(1+e^X) 的导数, 与 expSigma 的实现不匹配,
        导致反演雅可比链 J = J1 @ diag(J2) 中的 J2 错误.
        """
        X = np.clip(np.asarray(X, dtype=np.float64), -700.0, 700.0)
        return (self.maxSigma - self.minSigma) * np.exp(X)

    def _eval(self, sigma_vec, isFlatten=False):
        """纯函数，输入 rho_vec (np.array)，输出电场值 (np.array)"""
        # 由电阻率得到电导率
        sigmaH = sigma_vec
        sigmaV = sigma_vec   # 各向同性时相同，各向异性可分别处理
        epermH = self.kwargs.get('epermH', np.ones_like(sigma_vec))#从kwargs中获取参数
        epermV = self.kwargs.get('epermV', np.ones_like(sigma_vec))#从kwargs中获取参数
        mpermH = self.kwargs.get('mpermH', np.ones_like(sigma_vec))#从kwargs中获取参数
        mpermV = self.kwargs.get('mpermV', np.ones_like(sigma_vec))#从kwargs中获取参数
        epermH = np.asarray(epermH)
        epermV = np.asarray(epermV)
        mpermH = np.asarray(mpermH)
        mpermV = np.asarray(mpermV)
        # 如果只是用差分法的话, empymod更快
        freqtime = self.freqtime
        res = 1.0/np.asarray(sigma_vec)
        # xdirect=None 计算二次场
        # EMField = empymod.dipole(self.src, self.rec, self.depth, res, freqtime=freqtime, ab=ab, verb=0, epermH=epermH, epermV=epermV, mpermH=mpermH, mpermV=mpermV,xdirect=None)
        EMField = layeredmod.GreenLayered(self.src, self.rec, self.depth, self.freqtime, sigmaH, sigmaV, epermH, epermV, mpermH, mpermV, ab=self.ab,xdirect=None, signal=self.signal, enableMatrix=True, enforceGuard=self.enforceGuard) # 【修订C】透传守卫开关

        if self.signalLM is not None:
            EMField_LM = self.amptiLM*self.covMatLM @ EMField
            if self.signalHM is not None:
                EMField_HM = self.amptiHM*self.convMatHM @ EMField
                EMField = np.concatenate((EMField_LM, EMField_HM), axis=0) #LM,HM 时刻点不一定一样，但是点数量一致
            else:
                EMField = EMField_LM

        if isFlatten:
            EMField=EMField.flatten(order='F') #转成一维, 一列一列地拼起来
        return EMField   # E 可能是复数数组

    def eval(self, sigma_vec):
        """外部接口：rho_vec 可以是 numpy 数组或列表，返回 numpy 数组"""
        sigma_vec = np.asarray(sigma_vec)
        if sigma_vec.size==self.nModel:#第一层可能不是空气介质，需要加上空气介质的电导率
            sigma_vec = np.insert(sigma_vec,0,1e-20)
        EMField = self._eval(sigma_vec,isFlatten=True)
        return EMField #np.array(E_jnp)   # 转回 numpy

    def jacobian_with_deriv(self, sigma_vec):
        sigma_vec = np.asarray(sigma_vec)
        if sigma_vec.size==self.nModel:#第一层可能不是空气介质，需要加上空气介质的电导率
            sigma_vec = np.insert(sigma_vec,0,1e-20)
        # 由电阻率得到电导率
        sigmaH = sigma_vec
        sigmaV = sigma_vec   # 各向同性时相同，各向异性可分别处理
        epermH = self.kwargs.get('epermH', np.ones_like(sigma_vec))#从kwargs中获取参数
        epermV = self.kwargs.get('epermV', np.ones_like(sigma_vec))#从kwargs中获取参数
        mpermH = self.kwargs.get('mpermH', np.ones_like(sigma_vec))#从kwargs中获取参数
        mpermV = self.kwargs.get('mpermV', np.ones_like(sigma_vec))#从kwargs中获取参数
        epermH = np.asarray(epermH)
        epermV = np.asarray(epermV)
        mpermH = np.asarray(mpermH)
        mpermV = np.asarray(mpermV)
        freqtime = self.freqtime
        EMField, EMField_J = utils_greenJacobi.GreenLayered_with_deriv(self.src, self.rec, self.depth, self.freqtime, sigmaH, sigmaV, epermH, epermV, mpermH, mpermV, ab=self.ab, xdirect=None, signal=self.signal, enableMatrix=True, enforceGuard=self.enforceGuard) # 【修订C】透传守卫开关

        nLayer = len(self.depth)+1
        jacobi_sigmaH = EMField_J[:,:,:nLayer]
        jacobi_sigmaV = EMField_J[:,:,nLayer:]

        jacobi_para = jacobi_sigmaH + jacobi_sigmaV
        jacobi_para = jacobi_para[:,:,1:] #去掉第一列(空气), jacobi_para(nFreq, nOff, nModel*2)
        if self.signalLM is not None:
            EMField_LM_J = self.amptiLM*np.einsum('wt,tnp->wnp', self.covMatLM, jacobi_para)
            if self.signalHM is not None:
                EMField_HM_J = self.amptiHM*np.einsum('wt,tnp->wnp', self.convMatHM, jacobi_para)
                jacobi_para = np.concatenate((EMField_LM_J, EMField_HM_J), axis=0) #LM,HM 时刻点不一定一样，但是点数量一致
            else:
                jacobi_para = EMField_LM_J
        # 展平为 (nData, nModel)
        # 【修订L】eval() 用 flatten(order='F') 展平 (频率索引最快),
        # 此处必须用相同的 F 序, 否则 nOff>1 时雅可比与观测数据错位
        nFreq, nOff, nParam = jacobi_para.shape
        jacobi_para = jacobi_para.reshape(nFreq * nOff, nParam, order='F')
        
        return jacobi_para

    def checkJacobian(self, sigma_vec):
        jacobi0 = self.jacobian_with_deriv(sigma_vec)
        dx      = sigma_vec[1]*1e-8
        sigmaP1 = sigma_vec.copy()
        sigmaP1[1] += dx
        sigmaP2 = sigma_vec.copy()
        sigmaP2[1] -= dx

        fx0     = self.eval(sigma_vec)
        fx1     = self.eval(sigmaP1)
        fx2     = self.eval(sigmaP2)
        print(f"检查雅可比矩阵是否算对了:")
        print(f"    fx0.shape: {fx0.shape}, fx1.shape: {fx1.shape}, jacobi0.shape: {jacobi0.shape}, J.norm: {np.linalg.norm(jacobi0)}")
        print(f"    dx: {dx}, fx0: {fx0[0]}, fx1: {fx1[0]}")
        g_fd = (fx1-fx0)/dx
        gfd2 = (fx1-fx2)/(2*dx)
        g_syn= jacobi0[:,0]
        for i in range(len(g_fd)):
            print(f"    差分法： {g_fd[i]}, 分析法: {jacobi0[i,0]}")
        return None

    def genDiffMatrix_withTime(self, times, order=1):
        """
        生成n阶差分矩阵, 用来构造物理约束
        参数：
        -------
        times: 时间域响应时刻, 对数化后不一定是等间隔，需要构造不等间隔的差分矩阵
        order: 差分阶数
        返回：
        ----
        diff_matrix: 差分矩阵
        """
        log_times = np.log(times)

        cols = len(times)
        rows = cols - 1
        diff_matrix_order1 = np.zeros((rows, cols))
        for i in range(rows):
            diff_matrix_order1[i,i] = -1#/( log_times[i+1] - log_times[i] )
            diff_matrix_order1[i,i+1] = 1#/( log_times[i+1] - log_times[i] )
        if order == 0:
            return np.eye(cols)
        elif order ==1:
            return diff_matrix_order1
        else:
            if order % 2 == 0: # 取模, 偶数times舍去后面的，奇数舍去前面的
                diff_matrix = self.genDiffMatrix_withTime(times[:-1], order=order-1) @ diff_matrix_order1
            else: 
                diff_matrix = self.genDiffMatrix_withTime(times[1:], order=order-1) @ diff_matrix_order1
            return diff_matrix

    def inversion(self, yObs, yStd, sigmaInit, sigmaRef, ratio=1e-6, maxIter=100, RMStol=1.0, **kwargs):
        """外部接口：rho_vec 可以是 numpy 数组或列表，返回 numpy 数组"""
        yObs = np.asarray(yObs)
        yStd = np.asarray(yStd)
        if yObs.dtype == np.complex128 or yObs.dtype == np.complex64:
            yObs = np.concatenate((yObs.real, yObs.imag))
            yStd = np.concatenate((yStd.real, yStd.imag))
        
        sigmaInit = np.asarray(sigmaInit)
        sigmaRef = np.asarray(sigmaRef)
        bool_lnFlag = True

        def forward(lnX):
            sigma = self.expSigma(lnX)   # EC = exp(lnEC)            
            EMField = self.eval(sigma)   # EM = f(EC)
            if EMField.dtype == np.complex128 or EMField.dtype == np.complex64:
                EMField = np.r_[EMField.real, EMField.imag]
            if bool_lnFlag:
                EMField = np.log(EMField**2)     # y = log(EM**2) 
            return EMField
        def forward_EM(lnX):
            sigma = self.expSigma(lnX)   # EC = exp(lnEC)            
            EMField = self.eval(sigma)   # EM = f(EC)
            if EMField.dtype == np.complex128 or EMField.dtype == np.complex64:
                EMField = np.r_[EMField.real, EMField.imag]
            return EMField
        
        def Jacobi(lnX):#计算y对lnX的导数
            sigma = self.expSigma(lnX)              # EC = exp(lnEC)
            Jacobian = self.jacobian_with_deriv(sigma)   # J1 =  ∂ EM /∂ EC
            pECpLnX = self.ECpatrialX(lnX)          # J2 =  ∂ EC /∂ lnEC
            if Jacobian.dtype == np.complex128:
                Jacobian = np.vstack((Jacobian.real, Jacobian.imag))
            Jacobian = Jacobian@np.diag(pECpLnX)    # J = J1 * J2
            if bool_lnFlag:
                yEM   = forward_EM(lnX)                    # y = EM
                J0    = np.diag(1/ (yEM**2))               # J0 =  ∂ lny2/∂ y2
                J1    = np.diag(2 * yEM)                   # J1 = ∂ y2 /∂ EM
                Jacobian = J0@J1@Jacobian                  # J = J0 * J1 * Jacobi @ J3(pECpLnX)
            return Jacobian

        Wy = np.diag(1/yStd)
        if bool_lnFlag:
            # etay = ln(y^2), J1 = ∂ etay /∂ y2 = (1/y**2) * (2*y), 
            # 则etay的协方差矩阵为： C_etay = J1 * C_y2 * J1^T
            # 又因为 协方差矩阵C^{-1} = W.T@W, 
            # 故 Weta.T @ Weta = [J1 * C_y2 * J1^T]^{-1} = J1inv.T @ Wy.T @Wy @ J1inv
            # 则 Weta = Wy @ J1inv, J1inv = J1^(-1) = 1/(2*y * y^(-2)) ==> y**2/(2*y)
            J1inv = np.diag(yObs**2/(2*yObs)) # 对数化观测数据后的数据约束项需要变化
            yObs  = np.log(yObs**2)                     # y = log(EM**2)， 即 etay
            Wy_ystd = np.diag(1/yStd)                   # 根据yStd计算Wy
            yStd  = np.log(yStd**2)                     # yStd = log(EMStd**2)
            Wy    = Wy_ystd @ J1inv                     # Weta = Wy @ J1inv

        Wx = self.genDiffMatrix_withTime(np.arange(self.nModel)+1, order=2)
        XRef = self.logSigma(sigmaRef)
        X0   = self.logSigma(sigmaInit)

        Xk, covMatrix, residuals, phiDatas, phiModels, phis, solutions, RMSs = utils_gaussNewton.gauss_newton(yObs=yObs, XRef=XRef, X0=X0, Wx=Wx, Wy=Wy, forwardFunc=forward, jacobianFunc=Jacobi, lambda_facter=1e3, RMStol=RMStol, max_iter=maxIter)

        sigmaOut = self.expSigma(Xk)
        RMSOut   = RMSs[-1]
        return sigmaOut, RMSOut

if __name__ == "__main__":
    print(f"filename:{__file__}")
    import time
    import matplotlib.pyplot as plt
    src = [15, 0, -50]
    rec = [0, 0, -50]
    thickness = np.ceil(np.logspace(1, 1.8, 11))
    depth = np.r_[0,[np.sum(thickness[:i]) for i in range(1, len(thickness)+1)]]
    nLayer = len(depth)+1
    res   = np.ones(nLayer)*100
    res[0]=1e20
    res[5:8]=10
    ratio = 1e-2
    ab = 62

    freqs = np.logspace(1, 8, 21)
    times = np.logspace(-6, -1, 41)
    # depth=[0, 100,150,200, 300]
    # res  =np.r_[1e20,100, 100, 10, 100, 100]

    sigma= 1.0/res
    epermV=epermH=np.ones_like(sigma)
    mpermV=mpermH=np.ones_like(sigma)
    epermV[0]=0.0
    epermH[0]=0.0
    CSEM1D = LayeredEM(src=src, rec=rec, depth=depth, freqtime=times, ab=ab, sigmaH=sigma, sigmaV=sigma, epermH=epermH, epermV=epermV, mpermH=mpermH, mpermV=mpermV, signal=0)
    time1 = time.time()
    yObs = CSEM1D.eval(sigma)
    time2 = time.time()
    print(f"正演耗时:{time2-time1}")
    # CSEM1D.checkJacobian(sigma)
    # exit()
    Xsyn  = sigma[1:]
    nModels = len(sigma)-1
    sigmaRef = 1e-2*np.ones(nModels)
    sigmaInit = 1e-2*np.ones(nModels)*1.1

    if False:
        print(f"=====================================================")
        print(f"测试阶跃响应反演")
        print(f"=====================================================")
        time1 = time.time()
        Xk,_ = CSEM1D.inversion(yObs, 0.01*yObs, sigmaInit, sigmaRef, ratio=1e-6, tol=1e-3, maxIter=100)
        time2 = time.time()
        print(f"反演耗时:{time2-time1}")
        
        rhoSyn = 1.0/Xsyn
        rhoInv = 1.0/CSEM1D.expSigma(Xk)
        print(f"rhoSyn:{rhoSyn}, \n rhoInv:{np.ceil(rhoInv)}")
        plt.plot(CSEM1D.depth, rhoSyn, 'k-')
        plt.plot(CSEM1D.depth, rhoInv, 'r--')
        plt.show()
        yRebuild= CSEM1D.eval(CSEM1D.expSigma(Xk))
        # yRebuild -= -bgEM
        plt.semilogy(np.abs(yObs.imag), 'k-')
        plt.semilogy(np.abs(yObs.real), 'k-')
        plt.semilogy(np.abs(yRebuild.real), 'r--')
        plt.semilogy(np.abs(yRebuild.imag), 'r--')
        plt.show()

    if True:
        print(f"=====================================================")
        print(f"测试双波反演")
        print(f"=====================================================")
        def lmAmpFct(waveTimes):
            return  utils_dlfFWD.get_waveform_of_triangle(waveTimes, -0.4e-3, -0.4e-3 + 0.23e-3, -1e-10, 110.0)
        def hmAmpFct(waveTimes):
            return  utils_dlfFWD.get_waveform_of_trapezoid(waveTimes, [-2.35e-3, -2.35e-3 + 1.21e-3], [-2.35e-3 + 1.32e-3, -1e-10], 440.0)
        
        signalLM={"nodes":  np.linspace(-0.4e-3, 0, 1001),
                "ampFct": lmAmpFct,
                "amplitudes": lmAmpFct(np.linspace(-0.4e-3, 0, 1001)),
                "signal": 0, # : 0: Impulse(dH/dt), 1: step-on, -1: step-off
                "time" :  np.logspace(-5, -3, 41),
                "nquad": 3}
        signalHM={
            "nodes":  np.linspace(-2.35e-3, 0, 1001), #波形采样时间
            "ampFct": hmAmpFct,
            "amplitudes": hmAmpFct(np.linspace(-2.35e-3, 0, 1001)), #波形幅值
            "signal": 0, #计算什么时间域响应, 0: Impulse(dH/dt), 1: step-on, -1: step-off
            "time" :  np.logspace(-4, -2, 41),
            "nquad": 3#积分点数(目前没啥意义)
            }
        lmTimes = signalLM['time']
        hmTimes = signalHM['time']
        LenLM  = len(lmTimes)
        radius = 15.0
        nTurns = 4
        # signalHM = None
        CSEM1D.appliedWaveform(signalLM=signalLM, signalHM=signalHM)
        CSEM1D.setAmptitude(2*np.pi*radius*nTurns, 2*np.pi*radius*nTurns)
        yObs = CSEM1D.eval(sigma)
        print(f"观测数据维度：{yObs.shape}")

        time1 = time.time()
        Xk,_ = CSEM1D.inversion(yObs, 0.01*yObs, sigmaInit, sigmaRef, ratio=1e-6, tol=1e-3, maxIter=100)
        time2 = time.time()
        print(f"反演耗时:{time2-time1}")

        yRebuild= CSEM1D.eval(Xk)
        fact = 1e9*(4e-7*np.pi)
        plt.loglog(lmTimes,fact*np.abs(yObs[:LenLM]), 'ks-')
        plt.loglog(lmTimes, fact*np.abs(yRebuild[:LenLM]), 'rx-')

        if signalHM is not None:
            plt.loglog(hmTimes, fact*np.abs(yObs[LenLM:]), 'ks-')
            plt.loglog(hmTimes, fact*np.abs(yRebuild[LenLM:]), 'rx--')
        plt.show()

        rhoSyn = 1.0/Xsyn
        rhoInv = 1.0/Xk
        print(f"rhoSyn:{rhoSyn}, \n rhoInv:{np.ceil(rhoInv)}")
        plt.plot(CSEM1D.depth, rhoSyn, 'k-')
        plt.plot(CSEM1D.depth, rhoInv, 'r--')
        plt.show()