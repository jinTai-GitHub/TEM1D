import os,sys
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(project_root)
import utils_linearSearch
import numpy as np
from scipy.sparse.linalg import spsolve, splu
from scipy.sparse import csc_matrix
import scipy 

def genDiffMatrix(lenX, diffOrder=1):
    """
    生成差分矩阵

    Args:
        lenX (int): 参数长度
        diffOrder (int, optional): 差分阶数. Defaults to 1.

    Returns:
        np.ndarray: 差分矩阵
    """
    if diffOrder == 1:
        return (-np.eye(lenX) +np.eye(lenX, k=1))[:-1, :]
    else:
        return genDiffMatrix(lenX-1, diffOrder-1) @ genDiffMatrix(lenX, diffOrder=1)
    
def SMW_solver(A, U, C, VT, b):
    """
    使用Sherman-Morrison-Woodbury公式求解线性方程组 (A + U C V^T)x = b

    Args:
        A (np.ndarray): 可逆矩阵 A
        U (np.ndarray): 矩阵 U
        C (np.ndarray): 可逆矩阵 C
        VT (np.ndarray): 矩阵 V^T
        b (np.ndarray): 右侧向量 b

    Returns:
        np.ndarray: 方程组的解 x
    """
    # 计算 A 的逆
    Asp = csc_matrix(A)
    splu_A = splu(Asp)
    
    # 计算中间矩阵 M = C^{-1} + V^T A^{-1} U
    M = np.linalg.inv(C) + VT @ splu_A.solve(U)
    
    # 计算 M 的逆

    # L = np.linalg.cholesky(M)
    # LtU = np.linalg.solve(L, VT)
    # LLtU = np.linalg.solve(L.T, LtU)
    LLtU = np.linalg.solve(M, VT)
    # 计算最终解 x
    x = splu_A.solve(b) - splu_A.solve(U) @ LLtU @ splu_A.solve(b)
    
    return x

def solve_with_SMW(Jacobi, Simple_MatrixA, b, add_diag_facter=1e-6):
    """
    用Sherman-Morrison-Woodbury公式求解线性方程组,
    采用 add_diag_facter 对 A 进行修正, 差分矩阵是奇异的，需要对 A 做微小修正
    (A + J^T @J) x =b
    x1= A^{-1} @ b
    x2= A^{-1} @ J^T
    x = x1 -x2 @ (I + J @ x2)^{-1} @ J @ x1
    step1:
    A_inv = np.linalg.inv(A)
    """
    # LU 分解A
    # print(f"trace_A: {np.trace(Simple_MatrixA)}, cond_A: {np.linalg.cond(Simple_MatrixA)}")
    # spA = csc_matrix(Simple_MatrixA)
    # print(f"spA nnz: {spA.nnz}, shape: {spA.shape}")
    # lu = splu(csc_matrix(Simple_MatrixA))
    # x1 = lu.solve(b)
    # x2 = lu.solve(Jacobi.T)
    #追赶法 求解
    # LU分解A
    SimpleA_addI = Simple_MatrixA + add_diag_facter*np.diag(np.diag(Simple_MatrixA))
    spA = csc_matrix(SimpleA_addI)
    spAlu = splu(spA)
    x1 = spAlu.solve(b)
    x2 = spAlu.solve(Jacobi.T)
    I_plus_Jx2 = np.eye(Jacobi.shape[0]) + Jacobi @ x2
    I_plus_Jx2_inv_Jacobi = np.linalg.solve(I_plus_Jx2, Jacobi @ x1)
    x = x1 - x2 @ I_plus_Jx2_inv_Jacobi
    # 验证结果
    #检查求解是否正确
    if False:
        reRhs = Simple_MatrixA @ x1
        if not np.allclose(reRhs, b):
            print("Warning: SMW intermediate solution inaccurate! Simple_MatrixA @ x1 != b")
            print(f"norm of residual: {np.linalg.norm(reRhs - b)}")
            print(f"Simple_MatrixA:\n{Simple_MatrixA[:10, :10]}")
        reRhs = Simple_MatrixA @ x2
        if not np.allclose(reRhs, Jacobi.T):
            print("Warning: SMW intermediate solution inaccurate! Simple_MatrixA @ x2 != J^T")
            print(f"norm of residual: {np.linalg.norm(reRhs - Jacobi.T)}")
        reRhs = I_plus_Jx2 @ I_plus_Jx2_inv_Jacobi
        if not np.allclose(reRhs, Jacobi @ x1):
            print("Warning: SMW intermediate solution inaccurate! (I + J @ x2) @ inv_result != J @ x1")
            print(f"norm of residual: {np.linalg.norm(reRhs - Jacobi @ x1)}")
        reRhs2 = (Simple_MatrixA + Jacobi.T @ Jacobi) @ x
        if not np.allclose(reRhs2, b):
            print("Warning: SMW solution inaccurate! (A + J^T @ J) @ x != b")
            print(f"norm of residual: {np.linalg.norm(reRhs2 - b)}")
    return x

def solve_with_SMW_double(Jacobi_outer, Jacobi_inner, Simple_MatrixA, b, add_diag_facter=1e-6):
    """
    用Sherman-Morrison-Woodbury公式求解线性方程组
    嵌套
    令 B = A + J1^T @ J1
    那么问题相当于两层：
    (B + J2^T @ J2) x = b
    x1= B^{-1} @ b
    x2= B^{-1} @ J2^T
    x = x1 -x2 @ (I + J2 @ x2)^{-1} @ J2 @ x1

    然后去求解 B^{-1} @ b 和 B^{-1} @ J2^T
    (A + J1^T @ J1) y = [b, J2^T]

    y1= A^{-1} @ [b, J2^T]
    y2= A^{-1} @ J1^T
    y = y1 - y2 @ (I + J1 @ y2)^{-1} @ J1 @ y1

    x1 = B^{-1} @ b = y[:,0]
    x2 = B^{-1} @ J2^T = y[:,1:]
    """
    # 把Simple_MatrixA 转 稀疏矩阵
    #若B是一维，则扩充一下
    if np.ndim(b) == 1:
        b = b[:,None]
    block_rhs_size = b.shape[1]
    b_and_Jacobi2T =  np.hstack((b, Jacobi_outer.T))
    y = solve_with_SMW(Jacobi_inner, Simple_MatrixA, b_and_Jacobi2T, add_diag_facter)
    x1 = y[:,:block_rhs_size]
    x2 = y[:,block_rhs_size:]
    I_plus_Jx2 = np.eye(Jacobi_outer.shape[0]) + Jacobi_outer @ x2
    I_plus_Jx2_inv_Jacobi = np.linalg.solve(I_plus_Jx2, Jacobi_outer @ x1)
    x = x1 - x2 @ I_plus_Jx2_inv_Jacobi
    return x

def gauss_newton(yObs, X0, XRef, Wy, Wx, forwardFunc, jacobianFunc, lambda_facter=1.0, max_iter=100, RMStol=1.0):
    """
    高斯牛顿反演

    Args:
        yObs (np.ndarray): 观测数据
        X0 (np.ndarray): 初始参数
        XRef (np.ndarray): 参考参数
        Wy (np.ndarray): 观测权重矩阵, 若为合成数据，可以设置为 diag(100/yObs)
        Wx (np.ndarray): 参数权重矩阵, 最小约束 np.eye(len(X0)), N阶光滑约束 genDiffMatrix(len(X0), diffOrder=N)
        forwardFunc (function): 前向函数, yPred = forwardFunc(x)
        jacobianFunc (function): jacobian函数, 计算当前x的预测值对x的雅可比矩阵, Jacobi = jacobianFunc(x)
        WfxFunc (function, optional): 模型需要满足的函数约束, Wfx_mat = WfxFunc(x),lambda*0.5*|Wfx_mat@x||2. Defaults to None.
        lambda_facter (float, optional): λ的初始值倍数. lambda = lamda_facter * ||Wy @ jacobianFunc(X0)|| / ||Wx @ (X0-XRef)||. 
        max_iter (int, optional): 最大迭代次数.  Defaults to 100.
        RMStol (float, optional): 最小均方根误差. RMS = sqrt(2.0*phiData/len(yObs)). Defaults to 1.0.

    Returns:
        Xk: np.ndarray: 拟合参数， 最优化结果
        residuals: 残差变化过程
        phiDatas: 数据拟合项变化过程
        phiModels: 模型拟合项变化过程
        phis: 总拟合项变化过程
        solutions: 每次迭代的参数变化过程
        RMSs: 每次迭代的均方根误差变化过程
    """
    Xk = X0
    # 定义一些变量，残差，数据拟合项，模型拟合项的记录
    residuals = []
    phiDatas =[]
    phiModels=[]
    phis = []
    solutions = []
    RMSs = []

    lam = 1.0
    linear_search_obj = utils_linearSearch.LineSearch(c1 = 1e-6, c2 = 0.9, max_iterations = 20, step_max=1e20)

    def phiFunc(x):
        yPred = forwardFunc(x)
        resR = yPred - yObs
        phiData = 0.5 * np.linalg.norm(Wy @ resR, ord=2)**2
        phiModel = 0.5 * np.linalg.norm(Wx @ (x-XRef), ord=2)**2
        phi = phiData + lam*phiModel
        return phi
    def gradFunc(x):
        yPred = forwardFunc(x)
        resR = yPred - yObs
        Jacobi = jacobianFunc(x)
        gradient = Jacobi.T@Wy.T@Wy@resR + lam*Wx.T@Wx@(x-XRef)
        return gradient

    lambda_base = np.linalg.norm(Wy@jacobianFunc(X0))/np.linalg.norm(Wx)
    for i in range(max_iter):        
        yPred = forwardFunc(Xk)
        resR = yPred - yObs
        phiData = 0.5 * np.linalg.norm(Wy @ resR, ord=2)**2
        phiModel = 0.5 * np.linalg.norm(Wx @ (Xk-XRef), ord=2)**2

        # 基于收敛状态动态调整 λ
        if i == 0:
            lam = lambda_facter*lambda_base
        else:
            # 根据数据拟合项的改善程度调整 λ
            phiData_improvement = (phiDatas[i-1] - phiData) / phiDatas[i-1]
            if phiData_improvement > 0.1:  # 改善明显
                lam *= 0.2  # 适当减小正则化
            else:
                lam *= 0.95  # 缓慢衰减

        phi = phiData + lam*phiModel
        RMS = np.sqrt(2.0*phiData/len(yObs))
        # 记录
        residuals.append(resR)
        phiDatas.append(phiData)
        phiModels.append(phiModel)
        phis.append(phi)
        solutions.append(Xk)
        RMSs.append(RMS)
        if i>0:
            print(f"i:{i:3d}, phiD:{phiData:.3e}, phiM:{phiModel:.3e}, phi:{phi:.3e}, RMS:{RMS:.3f}, lam:{lam:.2e}, step:{step:.3e}")
        else:
            print(f"i:{i:3d}, phiD:{phiData:.3e}, phiM:{phiModel:.3e}, phi:{phi:.3e}, RMS:{RMS:.3f}, lam:{lam:.2e}")
        if RMS < RMStol: #达到精度要求
            break
        if i>1 and np.isclose(RMS, RMSs[i-2], atol=1e-3, rtol=0.01): #残差不再变化
            break
        # 迭代更新
        Jacobi = jacobianFunc(Xk)
        gradient = Jacobi.T@Wy.T@Wy@resR + lam*Wx.T@Wx@(Xk-XRef)
        #直接实验SMW
        dX = solve_with_SMW(Wy@Jacobi, lam*Wx.T@Wx, -gradient, add_diag_facter=1e-6)
        # hessian = Jacobi.T@Wy.T@Wy@Jacobi + lam*Wx.T@Wx

        step0 = 1.0
        step, x_next, fx_lo, grad_lo_out, dg_lo, issuccess = linear_search_obj.search(fxFunc = phiFunc, grad = gradFunc, x0=Xk, fx0=phi, direction=dX,step_initial=step0)
        if issuccess:
            Xk = Xk + step*dX
        else:
            Xk = Xk + step*dX
            lam *= 10.0



    #返回一下协方差矩阵（海瑟矩阵的逆)
    runCovMatrix = False
    covMatrix = None
    if runCovMatrix:
        if True:
            rhs = np.eye(len(Xk))
            covMatrix = solve_with_SMW(Wy@Jacobi, lam*Wx.T@Wx, rhs, add_diag_facter=1e-6)
            # rhs = Jacobi.T@Wy.T@Wy@Jacobi
            # b = -lam*Wx.T@Wx@(Xk-XRef)
            # covMatrix = covMatrix @ (rhs + b@b.T) @ covMatrix.T
        else:
            b= lam*Wx.T@Wx@(Xk-XRef)
            rhs = Jacobi.T@Wy.T@Wy@Jacobi +b@b.T # 后面舍掉一堆正则化因子平方项目。
            #求解 H @ x @ H = rhs, 第一步 H @y = rhs
            y = solve_with_SMW(Wy@Jacobi, lam*Wx.T@Wx, rhs, add_diag_facter=1e-10)
            #求解 H @ x = y.T
            covMatrix = solve_with_SMW(Wy@Jacobi, lam*Wx.T@Wx, y.T, add_diag_facter=1e-10)

    return Xk, covMatrix, residuals, phiDatas, phiModels, phis, solutions, RMSs


if __name__ == '__main__':
    def forwardFunc(x):
        """
        y = X1**3 , X2**3 , X3**3 , X4**3 , X5**3+...+ Xn**3
        """
        return x**3
    def jacobianFunc(x):
        """
        y = X1**3 , X2**3 , X3**3 , X4**3 , X5**3+...+ Xn**3
        """
        return np.diag(3*x**2)
    
    X_true = np.r_[1.0, 2.0, 3.0, 4.0, 5.0]

    X0 = X_true*0 + 1

    yObs = forwardFunc(X_true)
    XRef = X_true*0

    Wx = np.eye(5)
    Wy = np.eye(5)

    Xk,covMatrix, residuals, phiDatas, phiModels, phis, solutions, RMSs = gauss_newton(yObs=yObs, XRef=XRef, X0=X0, Wx=Wx, Wy=Wy, forwardFunc=forwardFunc, jacobianFunc=jacobianFunc,lambda_facter=1.0, RMStol=1, max_iter=100)

    Dx = genDiffMatrix(5, diffOrder=1)
    DxtDx = Dx.T@Dx
    DxtDx_addI = DxtDx + np.eye(5)*1e-3
    b = np.random.rand(5)
    #lu分解
    print(f"matA.shape:{Dx.shape},:\n{Dx}")
    print(f"matA.shape:{DxtDx.shape},:\n{DxtDx}")
    P,L,U = scipy.linalg.lu(DxtDx_addI)
    y1 = scipy.linalg.solve(L, P.T @ b)
    x1 = scipy.linalg.solve(U, y1)
    res = DxtDx_addI @ x1 - b
    print(f"res.norm:{np.linalg.norm(res)}")
