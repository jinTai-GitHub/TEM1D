import numpy as np
import warnings

def setup_severe_warnings():
    """设置显眼的警告显示"""
    # 设置警告过滤器，让所有警告都显示
    warnings.filterwarnings('always')
    
    # 自定义警告格式
    def custom_warning_format(message, category, filename, lineno, file=None, line=None):
        """创建非常显眼的警告格式"""
        
        # ANSI转义序列 - 彩色和粗体
        RED = '\033[91m'
        BOLD = '\033[1m'
        YELLOW = '\033[93m'
        BLUE = '\033[94m'
        UNDERLINE = '\033[4m'
        END = '\033[0m'
        
        # 构建边框
        border = "!" * 80
        warning_header = f"{BOLD}{RED}{border}{END}"
        warning_footer = f"{BOLD}{RED}{border}{END}"
        
        # 主要信息
        main_msg = f"{BOLD}{YELLOW}⚠️  SEVERE WARNING ⚠️{END}"
        details = f"{BLUE}File:{END} {filename}:{lineno}"
        category_msg = f"{BLUE}Category:{END} {category.__name__}"
        message_text = f"{BOLD}{UNDERLINE}Message:{END} {message}"
        
        return f"\n{warning_header}\n{main_msg}\n{details}\n{category_msg}\n{message_text}\n{warning_footer}\n\n"

    # 应用自定义格式
    warnings.formatwarning = custom_warning_format

class LineSearch:
    """
    实现带强Wolfe条件的线搜索算法
    
    强Wolfe条件:
    1. 充分下降条件: f(x + step*dx ) ≤ f(x) + c1 *step *∇f(x)ᵀp
    2. 曲率条件: |∇f(x + step*dx )ᵀp| ≤ c2 * |∇f(x)ᵀp|
    """
    
    def __init__(self, c1=1e-4, c2=0.9, max_iterations=100, step_max=1e20):
        """
        初始化线搜索参数
        
        Args:
            c1 (float): Armijo条件常数,通常取1e-4
            c2 (float): 曲率条件常数, 需要小于1, 通常取0.9（强Wolfe）或0.1（标准Wolfe）
            需要满足: 0<c1<0.5<c2<1
            max_iterations (int): 最大迭代次数
            step_max (float): 最大步长上界
        """
        # 存储参数
        self.c1 = c1
        self.c2 = c2
        self.max_iterations = max_iterations
        self.step_max = step_max

    
    def search(self, fxFunc, grad, x0, fx0, direction, step_initial=1.0):
        """
        执行线搜索找到满足强Wolfe条件的步长
        
        Args:
            fxFunc (Callable): 目标函数 f(x)
            grad (Callable): 目标函数的梯度函数 ∇f(x)
            x0 (numpy.ndarray): 当前点
            fx0 (float): 当前点目标函数值 f(x0)
            
            direction (numpy.ndarray): 搜索方向（通常是负梯度或牛顿方向）
            step_initial (float): 初始步长猜测
            
        Returns:
            tuple: (x, fx, grad, dg,step, success)
                - x: 更新后的点
                - fx: 更新后的点目标函数值 f(x)
                - grad: 更新后的点梯度 ∇f(x)
                - dg: 更新后的点对步长梯度 ∇f(x)ᵀp
                - step: 满足条件的步长
                - success: 是否成功找到满足条件的步长
                
        Raises:
            ValueError: 当输入参数不合法时

        dg0 (numpy.ndarray): 当前点对步长梯度 ∇f(x), dg = grad(x) @ direction
        """
        
        # 实现步骤: 
        # 1. 验证输入：方向是否为下降方向 ( ∇f(x)ᵀ p < 0 ) 
        # 2. 计算初始函数值和方向导数 
        # 3. 使用插值法 (如二次/三次插值) 或二分法搜索步长 
        # 4. 在每次迭代中检查强Wolfe条件 
        # 5. 返回找到的步长和成功状态 
        
        fx0 = fxFunc(x0)
        grad_x = grad(x0)
        dg0 = grad(x0) @ direction
        if dg0 >= 0:
            # raise ValueError("方向不是下降方向")
            #输出严重警告，但是返回继续运行
            # 使用示例
            setup_severe_warnings()
            warnings.warn(
                f"方向不是下降方向!!! 线搜索无法执行, 直接返回 False",
                category=RuntimeWarning
            )
            return step_initial, None, None, None, None, False
        
        # 缩小step范围, 
        # step_lo 不一定小于 step_hi,
        # step_lo 是满足amijo条件的, 可以为zoom提供 fx 和 dg, 即 phi(step_lo),和phi'(step_lo)
        # step_hi 是不满足amijo条件的， 可以为zoom提供 fx, 即 phi(step_hi)
        # 利用 phi(step_lo),phi'(step_lo) 和 phi(step_hi) 进行zoom
        step_logs = [step_initial]
        step = step_initial
        # zoom 需要 step_lo, fx_lo, dg_lo, step_hi, fx_hi 进行插值
        step_lo = 0
        fx_lo = fx0
        dg_lo = dg0
        grad_lo_out = grad_x
        step_hi = self.step_max
        fx_hi = fx0 # 这里不应该赋值，随便占个位置吧
        
        x = x0
        expand_phase_iters_count = 0 # 计数expand阶段迭代次数
        for iter in range(self.max_iterations):
            expand_phase_iters_count +=1
            x = x0 + step * direction
            fx = fxFunc(x)
            fx0 = fxFunc(x0)

            if fx > fx0 + self.c1 * step * dg0 or fx >= fx0: # 不满足Armijo条件, 更新 step_hi
                step_hi = step
                fx_hi = fx
                break
            else: #满足Armijo条件, 看看是否满足curvature条件
                grad_x = grad(x)
                dg = grad_x @ direction
                if abs(dg) <= -self.c2 * dg0: # 满足curvature条件, 返回step
                    return step, x, fx, grad, dg, True
                else: # 不满足curvature条件, 
                    # 先把step_hi 移动到 step_lo,这样尽量缩小区间
                    step_hi = step_lo
                    fx_hi = fx_lo
                    # 更新step_lo 到 step
                    step_lo = step
                    fx_lo = fx
                    dg_lo = dg
                    # 将输出值放到 step_lo 对应的位置， x 现在已经在 step_lo 处了
                    grad_lo_out = grad_x
                    step *= 2 # 扩大步长
                    step_logs.append(step)
                if dg >= 0: # 如果方向导数大于等于0, 说明方向已经不是下降方向, 开始zoom
                    break
                if iter == self.max_iterations - 1: #达到最大迭代次数，返回当前最优解(当前step_lo)
                    x_lo = x0+ step_lo * direction # 
                    return step_lo, x_lo, fx_lo, grad_lo_out, dg_lo, False
                
        # zoom phase
        for iter in range(expand_phase_iters_count, self.max_iterations):
            step = self._quadratic_interpolation(step_lo, fx_lo, dg_lo, step_hi, fx_hi)
            x = x0 + step * direction
            fx = fxFunc(x)
            if fx > fx0 + self.c1 * step * dg0 or fx >= fx_lo: # 不满足Armijo条件, 更新 step_hi 
                step_hi = step
                fx_hi = fx
            else:
                grad_x = grad(x)
                dg = grad_x @ direction
                if abs(dg) <= -self.c2 * dg0: # 满足curvature条件, 返回step (当前step)
                    return step, x, fx, grad_x, dg, True
                else: # 不满足curvature条件, 
                    """
                    更新 step_lo->step, 
                    step_hi, 判断 dg (step点的斜率) 和 stepDiff  是否同号 判断更新到 step_lo 还是 step_hi(不更新)
                    (1)，同号，则极值位于(step_lo, step)之间，更新 step_hi = step_lo
                    (2)，异号，则极值位于(step, step_hi)之间，更新 step_hi = step_hi
                    """
                    if dg * (step - step_lo) >= 0: # 同号，则极值位于(step_lo, step)之间，更新 step_hi = step_lo
                        step_hi = step_lo
                        fx_hi = fx_lo
                    #更新 step_lo
                    step_lo = step
                    fx_lo = fx
                    dg_lo = dg
                    #更新 输出的梯度
                    grad_lo_out = grad_x
            if iter == self.max_iterations - 1: #达到最大迭代次数，返回当前最优解(step_lo)
                x_lo = x0+ step_lo * direction
                return step_lo, x_lo, fx_lo, grad_lo_out, dg_lo, False
    
    def _quadratic_interpolation(self, step_lo, fx_lo, dg_lo, step_hi, fx_hi, near_radio = 0.01):
        """
        构造一个二次多项式 返回拟合的二次函数的极小值step,因此构造项目定(x-step)
        polynomial: p (x) = c0*(x - step)² + c1 
        conditions: p (step_hi) = fx_hi
                    p (step_lo) = fx_lo
                    p'(step_lo) = dg_lo
        引入smid 变量转化原方程。 将函数值带入二次多项式, 得到拟合的二次函数的极小值step
        eq_01 :  c0*{ smid - 0.5*sdiff- step}² + c1 = fx_lo
        eq_02 :  c0*{ smid + 0.5*sdiff- step}² + c1 = fx_hi
        eq_03 :  2*c0*{step_lo - step} = dg_lo
        result:  step = (fdiff*step_lo - sdiff*smid*dg_lo) / (fdiff - sdiff*dg_lo)
        """
        step_mid = (step_lo + step_hi) / 2
        step_diff = step_hi - step_lo
        fx_diff = fx_hi - fx_lo
        step_candidate = (fx_diff * step_lo - step_diff * step_mid * dg_lo) / (fx_diff - step_diff * dg_lo)

        # 若 (a).候选step 为nan (b).step距离step_lo 和step_hi 太近 (c).step 不在 [step_lo, step_hi] 范围内
        # 则 返回step_mid
        step_min_dis_to_bound = min(np.abs(step_candidate-step_lo), np.abs(step_candidate-step_hi))
        
        if (np.isnan(step_candidate) 
            or step_min_dis_to_bound < near_radio*np.abs(step_diff) 
            or step_candidate <= min(step_lo, step_hi)
            or step_candidate >= max(step_lo, step_hi)):
            return step_mid
        else:
            return step_candidate

if __name__ == "__main__":
    pass