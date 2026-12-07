class WorkspaceError(Exception):
    """工区相关错误的基类"""
    pass

class WorkspaceNotFoundError(WorkspaceError):
    """找不到 workspace.json"""
    pass

class WorkspaceCorruptedError(WorkspaceError):
    """workspace.json 损坏或格式错误"""
    pass

if __name__ == "__main__":
    print("这是一个异常模块")
    print(f"测试一下别的东西:")
    #读取matlab.mat文件
    import scipy.io
    data = scipy.io.loadmat('.\datas\第2次导出\\tem_gate_time_wsl_small.mat')
    flatData = data['tem_gate_time_wsl_small'].flatten()
    for i in range(len(flatData)):
        print(flatData[i])