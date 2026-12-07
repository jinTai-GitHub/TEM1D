from matplotlib import cm # 使用 matplotlib 的 colormap
import numpy as np
import pyqtgraph as pg
import pandas as pd
import sys, os
from collections import Counter
# 根据 Z 值生成颜色
def z_to_color(Z, cmap='viridis'):
    """
    将 Z 值映射到颜色
    cmap: 'viridis', 'plasma', 'inferno', 'magma', 'jet', 'hot', 'coolwarm'
    """
    Z = np.array(Z)
    Z_norm = (Z - Z.min()) / (Z.max() - Z.min() + 1e-10)  # 归一化到 0-1
    
    cmap_func = cm.get_cmap(cmap)
    colors = cmap_func(Z_norm)  # 返回 RGBA (0-1)
    
    # 转换为 Qt 颜色 (0-255)
    brushes = []
    for r, g, b, a in colors:
        brushes.append(pg.mkBrush(
            int(r * 255), 
            int(g * 255), 
            int(b * 255), 
            200  # 透明度
        ))
    return brushes


def load_ATEM_raw_data(filename: str):
    """加载 ATEM 的原始数据文件"""
    try:
        # 创建一个新的列索引，将多级表头降维
        in_data = pd.read_table(filename, header=[0, 1], sep='\t', low_memory=False)
        raw_header = in_data.columns
        _header = in_data.columns.map(lambda x: ','.join(i.strip() for i in x))# 将表头用逗号连接，去除空格
        in_data.columns = _header #将多级表头降维
        # 清理列
        for col in list(in_data.columns):
            if col.startswith('Unnamed'):
                in_data.drop(col, axis=1, inplace=True)
        # 分离文本列和数值列
        text_cols = ['file,(num)', 'utc,(HH:MM:SS.SS)']
        text_pdframe = in_data[text_cols].copy()
        numeric_df = in_data.drop(columns=text_cols)
        # 转换数值
        numeric_df = numeric_df.apply(pd.to_numeric, errors='coerce')
        # 合并
        numeric_df.insert(0, 'file,(num)', text_pdframe['file,(num)'])
        numeric_df.insert(1, 'utc,(HH:MM:SS.SS)', text_pdframe['utc,(HH:MM:SS.SS)'])
        # 将数据存储在类属性中
        _data = numeric_df
        status = "loaded"
    except Exception as e:
        status = "error"
        error_msg = str(e)
    return _data, status

def save_ATEM_raw_data(filename: str, data: pd.DataFrame):
    """保存 ATEM 的原始数据文件"""
    try:
        _header = data.columns
        raw_columns = []
        for x in _header:
            if ',' in x:
                raw_columns.append(tuple(x.split(',')))
            else:
                raw_columns.append((x, '(num)'))  # 添加空单位
                print(f"增加一个单位到表头：{x}")
        # raw_columns = _header.map(lambda x: tuple(x.split(',')))
        data.columns = pd.MultiIndex.from_tuples(raw_columns)
        #路径不存在则创建
        if not os.path.exists(os.path.dirname(filename)):
            os.makedirs(os.path.dirname(filename))
        #文件若存在则删除
        if os.path.exists(filename):
            os.remove(filename)
        data.to_csv(filename, sep='\t', index=False)
        print(f"(save_ATEM_raw_data) 保存成功：{filename}")
        status = "saved"
    except Exception as e:
        status = "error"
        error_msg = str(e)
    return status

def overlap_ATEM_raw_data_old(Line: pd.DataFrame, overlap_num=10):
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

def overlap_ATEM_raw_data(Line: pd.DataFrame, overlap_num=10):
    ptCount = Line.shape[0]
    ptUsed = int(ptCount / overlap_num) * overlap_num
    rowsNum = int(ptUsed / overlap_num)
    
    def smart_agg(block, col):
        """智能聚合单列"""
        values = block[col]
        
        # 尝试数值平均
        try:
            numeric_vals = pd.to_numeric(values, errors='coerce')
            if numeric_vals.notna().all():
                return numeric_vals.mean()
        except:
            pass
        
        # 尝试时间格式（HH:MM:SS）
        if values.str.contains(':').all():
            seconds = values.str.split(':').apply(
                lambda x: int(x[0])*3600 + int(x[1])*60 + float(x[2])
            )
            avg_sec = seconds.mean()
            h, rem = divmod(int(avg_sec), 3600)
            m, s = divmod(rem, 60)
            return f"{h:02d}:{m:02d}:{s:06.3f}"
        
        # 字符串：取众数
        mode_val = values.mode()
        return mode_val[0] if len(mode_val) > 0 else values.iloc[0]
    
    # 逐块处理
    results = []
    for j in range(rowsNum):
        start = j * overlap_num
        end = (j + 1) * overlap_num
        block = Line.iloc[start:end]
        
        row = {col: smart_agg(block, col) for col in Line.columns}
        results.append(row)
    
    return pd.DataFrame(results)

if __name__ == "__main__":
    print(f"filename:{__file__}")
    Z = np.random.rand(10, 10)
    brushes = z_to_color(Z)
    print(brushes)