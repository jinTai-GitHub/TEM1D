from ast import mod
import os
import json
from turtle import mode
from typing import List, Dict, Optional, Any
from dataclasses import dataclass, asdict
import pandas as pd
import numpy as np
import gui_utls
import gui_DataProvider
class ATEMData:
    """ATEM数据类 - 负责数据读取、存储和基础处理"""
    def __init__(self, path, name, hm_times=[], hm_columns=[], lm_times=[], lm_columns=[], maskPath="Unknown"):
        self._path = path
        self.hm_times = np.r_[hm_times]  # 从 workspace 传入
        self.lm_times = np.r_[lm_times]  # 从 workspace 传入
        self.hm_columns = hm_columns  # 从 workspace 传入
        self.lm_columns = lm_columns  # 从 workspace 传入
        self._name = name
        #检查输入数据是否符合要求
        self._validate_()
        self._data = None          # 主数据 DataFrame
        self._status = "unloaded"  # unloaded/loaded/error
        
        #inverted 为 True 表示反演成功
        self._inverted = False
        self.reLM_times = None
        self.reHM_times = None
        self.reLM_columns = None
        self.reHM_columns = None
        self.mods_thickness = None
        self.mods_id = None
        bool_mask = (maskPath != "") and (maskPath != "Unknown") and (maskPath is not None)
        self._maskPath = maskPath if bool_mask else None
        self.mask_npz = None
        self._lm_mask = None
        self._hm_mask = None
        #加载数据，更新上面的参数
        self._load_data(self._path)

    @property
    def path(self):
        return self._path

    @property
    def maskPath(self):
        return self._maskPath
    
    @property
    def maskEnabled(self):
        return (self._lm_mask is not None) and (self._hm_mask is not None)

    @property
    def name(self):
        return self._name

    @property
    def data(self):
        if self._status != "loaded":
            raise ValueError("ATEMData:数据尚未加载")
        else:
            return self._data
    
    @property
    def status(self):
        return self._status

    @property
    def inverted(self):
        return self._inverted

    @property
    def header(self):
        if self._status != "loaded":
            raise ValueError("ATEMData:数据尚未加载")
        else:
            return self._data.columns
    

    def _validate_(self):
        if self.hm_times is None and self.lm_times is None:
            raise ValueError("ATEMData:需要提供 hm_times 或 lm_times")
        if self.hm_columns is None and self.lm_columns is None:
            raise ValueError("ATEMData:需要提供 hm_columns 或 lm_columns")
        if np.r_[self.hm_times].shape[0] != np.r_[self.hm_columns].shape[0]:
            raise ValueError("ATEMData:hm_times 和 hm_columns 长度不匹配")
        if np.r_[self.lm_times].shape[0] != np.r_[self.lm_columns].shape[0]:
            raise ValueError("ATEMData:lm_times 和 lm_columns 长度不匹配")
        return True
    
    def _load_data(self, in_path):
        """内部加载方法"""
        try:
            self._data, self._status = gui_utls.load_ATEM_raw_data(in_path)
        except Exception as e:
            self._status = "error"
            self.error_msg = str(e)
        #检查是否反演成功
        if self._status == "loaded":
            columns = self.data.columns
            for col in columns:
                if "mod_" in col:
                    self._inverted = True
                    self.set_inverted_infos()
        if self.maskPath is not None:
            self._load_ATEM_mask(self.maskPath)
    
    def set_inverted_infos(self):
        if self._inverted ==False:
            return
        #获取反演模型层厚信息
        columns = self.data.columns
        model_columns = [x for x in columns if "mod_" in x]
        model_thickness_str = [x.split(",")[1] for x in model_columns]#获取模型厚度 [(thick)...]
        model_id_str = [x.split(",")[0] for x in model_columns]
        model_thickness = [float(x.split("(")[1].split(")")[0]) for x in model_thickness_str] #获取模型厚度 [thick...]
        model_id = [int(x.split("mod_")[1]) for x in model_id_str] # 去除 "mod_"
        #重建数据有哪些列， 获取这些列的时间，建立对应关系
        reColumns = [x for x in columns if x.startswith("re")]
        re_hm_times = []
        re_hm_columns = []
        re_lm_times = []
        re_lm_columns = []
        for x in reColumns:
            x_ori_column = x.split("re")[1] #获取原始列名
            for idh,hm_col in enumerate(self.hm_columns):
                if x_ori_column == hm_col:
                    re_hm_times.append(float(self.hm_times[idh]))
                    re_hm_columns.append(x)
                    break
            else:
                for idl,lm_col in enumerate(self.lm_columns):
                    if x_ori_column == lm_col:
                        re_lm_times.append(float(self.lm_times[idl]))
                        re_lm_columns.append(x)
                        break
        self.reLM_times = re_lm_times
        self.reHM_times = re_hm_times
        self.reLM_columns = re_lm_columns
        self.reHM_columns = re_hm_columns
        self.mods_thickness = model_thickness
        self.model_columns = model_columns

    def _load_ATEM_mask(self, in_path):
        if in_path is None:
            return None
        if not os.path.exists(in_path):
            return None
        self.mask_npz = np.load(in_path)
        self._lm_mask, self._hm_mask = self.mask_npz['lm_mask'], self.mask_npz['hm_mask']
        self._lm_data, self._hm_data = self.mask_npz['lm_data'], self.mask_npz['hm_data']
        return 
    
    def getMaskedData(self):
        return (self._lm_data, self._lm_mask), (self._hm_data, self._hm_mask)

    def set_mask_file(self, in_path):
        #检查文件是否存在
        if not os.path.exists(in_path):
            return
        self._maskPath = in_path 
        self._load_ATEM_mask(in_path)

    # ========== 数据查询接口（供GUI调用） ==========
    def get_for_plot(self):
        """获取空间坐标 [x, y, z] 数组,获取数据用于绘图"""
        if self._data is None:
            return None, None, None
        galts = self._data['galt,(m)'].values #飞机高度
        Ralts = self._data['Ralt,(m)'].values #发射装置距离地面的高度， Ralts = galts - 缆线高度
        distance_airplane_to_coils = 36
        locz = galts-Ralts-distance_airplane_to_coils
        figureType = "scatter"
        return (self._data['lon,(DEG.MM.SS.SS)'].values, 
                self._data['lat,(DEG.MM.SS.SS)'].values,
                self._data['utmx,(m)'].values, 
                self._data['utmy,(m)'].values, 
                locz), figureType
    
    def get_time_series(self, point_index=None):
        """
        获取指定测点、子集或全部测点的时间序列
        
        Parameters
        ----------
        point_index : int, array-like, slice, or None, optional
            - int          : 单个测点索引
            - None         : 返回全部测点（默认）
            - list/array/slice : 返回指定子集
        
        Returns
        -------
        ((hm_times, _hm_data), (lm_times, _lm_data))
            - 单点时 _hm_data/_lm_data 形状为 (nTimes,)
            - 多点时 _hm_data/_lm_data 形状为 (nPoints, nTimes)
        """
        if self._status != "loaded":
            return None
        try:
            hm_datas = self._data[self.hm_columns]
            lm_datas = self._data[self.lm_columns]
            
            if point_index is None:
                # 全部测点：直接取底层二维数组
                hm_vals = hm_datas.values      # (nPoints, nTimes)
                lm_vals = lm_datas.values
            elif isinstance(point_index, (int, np.integer)):
                # 单个测点：退化为 1D
                hm_vals = hm_datas.iloc[point_index, :].values   # (nTimes,)
                lm_vals = lm_datas.iloc[point_index, :].values
            else:
                # 列表、numpy 数组、slice 等
                hm_vals = hm_datas.iloc[point_index, :].values   # (nSelected, nTimes)
                lm_vals = lm_datas.iloc[point_index, :].values
            
            return (self.hm_times, hm_vals), (self.lm_times, lm_vals)
        except Exception as e:
            print(f"(get_time_series)获取时间序列失败: {e}")
            return None

    def getDataFrameProvider(self):
        """
        获取指定测点的详细信息，对于反演结果，可能有反演结果模型
        """
        if self._status != "loaded":
            return None
        try:
            return self._data,self.curves_extractor, self.model_extractor, self.info_extractor
        except Exception as e:
            print(f"(getDataFrameProvider)获取provider序列失败: {e}")
            return None

    def data_extracter(self, point_index,columns):
        if self._status != "loaded":
            return None
        try:
            return self._data[columns].iloc[point_index,:].tolist()
        except Exception as e:
            print(f"(data_extracter)获取时间序列失败: {e}")
            return None
    
    def curves_extractor(self, row):
        """
        提供绘图数据
        """
        if self._status != "loaded":
            return None
        xArrs=[]
        yArrs=[]
        labels=[]
        colors=[]
        obs_hm_datas = self.data_extracter(row, self.hm_columns) #观测数据hm
        obs_lm_datas = self.data_extracter(row, self.lm_columns) #观测数据lm
        
        xArrs.append(self.hm_times)
        xArrs.append(self.lm_times)
        yArrs.append(obs_hm_datas)
        yArrs.append(obs_lm_datas)
        labels.append("HM观测数据")
        labels.append("LM观测数据")
        colors.append('#D62728')
        colors.append('#1F77B4')
        #若是反演了，提供重建的数据
        if self._inverted:
            re_hm_datas = self.data_extracter(row, self.reHM_columns) #反演数据hm
            re_lm_datas = self.data_extracter(row, self.reLM_columns) #反演数据lm
            if re_hm_datas:
                xArrs.append(self.reHM_times)
                yArrs.append(re_hm_datas)
                labels.append("HM重建数据")
                colors.append('#FF7F0E')
            if re_lm_datas:
                xArrs.append(self.reLM_times)
                yArrs.append(re_lm_datas)
                labels.append("LM重建数据")
                colors.append('#2CA02C')
        return {"x_list":xArrs, "y_list":yArrs, "labels":labels, "colors":colors}

    def model_extractor(self, row):
        """
        提取反演模型
        """
        if self._inverted:
            return {'z_arr': self.mods_thickness,
                    'param_arr': self.data_extracter(row, self.model_columns), 
                    'param_name': 'Resistivity'}
        else:
            return None

    def info_extractor(self, row):
        if self._inverted:
            columns = self.data.columns
            infoAll_columns = [c for c in columns]
            info_data = self.data_extracter(row, infoAll_columns)
            return {'columns': infoAll_columns, 'data_row': info_data}
        else:
            return None


class WorkspaceError(Exception):
    pass

class WorkspaceNotFoundError(WorkspaceError):
    pass

class WorkspaceCorruptedError(WorkspaceError):
    pass


class Workspace:
    """工区类 - 管理 workspace.json 和数据文件"""
    CONFIG_FILENAME = 'workspace.json'
    def __init__(self, folder_path: str, create: bool = False):
        """
        Args:
            folder_path: 工区文件夹路径
            create: 如果为True, 当 workspace.json 不存在时创建新工区
        """
        self._path = folder_path
        self.name = os.path.basename(folder_path)
        self.config_path = os.path.join(self._path, self.CONFIG_FILENAME)
        
        self.data_dict = {}      # {显示名: ATEMData对象}
        self.file_list = []      # 显示名列表
        self.mask_list = []      # 坏点列表
        # 初始化配置
        if create and not os.path.exists(self.config_path):
            self._create_default_config()
        else:
            self._validate_and_load()
        
        # 扫描数据文件
        self._scan_and_load()
    
    # ========== 配置管理核心方法 ==========
    def _validate_and_load(self):
        """验证并加载现有工区"""
        if not os.path.exists(self.config_path):
            raise WorkspaceNotFoundError(
                f"目录 '{self.name}' 不是有效的工区\n缺少 {self.CONFIG_FILENAME}"
            )
        try:
            with open(self.config_path, 'r', encoding='utf-8') as f:
                self.config = json.load(f)
        except json.JSONDecodeError as e:
            raise WorkspaceCorruptedError(f"JSON格式错误: {e}")
        except Exception as e:
            raise WorkspaceCorruptedError(f"读取失败: {e}")
        
        # 验证必要字段
        required = ['version', 'data_format']
        for field in required:
            if field not in self.config:
                raise WorkspaceCorruptedError(f"缺少必要字段: '{field}'")
    
    def _create_default_config(self):
        """创建默认配置（用于新建工区）"""
        self.config = {
            "version": "0.1",
            "data_format": "ATEM_v1",
            "description": "新建工区",
            "distance_airplane_to_coils": 36,
            "raw_data_files": {
                "raw_data_files": [],
                "raw_data_files_renamed": []
            },
            "datas_info": {
                "hm_times": [],
                "hm_columns": [],
                "lm_times": [],
                "lm_columns": []
            }
        }
        self.save()  # 立即保存创建的文件
    
    def save(self):
        """保存配置到 workspace.json"""
        try:
            with open(self.config_path, 'w', encoding='utf-8') as f:
                json.dump(self.config, f, indent=4, ensure_ascii=False)
            return True
        except Exception as e:
            print(f"保存工区配置失败: {e}")
            return False
    
    # ========== 便捷属性访问器 ==========
    @property
    def path(self) -> str:
        """工区文件夹路径"""
        return self._path
    
    @property
    def version(self) -> str:
        return self.config.get('version', 'unknown')
    
    @property
    def description(self) -> str:
        return self.config.get('description', '')
    
    @description.setter
    def description(self, value: str):
        """修改描述并自动保存"""
        self.config['description'] = value
        self.save()
    
    @property
    def distance(self) -> float:
        """飞机到线圈距离"""
        return self.config.get('distance_airplane_to_coils', 36.0)
    
    @property
    def hm_times(self) -> List[float]:
        """高 Moment 时间序列"""
        return self.config.get('datas_info', {}).get('hm_times', [])
    
    @property
    def lm_times(self) -> List[float]:
        """低 Moment 时间序列"""
        return self.config.get('datas_info', {}).get('lm_times', [])
    
    @property
    def hm_columns(self) -> List[str]:
        """高 Moment 数据列名"""
        return self.config.get('datas_info', {}).get('hm_columns', [])
    
    @property
    def lm_columns(self) -> List[str]:
        """低 Moment 数据列名"""
        return self.config.get('datas_info', {}).get('lm_columns', [])
    
    # ========== 数据文件管理 ==========
    
    def _scan_and_load(self):
        """根据配置加载原始数据文件"""
        raw_data_section = self.config.get('raw_data_files', {})
        raw_files = raw_data_section.get('raw_data_files', [])
        display_names = raw_data_section.get('raw_data_files_renamed', [])
        mask_files = raw_data_section.get('mask_files', [])

        if len(raw_files) != len(display_names):
            print(f"警告: raw_data_files 和 renamed 长度不匹配: {len(raw_files)} v.s. {len(display_names)}")
        if len(raw_files) != len(mask_files):
            print(f"警告: raw_data_files 和 mask_files 长度不匹配: {len(raw_files)} v.s. {len(mask_files)}")
        self.data_dict.clear()
        self.file_list.clear()
        self.mask_list.clear()


        for filename, display_name, mask_file in zip(raw_files, display_names, mask_files):
            full_path = os.path.join(self._path, filename)
            bool_mask = (mask_file != "") and (mask_file != "Unknown")
            print(f"{filename}, {display_name}, {mask_file}, {bool_mask}")
            mask_full_path = os.path.join(self._path, mask_file) if bool_mask else None
            if os.path.exists(full_path):
                data_obj = ATEMData(full_path, name=display_name, hm_times=self.hm_times, lm_times=self.lm_times, hm_columns=self.hm_columns, lm_columns=self.lm_columns, maskPath=mask_full_path)
                self.data_dict[display_name] = data_obj
                self.file_list.append(display_name)
            else:
                print(f"警告: 找不到数据文件 {filename}")
    
    def add_raw_data(self, filename: str, display_name: str, mask_file: str = "Unknown", auto_save: bool = True):
        """
        添加新的原始数据文件记录
        Args:
            filename: 实际文件路径（如 'path_to/data.txt'）
            display_name: 显示名称（如 '测线T06'）
            auto_save: 是否自动保存配置
        """
        raw_section = self.config.setdefault('raw_data_files', {})
        raw_files = raw_section.setdefault('raw_data_files', [])
        renamed = raw_section.setdefault('raw_data_files_renamed', [])
        mask_files = raw_section.setdefault('mask_files', [])
        if display_name in renamed:
            raise ValueError(f"显示名 '{display_name}' 已存在")
        
        raw_files.append(filename)
        renamed.append(display_name)
        mask_files.append(mask_file)

        # 立即加载数据
        if os.path.exists(filename):
            self.data_dict[display_name] = ATEMData(filename, name=display_name, hm_times=self.hm_times, lm_times=self.lm_times, hm_columns=self.hm_columns, lm_columns=self.lm_columns, maskPath=mask_file)
            self.file_list.append(display_name)
        if auto_save:
            self.save()

    def update_raw_data(self, display_name: str, filename: str, mask_file: str = "Unknown", auto_save: bool = True):
        """更新原始数据文件记录"""
        raw_section = self.config.get('raw_data_files', {})
        raw_files = raw_section.get('raw_data_files', [])
        renamed = raw_section.get('raw_data_files_renamed', [])
        mask_files = raw_section.get('mask_files', [])
        idx = renamed.index(display_name)
        raw_files[idx] = filename
        mask_files[idx] = mask_file
        print(f"[update_raw_data] idx: {idx}, name: {display_name}, filename: {filename}, mask_file: {mask_file}")
        if auto_save:
            self.save()


    def remove_raw_data(self, display_name: str, auto_save: bool = True):
        """移除数据文件记录"""
        raw_section = self.config.get('raw_data_files', {})
        raw_files = raw_section.get('raw_data_files', [])
        renamed = raw_section.get('raw_data_files_renamed', [])
        if display_name not in renamed:
            return False
        idx = renamed.index(display_name)
        raw_files.pop(idx)
        renamed.pop(idx)
        # 从内存中移除
        if display_name in self.data_dict:
            del self.data_dict[display_name]
        if display_name in self.file_list:
            self.file_list.remove(display_name)
        
        if auto_save:
            self.save()
        return True
    
    # ========== 数据信息操作 ==========
    def update_times(self, data_type: str, times: List[float], auto_save: bool = True):
        """
        更新时间序列
        
        Args:
            data_type: 'hm' 或 'lm'
            times: 时间列表
        """
        datas_info = self.config.setdefault('datas_info', {})
        key = f"{data_type}_times"
        datas_info[key] = times
        if auto_save:
            self.save()
    
    def update_columns(self, data_type: str, columns: List[str], auto_save: bool = True):
        """更新列名"""
        datas_info = self.config.setdefault('datas_info', {})
        key = f"{data_type}_columns"
        datas_info[key] = columns
        if auto_save:
            self.save()
    
    # ========== 通用查询接口（保持兼容） ==========
    def get_config(self, key: str, default=None):
        """获取任意配置项（兼容旧代码）"""
        return self.config.get(key, default)
    
    def set_config(self, key: str, value: Any, auto_save: bool = True):
        """设置任意配置项"""
        keys = key.split('.')
        target = self.config
        # 支持嵌套键，如 'datas_info.hm_times'
        for k in keys[:-1]:
            target = target.setdefault(k, {})
        target[keys[-1]] = value
        if auto_save:
            self.save()
    
    def get_data(self, display_name: str):
        """根据显示名获取数据对象"""
        return self.data_dict.get(display_name)
    
    def get_file_list(self):
        """返回文件列表供GUI显示"""
        return [f"{name} ({obj.status})" for name, obj in self.data_dict.items()]
    
    def get_raw_data_mapping(self) -> Dict[str, str]:
        """获取显示名到文件名的映射"""
        raw_section = self.config.get('raw_data_files', {})
        raw_files = raw_section.get('raw_data_files', [])
        renamed = raw_section.get('raw_data_files_renamed', [])
        return dict(zip(renamed, raw_files))


# ========== 使用示例 ==========

"""
# 1. 打开现有工区
ws = Workspace("/path/to/project")

# 2. 创建新工区
ws = Workspace("/path/to/new_project", create=True)
ws.description = "某矿区TEM数据"  # 自动保存

# 3. 添加数据文件
ws.add_raw_data("T06_data.txt", "测线T06")

# 4. 获取时间序列（便捷属性）
hm_t = ws.hm_times  # 直接获取列表
lm_t = ws.lm_times

# 5. 修改并保存
ws.update_times('hm', [0.001, 0.002, 0.003])
ws.update_columns('hm', ['Bz1', 'Bz2', 'Bz3'])

# 6. 通用配置操作
ws.set_config('distance_airplane_to_coils', 40.0)
ws.set_config('custom_param.value', 123)  # 创建嵌套配置
"""

if __name__ == "__main__":
    print(f"filename:{__file__}")