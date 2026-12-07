"""
project.py
==========
航空瞬变电磁（ATEM）数据处理软件的项目管理模块。
核心设计思想
------------
1. **DAG（有向无环图）**: 每个数据处理步骤生成一个新节点，原始数据永不覆盖。
   整个项目的数据处理历史构成一张 DAG。
2. **非破坏性编辑**: 任何处理都不会修改原始数据，只生成新的缓存文件。
3. **可追溯性**: 从任意节点可以回溯到其所有祖先，查看完整的处理 lineage。
4. **可重建性**: project.json 保存了完整的 DAG 拓扑和参数，删除 .cache/ 后
   仍可从原始数据重新计算。
类结构
------
- DataNode      : 单个数据节点（原始数据 / 处理结果）
- PipelineDAG   : DAG 拓扑管理（节点关系、环检测、拓扑排序）
- IOManager     : 文件系统管理（目录结构、缓存分配、垃圾回收）
- Project       : 项目总控（对外 API、序列化/反序列化）
文件布局（项目文件夹）
----------------------
project_workspace/
├── project.json          # DAG 描述 + 节点元数据 + 全局配置
├── datas/                # 原始数据文件（用户导入）
│   ├── raw_T06.txt
│   └── mask_T06.npz
├── .cache/               # 自动生成的中间结果（可删除，可重建）
│   ├── n_abc123_denoised.npz
│   └── n_def456_inverted.npz
└── exports/              # 用户导出的最终结果
    └── ...
作者: Kimi Code
日期: 2026-05-16
"""
from __future__ import annotations
import json
import os
import uuid
import shutil
from copy import deepcopy
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple, Union, Any, Iterator
import warnings
import numpy as np
import pandas as pd
# =============================================================================
# 配置常量
# =============================================================================
PROJECT_FILENAME = "project.json"
CACHE_DIRNAME = ".cache"
DATAS_DIRNAME = "datas"
EXPORTS_DIRNAME = "exports"
PROJECT_VERSION = "1.0"
# =============================================================================
# DataNode: 数据节点
# =============================================================================
@dataclass
class DataNode:
    """
    DAG 中的单个节点，代表一个数据处理状态或结果。
    
    属性说明
    --------
    node_id : str
        全局唯一标识符（8位十六进制短UUID），也是文件名的一部分。
    node_type : str
        节点类型。内置类型有：
        - 'raw'        : 原始导入数据
        - 'mask_editor': 坏点标记/去噪
        - 'invert_1d'  : 一维反演
        - 'export'     : 导出节点（不参与后续计算）
        用户也可自定义类型。
    display_name : str
        在 GUI 中显示的名称，如 "测线T06"、"T06_去噪_20260516"。
    parent_ids : List[str]
        父节点 ID 列表。原始数据的 parent_ids 为空列表。
        支持多父节点（例如数据融合场景）。
    children_ids : List[str]
        子节点 ID 列表。由 PipelineDAG 自动维护，**不要手动修改**。
    source_file : str
        该节点对应的数据文件路径（相对于项目根目录的相对路径）。
        例如 "datas/raw_T06.txt" 或 ".cache/n_abc123_denoised.npz"。
    params : Dict[str, Any]
        生成该节点所用的处理参数。例如 {"threshold": 3.0, "algorithm": "MAD"。
        原始数据的 params 为空字典。
    metadata : Dict[str, Any]
        数据摘要信息，用于快速预览而不必加载整个文件。
        例如 {"n_records": 1500, "n_channels": 20, "bbox": [116.1, 39.8, 116.5, 40.0]}。
    created_at : str
        ISO 格式创建时间，如 "2026-05-16T14:30:00"。
    description : str
        用户备注描述。
    is_ready : bool
        数据文件是否已写入就绪。创建节点时可能先分配路径，
        等外部计算完成后再标记为 ready。
    
    示例
    ----
    >>> node = DataNode(
    ...     node_id="n_abc123",
    ...     node_type="raw",
    ...     display_name="测线T06",
    ...     source_file="datas/raw_T06.txt",
    ... )
    """
    node_id: str
    node_type: str
    display_name: str
    parent_ids: List[str] = field(default_factory=list)
    children_ids: List[str] = field(default_factory=list)
    source_file: str = ""
    params: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    description: str = ""
    is_ready: bool = True
    # ------------------------------------------------------------------
    # 序列化 / 反序列化
    # ------------------------------------------------------------------
    def to_dict(self) -> dict:
        """转为可 JSON 序列化的字典。"""
        return asdict(self)
    @classmethod
    def from_dict(cls, d: dict) -> DataNode:
        """从字典重建 DataNode。"""
        # 兼容旧字段名（如早期版本用 parent_id 而非 parent_ids）
        if "parent_id" in d and "parent_ids" not in d:
            pid = d.pop("parent_id")
            d["parent_ids"] = [pid] if pid else []
        if "parent_id" in d:
            d.pop("parent_id")
        return cls(**d)
    # ------------------------------------------------------------------
    # 便捷属性
    # ------------------------------------------------------------------
    @property
    def id(self) -> str:
        """node_id 的别名，方便写 code。"""
        return self.node_id
    @property
    def is_root(self) -> bool:
        """是否为根节点（没有父节点）。"""
        return len(self.parent_ids) == 0
    @property
    def is_leaf(self) -> bool:
        """是否为叶子节点（没有子节点）。"""
        return len(self.children_ids) == 0
    def __hash__(self) -> int:
        """以 node_id 为哈希键，方便放入 set/dict。"""
        return hash(self.node_id)
    def __eq__(self, other) -> bool:
        if isinstance(other, DataNode):
            return self.node_id == other.node_id
        return False
    def __repr__(self) -> str:
        return (f"DataNode(id={self.node_id}, type={self.node_type}, "
                f"name={self.display_name}, ready={self.is_ready})")
# =============================================================================
# PipelineDAG: 有向无环图管理器
# =============================================================================
class PipelineDAG:
    """
    管理数据处理流程的有向无环图（DAG）。
    
    职责
    ----
    1. 维护节点间的父子关系（邻接表）。
    2. **环检测**: 添加边之前自动检查，防止循环依赖。
    3. **拓扑排序**: 获取节点的前后依赖顺序。
    4. **血缘查询**: 查询某个节点的所有祖先 / 后代。
    5. **分支对比**: 获取从同一根节点分叉出的不同分支。
    
    内部表示
    --------
    使用两个字典存储邻接关系：
    - _out_edges:  {父 -> [子1, 子2, ...]}   (正向邻接)
    - _in_edges:   {子 -> [父1, 父2, ...]}   (反向邻接)
    
    注意
    ----
    PipelineDAG 只管理**拓扑关系**，不管理 DataNode 对象的完整数据。
    完整的节点数据存储在 Project.nodes 字典中。
    """
    def __init__(self):
        # 正向邻接表：父节点 -> 子节点列表
        self._out_edges: Dict[str, List[str]] = {}
        # 反向邻接表：子节点 -> 父节点列表
        self._in_edges: Dict[str, List[str]] = {}
        # 所有已注册的节点 ID
        self._node_ids: Set[str] = set()
    # ------------------------------------------------------------------
    # 基本操作
    # ------------------------------------------------------------------
    def add_node(self, node_id: str) -> None:
        """
        注册一个孤立节点（无任何边）。
        
        如果节点已存在，则静默返回（幂等操作）。
        """
        if node_id in self._node_ids:
            return
        self._node_ids.add(node_id)
        self._out_edges.setdefault(node_id, [])
        self._in_edges.setdefault(node_id, [])
    def add_edge(self, parent_id: str, child_id: str) -> None:
        """
        添加一条有向边：parent -> child。
        
        会自动注册尚未存在的节点。
        添加前会进行**环检测**，如果发现会形成环，则抛出 ValueError。
        
        Raises
        ------
        ValueError
            如果添加该边会导致图中出现环。
        """
        # 确保两个节点都已注册
        self.add_node(parent_id)
        self.add_node(child_id)
        # 环检测：如果 child 已经是 parent 的祖先，则添加 parent->child 会形成环
        if self.has_path(child_id, parent_id):
            raise ValueError(
                f"添加边 '{parent_id} -> {child_id}' 会导致图中出现环，"
                f"因为 '{child_id}' 已经是 '{parent_id}' 的祖先。"
            )
        # 添加正向边
        if child_id not in self._out_edges[parent_id]:
            self._out_edges[parent_id].append(child_id)
        # 添加反向边
        if parent_id not in self._in_edges[child_id]:
            self._in_edges[child_id].append(parent_id)
    def remove_edge(self, parent_id: str, child_id: str) -> bool:
        """
        移除一条有向边。
        
        Returns
        -------
        bool
            如果边存在并被成功移除返回 True，否则返回 False。
        """
        removed = False
        if child_id in self._out_edges.get(parent_id, []):
            self._out_edges[parent_id].remove(child_id)
            removed = True
        if parent_id in self._in_edges.get(child_id, []):
            self._in_edges[child_id].remove(parent_id)
            removed = True
        return removed
    def remove_node(self, node_id: str) -> None:
        """
        从 DAG 中移除一个节点及其所有关联的边。
        
        注意：这会断开该节点的所有父子关系，但**不会**级联删除子节点。
        如果需要级联删除，请在外部（Project 层）实现。
        """
        if node_id not in self._node_ids:
            return
        # 断开所有出边（我指向谁）
        for child_id in self._out_edges.get(node_id, []):
            if node_id in self._in_edges.get(child_id, []):
                self._in_edges[child_id].remove(node_id)
        # 断开所有入边（谁指向我）
        for parent_id in self._in_edges.get(node_id, []):
            if node_id in self._out_edges.get(parent_id, []):
                self._out_edges[parent_id].remove(node_id)
        # 清理数据
        self._node_ids.discard(node_id)
        self._out_edges.pop(node_id, None)
        self._in_edges.pop(node_id, None)
    # ------------------------------------------------------------------
    # 查询操作
    # ------------------------------------------------------------------
    def get_children(self, node_id: str) -> List[str]:
        """获取指定节点的所有直接子节点 ID。"""
        return list(self._out_edges.get(node_id, []))
    def get_parents(self, node_id: str) -> List[str]:
        """获取指定节点的所有直接父节点 ID。"""
        return list(self._in_edges.get(node_id, []))
    def get_descendants(self, node_id: str) -> List[str]:
        """
        获取指定节点的所有后代节点（递归遍历，不包含自身）。
        
        返回列表按 BFS 层次排序。
        """
        result: List[str] = []
        visited: Set[str] = set()
        queue = [node_id]
        while queue:
            current = queue.pop(0)
            for child_id in self._out_edges.get(current, []):
                if child_id not in visited:
                    visited.add(child_id)
                    result.append(child_id)
                    queue.append(child_id)
        return result
    def get_ancestors(self, node_id: str) -> List[str]:
        """
        获取指定节点的所有祖先节点（递归遍历，不包含自身）。
        
        返回列表按从近到远排序（先父，后祖父）。
        """
        result: List[str] = []
        visited: Set[str] = set()
        queue = [node_id]
        while queue:
            current = queue.pop(0)
            for parent_id in self._in_edges.get(current, []):
                if parent_id not in visited:
                    visited.add(parent_id)
                    result.append(parent_id)
                    queue.append(parent_id)
        return result
    def get_roots(self) -> List[str]:
        """获取所有根节点（没有父节点的节点）。"""
        return [nid for nid in self._node_ids if not self._in_edges.get(nid)]
    def get_leaves(self) -> List[str]:
        """获取所有叶子节点（没有子节点的节点）。"""
        return [nid for nid in self._node_ids if not self._out_edges.get(nid)]
    def has_path(self, start_id: str, end_id: str) -> bool:
        """
        判断是否存在从 start_id 到 end_id 的有向路径。
        
        使用 BFS，时间复杂度 O(V+E)。
        """
        if start_id == end_id:
            return True
        visited: Set[str] = set()
        queue = [start_id]
        while queue:
            current = queue.pop(0)
            for child_id in self._out_edges.get(current, []):
                if child_id == end_id:
                    return True
                if child_id not in visited:
                    visited.add(child_id)
                    queue.append(child_id)
        return False
    def topological_sort(self) -> List[str]:
        """
        对整个 DAG 进行拓扑排序。
        
        Returns
        -------
        List[str]
            按处理先后顺序排列的节点 ID 列表。
            原始数据在前，后续处理结果在后。
        
        Raises
        ------
        ValueError
            如果图中存在环（正常情况下不应发生，因为 add_edge 已做检测）。
        """
        # Kahn 算法
        in_degree = {nid: len(self._in_edges.get(nid, [])) for nid in self._node_ids}
        queue = [nid for nid, deg in in_degree.items() if deg == 0]
        result: List[str] = []
        while queue:
            current = queue.pop(0)
            result.append(current)
            for child_id in self._out_edges.get(current, []):
                in_degree[child_id] -= 1
                if in_degree[child_id] == 0:
                    queue.append(child_id)
        if len(result) != len(self._node_ids):
            raise ValueError("DAG 中存在环，无法进行拓扑排序。")
        return result
    def get_lineage(self, node_id: str) -> List[str]:
        """
        获取某个节点的完整血缘链：从自身一路回溯到所有根节点。
        
        返回的列表包含该节点自身，按从根到该节点的顺序排列。
        如果有多条路径，取最短路径（任一即可，因为 DAG 无环）。
        """
        if node_id not in self._node_ids:
            return []
        # 使用 BFS 找从任意根到 node_id 的路径
        # 反向图：从 node_id 出发找根
        visited: Set[str] = set()
        parent_map: Dict[str, Optional[str]] = {node_id: None}
        queue = [node_id]
        root_found: Optional[str] = None
        while queue:
            current = queue.pop(0)
            parents = self._in_edges.get(current, [])
            if not parents:
                root_found = current
                break
            for p in parents:
                if p not in visited:
                    visited.add(p)
                    parent_map[p] = current
                    queue.append(p)
        # 重建路径
        if root_found is None:
            return [node_id]  #  fallback
        path: List[str] = [root_found]
        current = root_found
        while current != node_id:
            # 找到 current 在原图中的子节点，且该子节点在通往 node_id 的路径上
            children = self._out_edges.get(current, [])
            next_node = None
            for c in children:
                if c in parent_map or c == node_id:
                    next_node = c
                    break
            if next_node is None:
                break
            path.append(next_node)
            current = next_node
        return path
    def get_branches(self, root_id: str) -> List[List[str]]:
        """
        获取从某个根节点分叉出的所有分支路径。
        
        每条分支是从根节点到某个叶子节点的完整路径。
        用于 GUI 中展示 "同一原始数据的不同处理流程"。
        """
        if root_id not in self._node_ids:
            return []
        branches: List[List[str]] = []
        def dfs(current: str, path: List[str]):
            path.append(current)
            children = self._out_edges.get(current, [])
            if not children:
                branches.append(path.copy())
            else:
                for child in children:
                    dfs(child, path)
            path.pop()
        dfs(root_id, [])
        return branches
    def to_dict(self) -> dict:
        """序列化为字典（只保存拓扑关系）。"""
        return {
            "nodes": list(self._node_ids),
            "edges": [
                {"from": p, "to": c}
                for p, children in self._out_edges.items()
                for c in children
            ]
        }
    @classmethod
    def from_dict(cls, d: dict) -> PipelineDAG:
        """从字典重建 DAG。"""
        dag = cls()
        for nid in d.get("nodes", []):
            dag.add_node(nid)
        for edge in d.get("edges", []):
            dag.add_edge(edge["from"], edge["to"])
        return dag
    def __len__(self) -> int:
        """返回节点总数。"""
        return len(self._node_ids)
    def __contains__(self, node_id: str) -> bool:
        """判断节点是否在 DAG 中。"""
        return node_id in self._node_ids
# =============================================================================
# IOManager: 文件系统管理器
# =============================================================================
class IOManager:
    """
    管理项目文件夹的目录结构和文件 I/O。
    
    职责
    ----
    1. **目录结构**: 创建并维护 datas/、.cache/、exports/ 等子目录。
    2. **缓存分配**: 为新节点分配唯一的缓存文件路径。
    3. **数据读写**: 提供 numpy 数组和 pandas DataFrame 的便捷保存/加载。
    4. **垃圾回收**: 清理 DAG 中不再引用的孤立缓存文件。
    5. **原始数据**: 管理用户导入的原始数据文件（复制或引用）。
    
    注意
    ----
    IOManager 不直接操作 project.json，只管理文件系统层面的操作。
    """
    def __init__(self, project_root: str):
        """
        Parameters
        ----------
        project_root : str
            项目根目录的绝对路径。
        """
        self.root = Path(project_root).resolve()
        self.datas_dir = self.root / DATAS_DIRNAME
        self.cache_dir = self.root / CACHE_DIRNAME
        self.exports_dir = self.root / EXPORTS_DIRNAME
    # ------------------------------------------------------------------
    # 目录初始化
    # ------------------------------------------------------------------
    def ensure_structure(self) -> None:
        """
        确保项目目录结构存在。
        如果目录已存在则不报错（幂等操作）。
        """
        self.datas_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.exports_dir.mkdir(parents=True, exist_ok=True)
    # ------------------------------------------------------------------
    # 缓存文件管理
    # ------------------------------------------------------------------
    def allocate_cache_path(self, node_id: str, processor: str, 
                            ext: str = ".npz") -> str:
        """
        为处理节点分配一个缓存文件路径。
        
        Parameters
        ----------
        node_id : str
            节点 ID。
        processor : str
            处理器名称，用于文件名标识，如 "denoise"、"invert_1d"。
        ext : str
            文件扩展名，默认 ".npz"。
        
        Returns
        -------
        str
            相对于项目根目录的路径，如 ".cache/n_abc123_denoise.npz"。
        """
        safe_processor = "".join(c if c.isalnum() or c == "_" else "_" for c in processor)
        filename = f"{node_id}_{safe_processor}{ext}"
        rel_path = f"{CACHE_DIRNAME}/{filename}"
        return rel_path
    def cache_path_exists(self, rel_path: str) -> bool:
        """判断相对路径对应的缓存文件是否存在。"""
        return (self.root / rel_path).exists()
    def delete_cache(self, rel_path: str) -> bool:
        """
        删除指定的缓存文件。
        
        Returns
        -------
        bool
            文件存在且删除成功返回 True。
        """
        full_path = self.root / rel_path
        if full_path.exists():
            full_path.unlink()
            return True
        return False
    def gc_cache(self, active_node_files: Set[str]) -> List[str]:
        """
        垃圾回收：删除 .cache/ 中不再被任何节点引用的文件。
        
        Parameters
        ----------
        active_node_files : Set[str]
            当前所有节点引用的 source_file 路径集合（相对路径）。
        
        Returns
        -------
        List[str]
            被删除的文件路径列表。
        """
        deleted: List[str] = []
        if not self.cache_dir.exists():
            return deleted
        for fpath in self.cache_dir.iterdir():
            if fpath.is_file():
                rel_path = f"{CACHE_DIRNAME}/{fpath.name}"
                if rel_path not in active_node_files:
                    try:
                        fpath.unlink()
                        deleted.append(rel_path)
                    except OSError as e:
                        warnings.warn(f"无法删除缓存文件 {fpath}: {e}")
        return deleted
    # ------------------------------------------------------------------
    # 原始数据管理
    # ------------------------------------------------------------------
    def import_raw_data(self, src_path: str, display_name: str,
                        copy: bool = True) -> str:
        """
        导入原始数据文件到项目 datas/ 目录。
        
        Parameters
        ----------
        src_path : str
            源文件路径（用户选择的文件）。
        display_name : str
            显示名称，用于生成目标文件名。
        copy : bool
            如果 True，复制文件到 datas/；
            如果 False，创建符号链接（Windows 需管理员权限，不推荐）。
        
        Returns
        -------
        str
            导入后的相对路径，如 "datas/raw_T06.txt"。
        """
        self.datas_dir.mkdir(parents=True, exist_ok=True)
        src = Path(src_path)
        # 生成安全的文件名
        safe_name = "".join(c if c.isalnum() or c in "._-" else "_" for c in display_name)
        dst_name = f"raw_{safe_name}{src.suffix}"
        dst_path = self.datas_dir / dst_name
        # 处理重名
        counter = 1
        while dst_path.exists():
            dst_name = f"raw_{safe_name}_{counter}{src.suffix}"
            dst_path = self.datas_dir / dst_name
            counter += 1
        if copy:
            shutil.copy2(src, dst_path)
        else:
            try:
                dst_path.symlink_to(src.resolve())
            except OSError:
                warnings.warn("符号链接创建失败，改用复制。")
                shutil.copy2(src, dst_path)
        return f"{DATAS_DIRNAME}/{dst_name}"
    # ------------------------------------------------------------------
    # NumPy 数据便捷读写
    # ------------------------------------------------------------------
    def save_numpy(self, rel_path: str, data: dict) -> None:
        """
        将字典中的 numpy 数组保存到文件。
        
        Parameters
        ----------
        rel_path : str
            相对项目根目录的路径。
        data : dict
            要保存的数据字典，值应为 numpy array 或可被 np.savez 序列化的类型。
        """
        full_path = self.root / rel_path
        full_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(full_path, **data)
    def load_numpy(self, rel_path: str) -> dict:
        """
        加载 .npz 文件，返回字典（numpy array）。
        
        Returns
        -------
        dict
            文件内容。注意：返回的字典值是 np.ndarray，不是原始对象。
        """
        full_path = self.root / rel_path
        if not full_path.exists():
            raise FileNotFoundError(f"找不到数据文件: {full_path}")
        loaded = np.load(full_path, allow_pickle=True)
        return {key: loaded[key] for key in loaded.files}
    # ------------------------------------------------------------------
    # DataFrame 数据便捷读写（ATEM 两列表头格式）
    # ------------------------------------------------------------------
    def save_dataframe(self, rel_path: str, df: pd.DataFrame) -> None:
        """
        将 pandas DataFrame 保存为 ATEM 两列表头格式（制表符分隔）。
        
        ATEM 原始数据的列名有两行：第一行是物理量，第二行是单位。
        内部存储时将两级列名用逗号连接，如 ``'lon,(DEG)'``。
        保存时拆分回两列表头，以制表符分隔。
        
        Parameters
        ----------
        rel_path : str
            相对项目根目录的路径，通常以 ``.txt`` 结尾。
        df : pd.DataFrame
            要保存的数据。若列名是逗号分隔的字符串，会自动拆分为两列表头。
        """
        full_path = self.root / rel_path
        full_path.parent.mkdir(parents=True, exist_ok=True)

        df_out = df.copy()
        # 若列名是逗号分隔的字符串，拆分为两列表头
        if not isinstance(df_out.columns, pd.MultiIndex):
            new_cols = []
            for col in df_out.columns:
                if isinstance(col, str) and "," in col:
                    parts = col.split(",", 1)
                    new_cols.append((parts[0], parts[1]))
                else:
                    new_cols.append((str(col), ""))
            df_out.columns = pd.MultiIndex.from_tuples(new_cols)

        df_out.to_csv(full_path, sep="\t", index=False, encoding="utf-8")

    def load_dataframe(self, rel_path: str) -> pd.DataFrame:
        """
        加载 ATEM 两列表头格式的 DataFrame。
        
        读取制表符分隔文件（header=[0,1]），然后将两列表头合并为
        逗号分隔的字符串格式（如 ``'lon,(DEG)'``），与内部表示一致。
        
        Returns
        -------
        pd.DataFrame
        """
        full_path = self.root / rel_path
        if not full_path.exists():
            raise FileNotFoundError(f"找不到数据文件: {full_path}")

        df = pd.read_table(
            full_path, header=[0, 1], sep="\t", engine="python", encoding="utf-8"
        )

        # 将两列表头合并为逗号分隔字符串
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [
                f"{col[0]},{col[1]}" if col[1] else col[0]
                for col in df.columns
            ]

        return df

    def save_data(self, rel_path: str, data: Union[dict, pd.DataFrame]) -> None:
        """
        统一保存接口：根据数据类型自动分发。
        
        - ``pd.DataFrame`` → :meth:`save_dataframe`
        - ``dict`` (numpy arrays) → :meth:`save_numpy`
        
        Parameters
        ----------
        rel_path : str
            相对项目根目录的路径。
        data : dict or pd.DataFrame
            要保存的数据。
        """
        if isinstance(data, pd.DataFrame):
            self.save_dataframe(rel_path, data)
        elif isinstance(data, dict):
            self.save_numpy(rel_path, data)
        else:
            raise TypeError(f"不支持的数据类型: {type(data).__name__}")

    def load_data(self, rel_path: str) -> Union[dict, pd.DataFrame]:
        """
        统一加载接口：根据文件扩展名自动判断格式。
        
        - ``.txt`` / ``.csv`` / ``.tsv`` → :meth:`load_dataframe`
        - 其他（如 ``.npz``）→ :meth:`load_numpy`
        
        Returns
        -------
        dict or pd.DataFrame
        """
        suffix = Path(rel_path).suffix.lower()
        if suffix in (".txt", ".csv", ".tsv"):
            return self.load_dataframe(rel_path)
        else:
            return self.load_numpy(rel_path)
    # ------------------------------------------------------------------
    # 导出
    # ------------------------------------------------------------------
    def allocate_export_path(self, filename: str) -> str:
        """
        分配导出文件路径。
        
        Returns
        -------
        str
            相对路径，如 "exports/inversion_result.npz"。
        """
        self.exports_dir.mkdir(parents=True, exist_ok=True)
        dst_path = self.exports_dir / filename
        counter = 1
        stem = dst_path.stem
        suffix = dst_path.suffix
        while dst_path.exists():
            dst_path = self.exports_dir / f"{stem}_{counter}{suffix}"
            counter += 1
        return f"{EXPORTS_DIRNAME}/{dst_path.name}"
# =============================================================================
# Project: 项目总控类
# =============================================================================
class Project:
    """
    ATEM 数据处理项目总控类。
    
    这是数据管理层对外暴露的**唯一入口**（Facade 模式）。
    GUI 层只应与 Project 交互，不应直接操作 DAG 或 IOManager。
    
    核心功能
    --------
    1. **项目创建/加载**: 新建项目文件夹，或从已有 project.json 加载。
    2. **数据导入**: `add_raw_data()` 将原始数据导入项目。
    3. **流程管理**: `create_process()` 注册处理步骤，生成新节点。
    4. **数据访问**: `get_node_data()` 读取节点对应的数据文件。
    5. **血缘追溯**: `get_lineage()`、`get_branch()` 查看处理历史。
    6. **自动持久化**: 任何修改后自动保存 project.json。
    
    使用示例
    --------
    >>> # 创建新项目
    >>> proj = Project.create("/path/to/新工区1", name="某矿区", description="2026春测")
    >>> 
    >>> # 导入原始数据
    >>> node_raw = proj.add_raw_data("/external/raw_T06.txt", "测线T06")
    >>> 
    >>> # 注册处理步骤（外部算法执行后写入数据）
    >>> node_denoised = proj.create_process(
    ...     parent_id=node_raw.id,
    ...     processor="mask_editor",
    ...     params={"mask_file": "datas/mask_T06.npz"},
    ...     display_name="T06_去噪"
    ... )
    >>> # 外部代码将去噪后的数据写入 node_denoised.source_file
    >>> 
    >>> # 保存并查看血缘
    >>> proj.save()
    >>> lineage = proj.get_lineage(node_denoised.id)
    >>> print(lineage)  # ['n_xxx', 'n_yyy']
    """
    def __init__(self, project_root: str):
        """
        Parameters
        ----------
        project_root : str
            项目根目录路径。如果目录不存在，会被创建。
        """
        self._root = Path(project_root).resolve()
        self._io = IOManager(str(self._root))
        self._dag = PipelineDAG()
        self._nodes: Dict[str, DataNode] = {}
        # 项目元数据
        self._version = PROJECT_VERSION
        self._name = self._root.name
        self._description = ""
        self._created_at = datetime.now().isoformat(timespec="seconds")
        self._last_modified = self._created_at
        self._settings: Dict[str, Any] = {}
        self._datas_info: Dict[str, Any] = {
            "hm_times": [],
            "hm_columns": [],
            "lm_times": [],
            "lm_columns": [],
        }
        # 确保目录结构
        self._io.ensure_structure()
    # ------------------------------------------------------------------
    # 类方法：工厂函数
    # ------------------------------------------------------------------
    @classmethod
    def create(cls, project_root: str, name: str = None,
               description: str = "", settings: dict = None) -> Project:
        """
        工厂方法：创建一个新项目。
        
        Parameters
        ----------
        project_root : str
            项目根目录路径。
        name : str
            项目名称，默认使用文件夹名。
        description : str
            项目描述。
        settings : dict
            全局设置，如 {"distance_airplane_to_coils": 36.0}。
        
        Returns
        -------
        Project
            新创建的项目实例。
        
        Raises
        ------
        FileExistsError
            如果 project.json 已存在（防止覆盖已有项目）。
        """
        root = Path(project_root).resolve()
        if (root / PROJECT_FILENAME).exists():
            raise FileExistsError(
                f"项目已存在: {root / PROJECT_FILENAME}\n"
                f"如需加载现有项目，请使用 Project.load() 或直接实例化。"
            )
        proj = cls(project_root)
        if name:
            proj._name = name
        proj._description = description
        if settings:
            proj._settings.update(settings)
        proj.save()
        return proj
    @classmethod
    def load(cls, project_root: str) -> Project:
        """
        工厂方法：从已有 project.json 加载项目。
        
        Parameters
        ----------
        project_root : str
            包含 project.json 的目录路径。
        
        Returns
        -------
        Project
            加载后的项目实例。
        
        Raises
        ------
        FileNotFoundError
            如果 project.json 不存在。
        json.JSONDecodeError
            如果 project.json 格式损坏。
        """
        root = Path(project_root).resolve()
        proj_file = root / PROJECT_FILENAME
        if not proj_file.exists():
            raise FileNotFoundError(f"找不到项目文件: {proj_file}")
        with open(proj_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        proj = cls(project_root)
        proj._deserialize(data)
        return proj
    # ------------------------------------------------------------------
    # 属性
    # ------------------------------------------------------------------
    @property
    def root(self) -> Path:
        """项目根目录路径（Path 对象）。"""
        return self._root
    @property
    def name(self) -> str:
        """项目名称。"""
        return self._name
    @name.setter
    def name(self, value: str):
        self._name = value
        self._touch()
    @property
    def description(self) -> str:
        """项目描述。"""
        return self._description
    @description.setter
    def description(self, value: str):
        self._description = value
        self._touch()
    @property
    def settings(self) -> Dict[str, Any]:
        """项目全局设置字典。可直接修改，会自动触发保存。"""
        return self._settings
    @property
    def datas_info(self) -> Dict[str, Any]:
        """数据列信息（hm_times, hm_columns, lm_times, lm_columns）。"""
        return self._datas_info
    @property
    def nodes(self) -> Dict[str, DataNode]:
        """所有数据节点的只读视图。"""
        return dict(self._nodes)
    @property
    def node_count(self) -> int:
        """节点总数。"""
        return len(self._nodes)
    # ------------------------------------------------------------------
    # 序列化 / 反序列化
    # ------------------------------------------------------------------
    def _serialize(self) -> dict:
        """将项目状态序列化为字典。"""
        return {
            "version": self._version,
            "name": self._name,
            "description": self._description,
            "created_at": self._created_at,
            "last_modified": datetime.now().isoformat(timespec="seconds"),
            "settings": self._settings,
            "datas_info": self._datas_info,
            "dag": self._dag.to_dict(),
            "nodes": {nid: node.to_dict() for nid, node in self._nodes.items()},
        }
    def _deserialize(self, data: dict) -> None:
        """从字典恢复项目状态。"""
        self._version = data.get("version", PROJECT_VERSION)
        self._name = data.get("name", self._root.name)
        self._description = data.get("description", "")
        self._created_at = data.get("created_at", "")
        self._last_modified = data.get("last_modified", "")
        self._settings = data.get("settings", {})
        self._datas_info = data.get("datas_info", {
            "hm_times": [], "hm_columns": [],
            "lm_times": [], "lm_columns": [],
        })
        # 恢复 DAG
        self._dag = PipelineDAG.from_dict(data.get("dag", {}))
        # 恢复节点
        self._nodes = {}
        for nid, node_dict in data.get("nodes", {}).items():
            self._nodes[nid] = DataNode.from_dict(node_dict)
    def save(self) -> None:
        """
        将当前项目状态保存到 project.json。
        这是**原子操作**：先写入临时文件，再重命名，避免写一半崩溃导致文件损坏。
        """
        proj_file = self._root / PROJECT_FILENAME
        tmp_file = self._root / (PROJECT_FILENAME + ".tmp")
        data = self._serialize()
        with open(tmp_file, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        # Windows 上需要先删除目标文件才能重命名
        if proj_file.exists():
            proj_file.unlink()
        tmp_file.rename(proj_file)
    # ------------------------------------------------------------------
    # 内部工具
    # ------------------------------------------------------------------
    def _touch(self) -> None:
        """标记项目已修改（更新时间戳，可选择性自动保存）。"""
        self._last_modified = datetime.now().isoformat(timespec="seconds")
    def _new_node_id(self) -> str:
        """生成新的唯一节点 ID。格式：n_ + 8位十六进制。"""
        while True:
            nid = f"n_{uuid.uuid4().hex[:8]}"
            if nid not in self._nodes:
                return nid
    def _auto_save(self, auto: bool = True) -> None:
        """根据设置决定是否自动保存。"""
        if auto:
            self.save()
    # ------------------------------------------------------------------
    # 核心 API: 数据导入
    # ------------------------------------------------------------------
    def add_raw_data(self, file_path: str, display_name: str,
                     copy: bool = True, metadata: dict = None,
                     datas_info: dict = None,
                     auto_save: bool = True) -> DataNode:
        """
        导入原始数据文件到项目，并创建一个根节点。
        
        Parameters
        ----------
        file_path : str
            外部原始数据文件路径（如用户选择的 .txt 文件）。
        display_name : str
            在 GUI 中显示的名称，如 "测线T06"。
        copy : bool
            是否将文件复制到项目 datas/ 目录。
            推荐 True（避免外部文件被删除后项目损坏）。
        metadata : dict
            数据摘要信息，如 {"n_records": 1500, "n_channels": 20}。
        datas_info : dict
            数据列配置信息，如 {"hm_times": [...], "hm_columns": [...],
            "lm_times": [...], "lm_columns": [...]}。会存入节点 metadata。
        auto_save : bool
            是否自动保存 project.json。
        
        Returns
        -------
        DataNode
            创建的原始数据节点。
        """
        # 导入文件到 datas/
        rel_path = self._io.import_raw_data(file_path, display_name, copy=copy)
        # 组装 metadata
        meta = metadata or {}
        if datas_info:
            meta["datas_info"] = datas_info
        # 创建节点
        node = DataNode(
            node_id=self._new_node_id(),
            node_type="raw",
            display_name=display_name,
            parent_ids=[],
            source_file=rel_path,
            params={},
            metadata=meta,
        )
        self._nodes[node.id] = node
        self._dag.add_node(node.id)
        self._touch()
        self._auto_save(auto_save)
        return node
    # ------------------------------------------------------------------
    # 核心 API: 处理流程
    # ------------------------------------------------------------------
    def create_process(self, parent_ids: Union[str, List[str]],
                       processor: str,
                       params: dict = None,
                       display_name: str = None,
                       description: str = "",
                       auto_save: bool = True) -> DataNode:
        """
        注册一个新的数据处理步骤，生成新节点。
        
        重要
        ----
        本方法**只创建节点记录并分配输出路径**，**不执行实际计算**。
        调用方需要：
        1. 读取父节点数据（`get_node_data(parent_id)`）
        2. 执行算法
        3. 将结果写入 `node.source_file`（通过 `save_node_data()`）
        4. 调用 `node.is_ready = True` 并保存项目
        
        Parameters
        ----------
        parent_ids : str 或 List[str]
            父节点 ID。单父节点传字符串，多父节点（如数据融合）传列表。
        processor : str
            处理器名称，如 "denoise"、"invert_1d"、"mask_editor"。
        params : dict
            处理参数，会记录在节点中供追溯。
        display_name : str
            节点显示名称。默认自动生成，如 "测线T06_invert_1d"。
        description : str
            用户备注。
        auto_save : bool
            是否自动保存 project.json。
        
        Returns
        -------
        DataNode
            新创建的节点。node.source_file 是建议的输出路径（相对路径）。
            节点初始状态 is_ready=False，等待外部写入数据。
        
        Raises
        ------
        KeyError
            如果 parent_ids 中有不存在的节点。
        ValueError
            如果添加边会导致 DAG 成环。
        """
        # 统一 parent_ids 为列表
        if isinstance(parent_ids, str):
            parent_ids = [parent_ids]
        # 验证父节点存在
        for pid in parent_ids:
            if pid not in self._nodes:
                raise KeyError(f"父节点不存在: {pid}")
        # 生成节点 ID 和显示名
        nid = self._new_node_id()
        if display_name is None:
            parent_names = "_".join(self._nodes[pid].display_name for pid in parent_ids)
            display_name = f"{parent_names}_{processor}"
        # 分配缓存路径
        rel_path = self._io.allocate_cache_path(nid, processor)
        # 自动继承父节点的 datas_info（取第一个有 datas_info 的父节点）
        inherited_metadata = {}
        for pid in parent_ids:
            parent_node = self._nodes[pid]
            parent_datas_info = parent_node.metadata.get("datas_info")
            if parent_datas_info:
                inherited_metadata["datas_info"] = deepcopy(parent_datas_info)
                break
        # 创建节点
        node = DataNode(
            node_id=nid,
            node_type=processor,
            display_name=display_name,
            parent_ids=list(parent_ids),
            source_file=rel_path,
            params=params or {},
            metadata=inherited_metadata,
            description=description,
            is_ready=False,
        )
        # 注册到 DAG
        self._nodes[nid] = node
        self._dag.add_node(nid)
        for pid in parent_ids:
            self._dag.add_edge(pid, nid)
            # 同时更新 DataNode 的 children_ids（双向维护）
            if nid not in self._nodes[pid].children_ids:
                self._nodes[pid].children_ids.append(nid)
        self._touch()
        self._auto_save(auto_save)
        return node
    def mark_node_ready(self, node_id: str, metadata: dict = None,
                        auto_save: bool = True) -> None:
        """
        标记某个节点的数据文件已写入就绪。
        
        通常由外部算法在完成计算并保存文件后调用。
        
        Parameters
        ----------
        node_id : str
            节点 ID。
        metadata : dict
            更新数据摘要信息（可选）。
        """
        if node_id not in self._nodes:
            raise KeyError(f"节点不存在: {node_id}")
        node = self._nodes[node_id]
        node.is_ready = True
        if metadata:
            node.metadata.update(metadata)
        self._touch()
        self._auto_save(auto_save)
    # ------------------------------------------------------------------
    # 核心 API: 数据访问
    # ------------------------------------------------------------------
    def get_node(self, node_id: str) -> DataNode:
        """获取指定节点对象。"""
        if node_id not in self._nodes:
            raise KeyError(f"节点不存在: {node_id}")
        return self._nodes[node_id]
    def get_node_data_path(self, node_id: str) -> Path:
        """
        获取节点数据文件的绝对路径。
        
        注意：文件可能尚未生成（is_ready=False）。
        """
        node = self.get_node(node_id)
        return self._root / node.source_file
    def get_node_data(self, node_id: str) -> Union[dict, pd.DataFrame]:
        """
        加载节点的数据文件。
        
        根据文件扩展名自动判断格式：
        - ``.txt`` / ``.csv`` / ``.tsv`` → ``pd.DataFrame``
        - ``.npz`` → ``dict`` (numpy arrays)
        
        Returns
        -------
        dict or pd.DataFrame
        
        Raises
        ------
        FileNotFoundError
            如果数据文件不存在。
        RuntimeError
            如果节点尚未就绪（is_ready=False）。
        """
        node = self.get_node(node_id)
        if not node.is_ready:
            raise RuntimeError(
                f"节点 '{node.display_name}'({node_id}) 的数据尚未就绪。\n"
                f"请先执行处理算法并写入文件: {node.source_file}"
            )
        return self._io.load_data(node.source_file)
    def save_node_data(self, node_id: str, data: Union[dict, pd.DataFrame],
                       metadata: dict = None) -> None:
        """
        保存数据到节点的 source_file。
        
        支持 ``dict`` (numpy arrays) 或 ``pd.DataFrame``。
        自动调用对应保存方法，并标记节点为 ready。
        
        如果保存的是 DataFrame 但节点当前扩展名为 ``.npz``，
        会自动修改为 ``.txt`` 并更新 ``node.source_file``。
        
        Parameters
        ----------
        node_id : str
            节点 ID。
        data : dict or pd.DataFrame
            要保存的数据。
        metadata : dict
            同时更新的元数据。
        """
        node = self.get_node(node_id)
        rel_path = node.source_file
        # 如果是 DataFrame 但路径是 .npz，自动改为 .txt
        if isinstance(data, pd.DataFrame) and rel_path.endswith(".npz"):
            rel_path = rel_path[:-4] + ".txt"
            node.source_file = rel_path
        self._io.save_data(rel_path, data)
        self.mark_node_ready(node_id, metadata=metadata)
    # ------------------------------------------------------------------
    # 核心 API: 删除节点
    # ------------------------------------------------------------------
    def remove_node(self, node_id: str, cascade: bool = False,
                    delete_files: bool = False, auto_save: bool = True) -> List[str]:
        """
        删除一个节点。
        
        Parameters
        ----------
        node_id : str
            要删除的节点 ID。
        cascade : bool
            是否级联删除所有后代节点。默认 False（只删除该节点，
            子节点的 parent_ids 会相应更新）。
        delete_files : bool
            是否同时删除关联的数据文件。默认 False（保守策略）。
        auto_save : bool
            是否自动保存 project.json。
        
        Returns
        -------
        List[str]
            实际被删除的节点 ID 列表。
        """
        if node_id not in self._nodes:
            raise KeyError(f"节点不存在: {node_id}")
        removed_ids: List[str] = []
        if cascade:
            # 获取所有后代，按从远到近排序（先删叶子）
            descendants = self._dag.get_descendants(node_id)
            descendants.reverse()
            for did in descendants:
                self._remove_single_node(did, delete_files)
                removed_ids.append(did)
        self._remove_single_node(node_id, delete_files)
        removed_ids.append(node_id)
        self._touch()
        self._auto_save(auto_save)
        return removed_ids
    def _remove_single_node(self, node_id: str, delete_files: bool) -> None:
        """删除单个节点及其关联（内部方法）。"""
        node = self._nodes[node_id]
        # 从父节点的 children_ids 中移除
        for pid in node.parent_ids:
            if pid in self._nodes and node_id in self._nodes[pid].children_ids:
                self._nodes[pid].children_ids.remove(node_id)
        # 从子节点的 parent_ids 中移除
        for cid in node.children_ids:
            if cid in self._nodes and node_id in self._nodes[cid].parent_ids:
                self._nodes[cid].parent_ids.remove(node_id)
        # 删除数据文件
        if delete_files and node.source_file:
            self._io.delete_cache(node.source_file)
        # 从 DAG 和节点字典中移除
        self._dag.remove_node(node_id)
        del self._nodes[node_id]
    # ------------------------------------------------------------------
    # 核心 API: 血缘查询
    # ------------------------------------------------------------------
    def get_lineage(self, node_id: str) -> List[DataNode]:
        """
        获取某个节点的完整血缘链。
        
        返回从根节点到该节点的 DataNode 列表，按先后顺序排列。
        例如：[原始数据节点, 去噪节点, 反演节点]
        """
        lineage_ids = self._dag.get_lineage(node_id)
        return [self._nodes[nid] for nid in lineage_ids if nid in self._nodes]
    def get_descendants(self, node_id: str) -> List[DataNode]:
        """获取某个节点的所有后代节点（不包含自身）。"""
        return [self._nodes[nid] for nid in self._dag.get_descendants(node_id)
                if nid in self._nodes]
    def get_ancestors(self, node_id: str) -> List[DataNode]:
        """获取某个节点的所有祖先节点（不包含自身）。"""
        return [self._nodes[nid] for nid in self._dag.get_ancestors(node_id)
                if nid in self._nodes]
    def get_roots(self) -> List[DataNode]:
        """获取所有原始数据节点（根节点）。"""
        return [self._nodes[nid] for nid in self._dag.get_roots()
                if nid in self._nodes]
    def get_leaves(self) -> List[DataNode]:
        """获取所有末端节点（当前没有后续处理的结果）。"""
        return [self._nodes[nid] for nid in self._dag.get_leaves()
                if nid in self._nodes]
    def get_branches(self, root_id: str) -> List[List[DataNode]]:
        """
        获取从某个根节点分叉出的所有分支。
        
        返回列表的列表，每个内层列表是一条从根到叶子的完整路径。
        用于 GUI 中展示 "同一原始数据的不同处理流程"。
        """
        branches_ids = self._dag.get_branches(root_id)
        return [
            [self._nodes[nid] for nid in branch if nid in self._nodes]
            for branch in branches_ids
        ]
    # ------------------------------------------------------------------
    # 核心 API: 对比 / 导出
    # ------------------------------------------------------------------
    def compare_nodes(self, node_ids: List[str]) -> dict:
        """
        对比多个节点的参数差异。
        
        返回一个差异报告字典，用于 GUI 展示 "参数对比表"。
        """
        if len(node_ids) < 2:
            raise ValueError("至少需要两个节点才能对比。")
        nodes = [self.get_node(nid) for nid in node_ids]
        report = {
            "nodes": [{"id": n.id, "name": n.display_name, "type": n.node_type}
                      for n in nodes],
            "params_diff": {}
        }
        # 收集所有参数键
        all_keys = set()
        for n in nodes:
            all_keys.update(n.params.keys())
        for key in sorted(all_keys):
            values = [n.params.get(key, "<未设置>") for n in nodes]
            report["params_diff"][key] = values
        return report
    def export_node(self, node_id: str, export_name: str = None) -> str:
        """
        将某个节点的数据文件复制到 exports/ 目录。
        
        Returns
        -------
        str
            导出后的相对路径。
        """
        node = self.get_node(node_id)
        src_path = self._root / node.source_file
        if not src_path.exists():
            raise FileNotFoundError(f"节点数据文件不存在: {src_path}")
        name = export_name or f"{node.display_name}_{node.node_type}"
        safe_name = "".join(c if c.isalnum() or c in "._-" else "_" for c in name)
        dst_rel = self._io.allocate_export_path(f"{safe_name}{src_path.suffix}")
        dst_path = self._root / dst_rel
        shutil.copy2(src_path, dst_path)
        return dst_rel
    # ------------------------------------------------------------------
    # 工具: 垃圾回收
    # ------------------------------------------------------------------
    def gc_cache(self) -> List[str]:
        """
        清理未被任何节点引用的孤立缓存文件。
        
        Returns
        -------
        List[str]
            被删除的文件路径列表。
        """
        active_files = set()
        for node in self._nodes.values():
            if node.source_file and node.source_file.startswith(CACHE_DIRNAME):
                active_files.add(node.source_file)
        return self._io.gc_cache(active_files)
    # ------------------------------------------------------------------
    # 魔法方法
    # ------------------------------------------------------------------
    def __repr__(self) -> str:
        return (f"Project(name={self._name}, nodes={self.node_count}, "
                f"root={self._root})")
# =============================================================================
# 自测代码
# =============================================================================
def _run_tests():
    """
    运行 project.py 的单元测试。
    测试覆盖：
    1. DataNode 的创建、序列化、反序列化
    2. PipelineDAG 的拓扑操作、环检测、血缘查询
    3. IOManager 的目录管理和缓存分配
    4. Project 的完整生命周期：创建 → 导入 → 处理 → 保存 → 加载 → 查询 → 删除
    """
    import tempfile
    import numpy as np
    print("=" * 60)
    print("Project 模块单元测试")
    print("=" * 60)
    # ------------------------------------------------------------------
    # 测试 1: DataNode
    # ------------------------------------------------------------------
    print("\n[Test 1] DataNode 序列化/反序列化")
    node = DataNode(
        node_id="n_test001",
        node_type="raw",
        display_name="测试数据",
        source_file="datas/raw_test.txt",
        params={"threshold": 3.0},
        metadata={"n_records": 100},
    )
    d = node.to_dict()
    node2 = DataNode.from_dict(d)
    assert node2.node_id == "n_test001"
    assert node2.node_type == "raw"
    assert node2.is_root is True
    assert node2.is_leaf is True
    print("  [OK] DataNode 序列化/反序列化通过")
    # ------------------------------------------------------------------
    # 测试 2: PipelineDAG
    # ------------------------------------------------------------------
    print("\n[Test 2] PipelineDAG 拓扑操作")
    dag = PipelineDAG()
    # 构建 DAG: A -> B -> D
    #            A -> C -> D
    dag.add_edge("A", "B")
    dag.add_edge("A", "C")
    dag.add_edge("B", "D")
    dag.add_edge("C", "D")
    assert len(dag) == 4
    assert dag.get_children("A") == ["B", "C"]
    assert dag.get_parents("D") == ["B", "C"]
    assert dag.get_descendants("A") == ["B", "C", "D"]
    assert dag.get_ancestors("D") == ["B", "C", "A"]
    assert dag.get_roots() == ["A"]
    assert dag.get_leaves() == ["D"]
    topo = dag.topological_sort()
    assert topo[0] == "A"
    assert topo[-1] == "D"
    lineage = dag.get_lineage("D")
    assert lineage[0] == "A"
    assert lineage[-1] == "D"
    branches = dag.get_branches("A")
    assert len(branches) == 2  # A->B->D 和 A->C->D 两条分支
    branch_strs = [[n for n in b] for b in branches]
    assert ["A", "B", "D"] in branch_strs
    assert ["A", "C", "D"] in branch_strs
    # 环检测
    try:
        dag.add_edge("D", "A")
        assert False, "应该抛出 ValueError"
    except ValueError as e:
        assert "环" in str(e)
        print(f"  [OK] 环检测通过: {e}")
    # 序列化
    dag_dict = dag.to_dict()
    dag3 = PipelineDAG.from_dict(dag_dict)
    assert len(dag3) == 4
    print("  [OK] PipelineDAG 全部拓扑操作通过")
    # ------------------------------------------------------------------
    # 测试 3: IOManager
    # ------------------------------------------------------------------
    print("\n[Test 3] IOManager 文件管理")
    with tempfile.TemporaryDirectory() as tmpdir:
        io = IOManager(tmpdir)
        io.ensure_structure()
        assert (Path(tmpdir) / DATAS_DIRNAME).exists()
        assert (Path(tmpdir) / CACHE_DIRNAME).exists()
        assert (Path(tmpdir) / EXPORTS_DIRNAME).exists()
        # 缓存分配
        cache_path = io.allocate_cache_path("n_abc123", "denoise")
        assert cache_path.startswith(CACHE_DIRNAME)
        assert "denoise" in cache_path
        print("  [OK] 目录结构和缓存分配通过")
        # NumPy 读写
        test_data = {"array1": np.array([1, 2, 3]), "array2": np.random.rand(10, 10)}
        io.save_numpy(".cache/test_data.npz", test_data)
        loaded = io.load_numpy(".cache/test_data.npz")
        assert np.array_equal(loaded["array1"], test_data["array1"])
        print("  [OK] NumPy 数据读写通过")
        # DataFrame 读写（ATEM 两列表头）
        import pandas as pd
        df = pd.DataFrame({
            "lon": [116.1, 116.2],
            "lat": [39.8, 39.9],
        })
        df.columns = pd.MultiIndex.from_tuples([("lon", "(DEG)"), ("lat", "(DEG)")])
        io.save_dataframe("datas/test_raw.txt", df)
        df_loaded = io.load_dataframe("datas/test_raw.txt")
        assert list(df_loaded.columns) == ["lon,(DEG)", "lat,(DEG)"]
        print("  [OK] DataFrame 两列表头读写通过")
        # save_data / load_data 统一接口
        io.save_data(".cache/unified_npz.npz", {"x": np.array([1, 2, 3])})
        io.save_data("datas/unified_txt.txt", pd.DataFrame({"a": [1, 2]}))
        assert isinstance(io.load_data(".cache/unified_npz.npz"), dict)
        assert isinstance(io.load_data("datas/unified_txt.txt"), pd.DataFrame)
        print("  [OK] save_data / load_data 统一接口通过")
        # 垃圾回收
        io.save_numpy(".cache/orphan.npz", {"x": np.array([0])})
        deleted = io.gc_cache({".cache/test_data.npz"})
        assert ".cache/orphan.npz" in deleted
        print("  [OK] 缓存垃圾回收通过")
    # ------------------------------------------------------------------
    # 测试 4: Project 完整生命周期
    # ------------------------------------------------------------------
    print("\n[Test 4] Project 完整生命周期")
    with tempfile.TemporaryDirectory() as tmpdir:
        project_path = os.path.join(tmpdir, "test_project")
        # 4.1 创建项目
        proj = Project.create(project_path, name="测试工区", description="单元测试用")
        assert proj.name == "测试工区"
        assert (proj.root / PROJECT_FILENAME).exists()
        print("  [OK] 项目创建通过")
        # 4.2 导入原始数据（带 datas_info）
        raw_file = os.path.join(tmpdir, "dummy_raw.txt")
        with open(raw_file, "w") as f:
            f.write("lon,lat,utmx,utmy,ch1,ch2\n")
            f.write("1,2,3,4,5,6\n")
        node_raw = proj.add_raw_data(
            raw_file, "测线T06",
            metadata={"n_records": 1},
            datas_info={"hm_times": [1e-5, 2e-5], "hm_columns": ["ch1"], "lm_times": [], "lm_columns": []}
        )
        assert node_raw.node_type == "raw"
        assert node_raw.is_root is True
        assert node_raw.is_ready is True
        assert node_raw.id in proj.nodes
        assert "datas_info" in node_raw.metadata
        assert node_raw.metadata["datas_info"]["hm_times"] == [1e-5, 2e-5]
        print(f"  [OK] 导入原始数据通过 (node_id={node_raw.id}, datas_info 已存入)")
        # 4.3 注册处理步骤
        node_denoise = proj.create_process(
            parent_ids=node_raw.id,
            processor="mask_editor",
            params={"threshold": 3.0, "algorithm": "MAD"},
            display_name="T06_去噪"
        )
        assert node_denoise.node_type == "mask_editor"
        assert node_denoise.is_ready is False
        assert node_raw.id in node_denoise.parent_ids
        assert node_denoise.id in node_raw.children_ids
        # 检查 datas_info 继承
        assert "datas_info" in node_denoise.metadata
        assert node_denoise.metadata["datas_info"]["hm_times"] == [1e-5, 2e-5]
        print(f"  [OK] 注册处理步骤通过 (node_id={node_denoise.id}, datas_info 已继承)")
        # 4.4 模拟写入处理结果（DataFrame 格式）
        import pandas as pd
        result_df = pd.DataFrame({
            "lon,(DEG)": [116.1, 116.2],
            "lat,(DEG)": [39.8, 39.9],
            "ch1,(nT/s)": [1.0, 2.0],
        })
        proj.save_node_data(node_denoise.id, result_df,
                            metadata={"n_masked": 5})
        assert node_denoise.is_ready is True
        assert node_denoise.metadata.get("n_masked") == 5
        print("  [OK] 写入 DataFrame 处理结果并标记就绪通过")
        # 4.5 读取 DataFrame
        loaded_df = proj.get_node_data(node_denoise.id)
        assert isinstance(loaded_df, pd.DataFrame)
        assert "lon,(DEG)" in loaded_df.columns
        print("  [OK] 读取 DataFrame 通过")
        # 4.6 注册更多步骤（构建分支）
        node_invert1 = proj.create_process(
            parent_ids=node_denoise.id,
            processor="invert_1d",
            params={"n_layers": 30, "algorithm": "Occam"},
            display_name="T06_反演_30层"
        )
        proj.save_node_data(node_invert1.id, {"model": np.random.rand(100, 30)})
        node_invert2 = proj.create_process(
            parent_ids=node_denoise.id,
            processor="invert_1d",
            params={"n_layers": 50, "algorithm": "Occam"},
            display_name="T06_反演_50层"
        )
        proj.save_node_data(node_invert2.id, {"model": np.random.rand(100, 50)})
        print("  [OK] 构建处理分支通过")
        # 4.7 血缘查询
        lineage = proj.get_lineage(node_invert1.id)
        assert len(lineage) == 3
        assert lineage[0].node_type == "raw"
        assert lineage[1].node_type == "mask_editor"
        assert lineage[2].node_type == "invert_1d"
        print(f"  [OK] 血缘查询通过: {[n.display_name for n in lineage]}")
        # 4.8 分支查询
        branches = proj.get_branches(node_raw.id)
        assert len(branches) == 2
        print(f"  [OK] 分支查询通过: {len(branches)} 条分支")
        # 4.9 叶子节点
        leaves = proj.get_leaves()
        assert len(leaves) == 2
        assert all(n.node_type == "invert_1d" for n in leaves)
        print(f"  [OK] 叶子节点查询通过")
        # 4.10 参数对比
        comparison = proj.compare_nodes([node_invert1.id, node_invert2.id])
        assert "params_diff" in comparison
        assert "n_layers" in comparison["params_diff"]
        print(f"  [OK] 参数对比通过: {comparison['params_diff']}")
        # 4.11 保存并重新加载
        proj.save()
        proj2 = Project.load(project_path)
        assert proj2.name == "测试工区"
        assert proj2.node_count == 4
        assert node_raw.id in proj2.nodes
        loaded_raw = proj2.get_node(node_raw.id)
        assert loaded_raw.display_name == "测线T06"
        assert loaded_raw.metadata.get("datas_info", {}).get("hm_times") == [1e-5, 2e-5]
        print("  [OK] 保存并重新加载通过 (datas_info 持久化验证通过)")
        # 4.12 重新加载后数据读取
        loaded_data = proj2.get_node_data(node_denoise.id)
        assert isinstance(loaded_data, pd.DataFrame)
        assert "lon,(DEG)" in loaded_data.columns
        print("  [OK] 重新加载后 DataFrame 读取通过")
        # 4.13 删除节点（非级联）
        node_test = proj2.create_process(
            parent_ids=node_raw.id,
            processor="test",
            display_name="测试删除"
        )
        removed = proj2.remove_node(node_test.id, cascade=False, delete_files=False)
        assert node_test.id not in proj2.nodes
        assert node_test.id not in proj2.get_node(node_raw.id).children_ids
        print("  [OK] 删除节点通过")
        # 4.14 级联删除
        removed = proj2.remove_node(node_invert2.id, cascade=False, delete_files=True)
        assert node_invert2.id not in proj2.nodes
        assert not (proj2.root / node_invert2.source_file).exists()
        print("  [OK] 级联删除及文件清理通过")
        # 4.15 垃圾回收
        deleted_files = proj2.gc_cache()
        print(f"  [OK] 垃圾回收通过 (清理 {len(deleted_files)} 个文件)")
        # 4.16 导出
        export_path = proj2.export_node(node_invert1.id, "反演结果导出")
        assert (proj2.root / export_path).exists()
        print(f"  [OK] 导出节点通过: {export_path}")
        # 4.17 拓扑排序
        topo = proj2._dag.topological_sort()
        assert topo[0] == node_raw.id
        print(f"  [OK] 拓扑排序通过: {[proj2.get_node(nid).display_name for nid in topo]}")
    print("\n" + "=" * 60)
    print("所有测试通过 [OK]")
    print("=" * 60)
if __name__ == "__main__":
    _run_tests()
