#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
H5数据读取模块

功能:
    1. 读取.h5文件的元数据（缺陷类型、边界条件、采样参数）
    2. 读取时域信号（支持10240和1024两种长度）
    3. 提供批量读取接口
    4. 统一接口处理模拟数据和真实数据

学术说明:
    - 模拟数据: 1MHz采样率，10240点，幅值约[-108, +42]
    - 真实数据: 125kHz采样率，1024点，幅值约[-8, +7]
    - 两类数据的域差异是sim-to-real研究的核心
"""

import h5py
import numpy as np
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
import logging
import re

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# 缺陷类型映射到4分类
DEFECT_TO_CLASS = {
    # Delamination类 - 分层缺陷
    'Deep': 'Delamination',
    'Shallow': 'Delamination',
    'Delamination': 'Delamination',
    # Void类 - 空隙缺陷
    'Void': 'Void',
    # Honeycomb类 - 蜂窝缺陷
    'Honeycomb': 'Honeycomb',
    # Dense类 - 密实（无缺陷）
    'Dense': 'Dense',
}

CLASS_NAMES = ['Delamination', 'Void', 'Honeycomb', 'Dense']
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASS_NAMES)}


class H5Reader:
    """
    H5文件读取器

    统一接口处理模拟数据(10240点)和真实数据(1024点)
    """

    def __init__(self, data_root: str):
        """
        Args:
            data_root: 数据根目录路径
        """
        self.data_root = Path(data_root)
        if not self.data_root.exists():
            raise FileNotFoundError(f"数据目录不存在: {data_root}")
        logger.info(f"H5Reader初始化，数据根目录: {self.data_root}")

    def read_single(self, file_path: str) -> Dict[str, Any]:
        """
        读取单个H5文件

        Args:
            file_path: H5文件路径（相对或绝对路径）

        Returns:
            data: {
                'signal': np.ndarray,           # 时域信号
                'defect_type': str,             # 原始缺陷类型
                'class_name': str,              # 映射后的类别名
                'class_idx': int,               # 类别索引
                'boundary_condition': int,      # 边界条件
                'sample_rate': int,             # 采样率
                'signal_length': int,           # 信号长度
                'impact_force': float,          # 冲击力(N)
                'impact_time': float,           # 冲击时间(us)
                'source_type': str,             # 数据源类型('simulate'/'real')
            }
        """
        file_path = self._resolve_path(file_path)

        try:
            with h5py.File(file_path, 'r') as f:
                # 读取信号
                signal = f['signal']['acc_y'][:].astype(np.float32)

                # 读取元数据
                metadata = dict(f['metadata'].attrs)

                # 提取关键信息
                defect_type_raw = metadata.get('defect_type', 'Unknown')
                boundary_str = metadata.get('boundary_condition', '0')
                sample_rate = int(metadata.get('sampling_rate_Hz', 0))
                impact_force = float(metadata.get('impact_force_N', 0))
                impact_time = float(metadata.get('impact_time_us', 0))

                # 映射缺陷类型到4分类
                class_name = self._map_defect_to_class(defect_type_raw)
                class_idx = CLASS_TO_IDX[class_name]

                # 判断数据源类型（通过信号长度和采样率）
                signal_length = len(signal)
                if signal_length == 10240 and sample_rate == 1_000_000:
                    source_type = 'simulate'
                elif signal_length == 1024 and sample_rate == 125_000:
                    source_type = 'real'
                else:
                    source_type = 'unknown'
                    logger.warning(f"未知数据类型: 长度={signal_length}, 采样率={sample_rate}")

                grid_row, grid_col = self.parse_grid_position(file_path)

                return {
                    'signal': signal,
                    'defect_type': defect_type_raw,
                    'class_name': class_name,
                    'class_idx': class_idx,
                    'boundary_condition': int(boundary_str),
                    'sample_rate': sample_rate,
                    'signal_length': signal_length,
                    'impact_force': impact_force,
                    'impact_time': impact_time,
                    'source_type': source_type,
                    'file_path': str(file_path),
                    'grid_row': grid_row,
                    'grid_col': grid_col,
                }

        except Exception as e:
            logger.error(f"读取文件失败 {file_path}: {e}")
            raise

    def read_batch(self, file_paths: List[str]) -> List[Dict[str, Any]]:
        """
        批量读取H5文件

        Args:
            file_paths: H5文件路径列表

        Returns:
            data_list: 数据字典列表
        """
        results = []
        for file_path in file_paths:
            try:
                data = self.read_single(file_path)
                results.append(data)
            except Exception as e:
                logger.error(f"批量读取失败 {file_path}: {e}")
        return results

    def get_metadata(self, file_path: str) -> Dict[str, Any]:
        """
        仅获取元数据（不读取信号数据）

        Args:
            file_path: H5文件路径

        Returns:
            metadata: 元数据字典
        """
        file_path = self._resolve_path(file_path)

        with h5py.File(file_path, 'r') as f:
            return dict(f['metadata'].attrs)

    @staticmethod
    def parse_grid_position(file_path: str | Path) -> Tuple[Optional[int], Optional[int]]:
        """
        从测试集文件名 `(row,col).h5` 中解析网格坐标。
        非测试集文件返回 (None, None)。
        """
        path = Path(file_path)
        match = re.match(r'^\((\d+),\s*(\d+)\)\.h5$', path.name)
        if not match:
            return None, None
        return int(match.group(1)), int(match.group(2))

    def _resolve_path(self, file_path: str) -> Path:
        """解析文件路径（支持相对路径和绝对路径）"""
        path = Path(file_path)
        if not path.is_absolute():
            path = self.data_root / path
        return path

    def _map_defect_to_class(self, defect_type: str) -> str:
        """
        将原始缺陷类型映射到4分类

        Args:
            defect_type: 原始缺陷类型（如'Deep100', 'Void', 'Honeycomb'）

        Returns:
            class_name: 映射后的类别名
        """
        # 提取基础类型（去除尺寸后缀）
        for base_type in DEFECT_TO_CLASS.keys():
            if defect_type.startswith(base_type):
                return DEFECT_TO_CLASS[base_type]

        logger.warning(f"未知缺陷类型: {defect_type}，映射到Dense")
        return 'Dense'

    def collect_files(self, subset: str = 'train', source: str = 'simulate',
                     labeled: bool = True) -> List[Path]:
        """
        收集指定子集的H5文件

        Args:
            subset: 'train' 或 'test'
            source: 'simulate' 或 'real'
            labeled: 是否有标签（仅对real有效）

        Returns:
            file_paths: H5文件路径列表
        """
        # 特殊处理测试集：测试集直接在dataset/test/下，不区分simulate/real
        if subset == 'test':
            new_path = self.data_root / 'dataset' / 'test'
            old_path = self.data_root / 'test'
            base_path = new_path if new_path.exists() else old_path

            if not base_path.exists():
                logger.warning(f"测试集路径不存在: {base_path}")
                return []

            h5_files = sorted(base_path.resolve().glob('*.h5'))
            logger.info(f"收集测试集文件: {len(h5_files)} 个文件")
            return h5_files

        # 构建训练集基础路径
        if source == 'simulate':
            # 新路径: dataset/train/simulate
            # 旧路径: train/simulate (向后兼容)
            new_path = self.data_root / 'dataset' / subset / 'simulate'
            old_path = self.data_root / subset / 'simulate'
            base_path = new_path if new_path.exists() else old_path
        else:  # real
            if labeled:
                new_path = self.data_root / 'dataset' / subset / 'real' / 'label'
                old_path = self.data_root / subset / 'real' / 'label'
                base_path = new_path if new_path.exists() else old_path
            else:
                new_path = self.data_root / 'dataset' / subset / 'real' / 'no-label'
                old_path = self.data_root / subset / 'real' / 'no-label'
                base_path = new_path if new_path.exists() else old_path

        if not base_path.exists():
            logger.warning(f"路径不存在: {base_path}")
            return []

        # 递归收集所有.h5文件（返回绝对路径，避免 _resolve_path 重复拼接）
        h5_files = sorted(base_path.resolve().rglob('*.h5'))
        logger.info(f"收集文件: {subset}/{source}/{'label' if labeled else 'no-label'} -> {len(h5_files)} 个文件")

        return h5_files

    def get_statistics(self, subset: str = 'train') -> Dict[str, Any]:
        """
        获取数据集统计信息

        Args:
            subset: 'train' 或 'test'

        Returns:
            stats: 统计信息字典
        """
        stats = {
            'simulate': {'total': 0, 'per_class': {name: 0 for name in CLASS_NAMES}},
            'real_labeled': {'total': 0, 'per_class': {name: 0 for name in CLASS_NAMES}},
            'real_unlabeled': {'total': 0},
        }

        # 统计模拟数据
        sim_files = self.collect_files(subset, 'simulate', True)
        stats['simulate']['total'] = len(sim_files)
        for file_path in sim_files:
            data = self.read_single(file_path)
            stats['simulate']['per_class'][data['class_name']] += 1

        # 统计真实有标签数据
        real_files = self.collect_files(subset, 'real', True)
        stats['real_labeled']['total'] = len(real_files)
        for file_path in real_files:
            data = self.read_single(file_path)
            stats['real_labeled']['per_class'][data['class_name']] += 1

        # 统计真实无标签数据
        unlabeled_files = self.collect_files(subset, 'real', False)
        stats['real_unlabeled']['total'] = len(unlabeled_files)

        return stats


# ============================================================================
# 测试函数
# ============================================================================
