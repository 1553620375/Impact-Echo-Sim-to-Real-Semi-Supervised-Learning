#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FixMatch 专用数据集。

设计原则:
    1. 在时域信号上执行增强，再生成 CWT 图谱
    2. 与现有 IEDefectDataset 解耦，避免影响已完成实验
    3. 为 FixMatch 提供有标签监督数据流和无标签 weak/strong 双视图
"""

import logging
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from core.h5_reader import H5Reader
from core.image_resize import SignalToImageProcessor

logger = logging.getLogger(__name__)


class SignalImageDataset(Dataset):
    """
    基于时域信号增强的图像数据集。

    数据流:
        H5 -> signal -> signal_transform -> CWT -> image -> tensor
    """

    def __init__(self,
                 data_root: str,
                 subset: str,
                 source: str,
                 labeled: bool,
                 signal_transform: Optional[Callable] = None,
                 to_rgb: bool = True,
                 return_metadata: bool = False,
                 processor_kwargs: Optional[Dict[str, Any]] = None,
                 cache_limit: int = 256,
                 preload_raw: bool = False):
        self.data_root = Path(data_root)
        self.subset = subset
        self.source = source
        self.labeled = labeled
        self.signal_transform = signal_transform
        self.to_rgb = to_rgb
        self.return_metadata = return_metadata
        self.processor_kwargs = processor_kwargs or {}
        self.cache_limit = cache_limit
        self.preload_raw = preload_raw

        self.h5_reader = H5Reader(data_root)
        self.image_processor = SignalToImageProcessor(**self.processor_kwargs)
        self.files = self.h5_reader.collect_files(subset=subset, source=source, labeled=labeled)
        self.cache: Dict[Path, Dict[str, Any]] = {}

        if self.preload_raw:
            self._preload_all()

        logger.info(
            f'SignalImageDataset初始化: {subset}/{source}/{"label" if labeled else "no-label"} | '
            f'n={len(self.files)} | preload_raw={self.preload_raw} | cache_limit={self.cache_limit}'
        )

    def __len__(self) -> int:
        return len(self.files)

    def _to_tensor(self, image: np.ndarray) -> torch.Tensor:
        if self.to_rgb:
            image = np.stack([image, image, image], axis=0)
        else:
            image = image[np.newaxis, ...]
        return torch.from_numpy(image.astype(np.float32))

    def _load_raw(self, file_path: Path) -> Dict[str, Any]:
        if file_path in self.cache:
            return self.cache[file_path]

        data = self.h5_reader.read_single(file_path)
        if len(self.cache) < self.cache_limit:
            self.cache[file_path] = data
        return data

    def _preload_all(self) -> None:
        for idx, file_path in enumerate(self.files, start=1):
            self.cache[file_path] = self.h5_reader.read_single(file_path)
            if idx % 1000 == 0 or idx == len(self.files):
                logger.info(f'SignalImageDataset预加载进度: {idx}/{len(self.files)}')

    def _build_metadata(self, data_dict: Dict[str, Any], idx: int) -> Dict[str, Any]:
        return {
            'index': idx,
            'file_path': str(data_dict['file_path']),
            'file_name': Path(data_dict['file_path']).name,
            'class_idx': int(data_dict['class_idx']),
            'class_name': data_dict['class_name'],
            'defect_type': data_dict['defect_type'],
            'boundary_condition': int(data_dict['boundary_condition']),
            'sample_rate': int(data_dict['sample_rate']),
            'signal_length': int(data_dict['signal_length']),
            'source_type': data_dict['source_type'],
            'grid_row': -1 if data_dict.get('grid_row') is None else int(data_dict['grid_row']),
            'grid_col': -1 if data_dict.get('grid_col') is None else int(data_dict['grid_col']),
        }

    def __getitem__(self, idx: int):
        file_path = self.files[idx]
        data_dict = self._load_raw(file_path)

        signal = data_dict['signal'].astype(np.float32).copy()
        if self.signal_transform is not None:
            signal = self.signal_transform(signal)

        image = self.image_processor.process(signal, data_dict['sample_rate'])
        image_tensor = self._to_tensor(image)

        if not self.labeled:
            return image_tensor

        label = int(data_dict['class_idx'])
        if self.return_metadata:
            return image_tensor, label, self._build_metadata(data_dict, idx)
        return image_tensor, label


class FixMatchUnlabeledDataset(Dataset):
    """
    FixMatch 无标签数据集。

    返回同一无标签样本的 weak/strong 双视图。
    该类只读取信号和采样率，不进行标签映射。
    """

    def __init__(self,
                 data_root: str,
                 subset: str = 'train',
                 weak_signal_transform: Optional[Callable] = None,
                 strong_signal_transform: Optional[Callable] = None,
                 to_rgb: bool = True,
                 processor_kwargs: Optional[Dict[str, Any]] = None,
                 cache_limit: int = 256,
                 preload_raw: bool = False):
        self.data_root = Path(data_root)
        self.subset = subset
        self.weak_signal_transform = weak_signal_transform
        self.strong_signal_transform = strong_signal_transform
        self.to_rgb = to_rgb
        self.processor_kwargs = processor_kwargs or {}
        self.cache_limit = cache_limit
        self.preload_raw = preload_raw

        self.h5_reader = H5Reader(data_root)
        self.image_processor = SignalToImageProcessor(**self.processor_kwargs)
        self.files = self.h5_reader.collect_files(subset=subset, source='real', labeled=False)
        self.cache: Dict[Path, Dict[str, Any]] = {}

        if self.preload_raw:
            self._preload_all()

        logger.info(
            f'FixMatchUnlabeledDataset初始化: {subset}/real/no-label | '
            f'n={len(self.files)} | preload_raw={self.preload_raw} | cache_limit={self.cache_limit}'
        )

    def __len__(self) -> int:
        return len(self.files)

    def _to_tensor(self, image: np.ndarray) -> torch.Tensor:
        if self.to_rgb:
            image = np.stack([image, image, image], axis=0)
        else:
            image = image[np.newaxis, ...]
        return torch.from_numpy(image.astype(np.float32))

    def _load_raw(self, file_path: Path) -> Dict[str, Any]:
        if file_path in self.cache:
            return self.cache[file_path]

        data = self._read_unlabeled_raw(file_path)
        if len(self.cache) < self.cache_limit:
            self.cache[file_path] = data
        return data

    def _preload_all(self) -> None:
        for idx, file_path in enumerate(self.files, start=1):
            self.cache[file_path] = self._read_unlabeled_raw(file_path)
            if idx % 200 == 0 or idx == len(self.files):
                logger.info(f'FixMatchUnlabeledDataset预加载进度: {idx}/{len(self.files)}')

    def _read_unlabeled_raw(self, file_path: Path) -> Dict[str, Any]:
        with h5py.File(file_path, 'r') as f:
            signal = f['signal']['acc_y'][:].astype(np.float32)
            metadata = dict(f['metadata'].attrs)
            return {
                'signal': signal,
                'sample_rate': int(metadata.get('sampling_rate_Hz', 0)),
                'file_path': str(file_path),
            }

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        file_path = self.files[idx]
        data_dict = self._load_raw(file_path)
        raw_signal = data_dict['signal'].astype(np.float32).copy()

        weak_signal = raw_signal.copy()
        if self.weak_signal_transform is not None:
            weak_signal = self.weak_signal_transform(weak_signal)

        strong_signal = raw_signal.copy()
        if self.strong_signal_transform is not None:
            strong_signal = self.strong_signal_transform(strong_signal)

        weak_image = self.image_processor.process(weak_signal, data_dict['sample_rate'])
        strong_image = self.image_processor.process(strong_signal, data_dict['sample_rate'])

        return {
            'weak': self._to_tensor(weak_image),
            'strong': self._to_tensor(strong_image),
        }
