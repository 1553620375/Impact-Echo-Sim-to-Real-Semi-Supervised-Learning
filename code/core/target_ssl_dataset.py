#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Target SSL 预适配数据集。

用途：
    - 混合真实域 labeled / unlabeled 文件
    - 为同一样本返回两个时域增强视图
    - 输出 CWT 图像 tensor，用于轻量 SimSiam 风格预适配
"""

import logging
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from core.image_resize import SignalToImageProcessor

logger = logging.getLogger(__name__)


class TargetSSLPairDataset(Dataset):
    """目标域自监督双视图数据集。"""

    def __init__(
        self,
        data_root: str,
        file_paths: Sequence[Path],
        view_a_transform: Optional[Callable] = None,
        view_b_transform: Optional[Callable] = None,
        to_rgb: bool = True,
        processor_kwargs: Optional[Dict[str, Any]] = None,
        cache_limit: int = 512,
        preload_raw: bool = False,
    ):
        self.data_root = Path(data_root)
        self.file_paths = [Path(p) for p in file_paths]
        self.view_a_transform = view_a_transform
        self.view_b_transform = view_b_transform
        self.to_rgb = to_rgb
        self.processor_kwargs = processor_kwargs or {}
        self.cache_limit = int(cache_limit)
        self.preload_raw = bool(preload_raw)

        self.image_processor = SignalToImageProcessor(**self.processor_kwargs)
        self.cache: Dict[Path, Dict[str, Any]] = {}

        if self.preload_raw:
            self._preload_all()

        logger.info(
            f'TargetSSLPairDataset初始化: n={len(self.file_paths)} | '
            f'preload_raw={self.preload_raw} | cache_limit={self.cache_limit}'
        )

    def __len__(self) -> int:
        return len(self.file_paths)

    def _to_tensor(self, image: np.ndarray) -> torch.Tensor:
        if self.to_rgb:
            image = np.stack([image, image, image], axis=0)
        else:
            image = image[np.newaxis, ...]
        return torch.from_numpy(image.astype(np.float32))

    def _read_real_raw(self, file_path: Path) -> Dict[str, Any]:
        if file_path in self.cache:
            return self.cache[file_path]

        with h5py.File(file_path, 'r') as f:
            signal = f['signal']['acc_y'][:].astype(np.float32)
            metadata = dict(f['metadata'].attrs)
            data = {
                'signal': signal,
                'sample_rate': int(metadata.get('sampling_rate_Hz', 0)),
                'file_path': str(file_path),
                'source_type': 'real',
            }

        if len(self.cache) < self.cache_limit:
            self.cache[file_path] = data
        return data

    def _preload_all(self) -> None:
        for idx, file_path in enumerate(self.file_paths, start=1):
            self.cache[file_path] = self._read_real_raw(file_path)
            if idx % 200 == 0 or idx == len(self.file_paths):
                logger.info(f'TargetSSLPairDataset预加载进度: {idx}/{len(self.file_paths)}')

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor | str]:
        file_path = self.file_paths[idx]
        data_dict = self._read_real_raw(file_path)
        raw_signal = data_dict['signal'].astype(np.float32).copy()

        view_a_signal = raw_signal.copy()
        if self.view_a_transform is not None:
            view_a_signal = self.view_a_transform(view_a_signal)

        view_b_signal = raw_signal.copy()
        if self.view_b_transform is not None:
            view_b_signal = self.view_b_transform(view_b_signal)

        view_a_image = self.image_processor.process(view_a_signal, data_dict['sample_rate'])
        view_b_image = self.image_processor.process(view_b_signal, data_dict['sample_rate'])

        return {
            'view_a': self._to_tensor(view_a_image),
            'view_b': self._to_tensor(view_b_image),
            'file_path': str(file_path),
            'file_name': file_path.name,
        }
