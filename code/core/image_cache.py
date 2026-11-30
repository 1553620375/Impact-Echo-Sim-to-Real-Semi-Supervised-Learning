#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
信号转图像磁盘缓存。

目标：
    1. 避免每个 epoch 重复执行 CWT 与 resize
    2. 允许不同 fold 复用同一份预处理结果
    3. 同时缓存图像与基础元数据，减少反复读取 HDF5
"""

import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ImageCacheManager:
    """
    管理单样本图像缓存。
    """

    def __init__(self,
                 data_root: str,
                 processor_kwargs: Optional[Dict[str, Any]] = None,
                 cache_root: Optional[str] = None,
                 namespace: str = 'default'):
        self.data_root = Path(data_root).resolve()
        self.processor_kwargs = processor_kwargs or {}
        self.namespace = namespace

        if cache_root is None:
            cache_root = self.data_root / 'dataset_cache'
        else:
            cache_root = Path(cache_root)
            if not cache_root.is_absolute():
                cache_root = self.data_root / cache_root
        self.cache_root = Path(cache_root).resolve()
        self.cache_dir = self.cache_root / namespace / self._build_signature()
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _build_signature(self) -> str:
        normalize = self.processor_kwargs.get('normalize_method', 'zscore')
        resize = self.processor_kwargs.get('resize_method', 'block_max')
        spectrum = self.processor_kwargs.get('spectrum_type', 'amplitude')
        return f'norm-{normalize}__resize-{resize}__spec-{spectrum}'

    def _relative_key(self, file_path: str | Path) -> Path:
        file_path = Path(file_path).resolve()
        try:
            rel = file_path.relative_to(self.data_root)
        except ValueError:
            rel = Path(file_path.name)
        return rel.with_suffix('.npz')

    def get_cache_path(self, file_path: str | Path) -> Path:
        return self.cache_dir / self._relative_key(file_path)

    def exists(self, file_path: str | Path) -> bool:
        return self.get_cache_path(file_path).exists()

    def save(self, file_path: str | Path, data_dict: Dict[str, Any], image: np.ndarray):
        cache_path = self.get_cache_path(file_path)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = cache_path.with_name(f'{cache_path.name}.{os.getpid()}.tmp.npz')

        np.savez(
            tmp_path,
            image=image.astype(np.float32),
            class_idx=np.int64(data_dict['class_idx']),
            class_name=np.array(data_dict['class_name']),
            defect_type=np.array(data_dict['defect_type']),
            boundary_condition=np.int64(data_dict['boundary_condition']),
            sample_rate=np.int64(data_dict['sample_rate']),
            signal_length=np.int64(data_dict['signal_length']),
            source_type=np.array(data_dict['source_type']),
            file_path=np.array(str(data_dict['file_path'])),
            grid_row=np.int64(-1 if data_dict.get('grid_row') is None else data_dict['grid_row']),
            grid_col=np.int64(-1 if data_dict.get('grid_col') is None else data_dict['grid_col']),
        )
        tmp_path.replace(cache_path)

    def load(self, file_path: str | Path) -> Dict[str, Any]:
        cache_path = self.get_cache_path(file_path)
        with np.load(cache_path, allow_pickle=False) as cache:
            return {
                'image': cache['image'].astype(np.float32),
                'class_idx': int(cache['class_idx']),
                'class_name': str(cache['class_name'].item()),
                'defect_type': str(cache['defect_type'].item()),
                'boundary_condition': int(cache['boundary_condition']),
                'sample_rate': int(cache['sample_rate']),
                'signal_length': int(cache['signal_length']),
                'source_type': str(cache['source_type'].item()),
                'file_path': str(cache['file_path'].item()),
                'grid_row': None if int(cache['grid_row']) < 0 else int(cache['grid_row']),
                'grid_col': None if int(cache['grid_col']) < 0 else int(cache['grid_col']),
            }

    def save_manifest(self):
        manifest_path = self.cache_dir / 'manifest.json'
        payload = {
            'namespace': self.namespace,
            'processor_kwargs': self.processor_kwargs,
        }
        with open(manifest_path, 'w') as f:
            json.dump(payload, f, indent=2)

    def count_existing(self, files: Iterable[str | Path]) -> int:
        return sum(1 for file_path in files if self.exists(file_path))
