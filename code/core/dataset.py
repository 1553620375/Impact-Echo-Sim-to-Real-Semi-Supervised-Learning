#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PyTorch数据集模块

功能:
    1. 整合所有数据处理步骤
    2. 支持有标签和无标签数据
    3. 支持半监督学习（弱强增强）
    4. 支持4分类任务
"""

import random
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from typing import Any, Dict, List, Optional, Callable, Tuple, Union
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# 类别定义
CLASS_NAMES = ['Delamination', 'Void', 'Honeycomb', 'Dense']
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASS_NAMES)}
N_CLASSES = len(CLASS_NAMES)


class IEDefectDataset(Dataset):
    """
    冲击回波缺陷检测数据集

    完整处理流程:
        H5文件 → 时域信号 → 预处理 → CWT → 能量谱 → 224×224图像
    """

    def __init__(self,
                 data_root: str,
                 subset: str = 'train',
                 source: str = 'simulate',
                 labeled: bool = True,
                 signal_transform: Optional[Callable] = None,
                 transform: Optional[Callable] = None,
                 to_rgb: bool = True,
                 return_metadata: bool = False,
                 processor_kwargs: Optional[Dict[str, Any]] = None,
                 cache_limit: int = 1000):
        """
        Args:
            data_root: 数据根目录
            subset: 'train' 或 'test'
            source: 'simulate' 或 'real'
            labeled: 是否有标签（仅对real有效）
            signal_transform: 时域信号增强/随机化
            transform: 数据增强函数
            to_rgb: 是否转换为3通道（预训练模型需要）
            return_metadata: 是否返回元数据（测试评估与分析用）
            processor_kwargs: SignalToImageProcessor 参数
            cache_limit: 最大缓存样本数
        """
        from .h5_reader import H5Reader
        from .image_cache import ImageCacheManager
        from .image_resize import SignalToImageProcessor

        self.data_root = Path(data_root)
        self.subset = subset
        self.source = source
        self.labeled = labeled
        self.signal_transform = signal_transform
        self.transform = transform
        self.to_rgb = to_rgb
        self.return_metadata = return_metadata
        self.cache_limit = cache_limit
        self.processor_kwargs = processor_kwargs or {}
        self.disk_cache_namespace = None
        self.disk_cache_manager = None

        if self.processor_kwargs.get('cache_namespace') and self.signal_transform is None:
            self.disk_cache_namespace = self.processor_kwargs['cache_namespace']
            self.disk_cache_manager = ImageCacheManager(
                data_root=str(self.data_root),
                processor_kwargs=self.processor_kwargs,
                cache_root=self.processor_kwargs.get('cache_root'),
                namespace=self.disk_cache_namespace,
            )

        # 初始化H5读取器
        self.h5_reader = H5Reader(data_root)

        # 初始化图像处理器（信号→图像）
        processor_cfg = {
            k: v for k, v in self.processor_kwargs.items()
            if k not in {'cache_root', 'cache_namespace'}
        }
        self.image_processor = SignalToImageProcessor(**processor_cfg)

        # 收集文件路径
        self.files = self._collect_files()

        # 缓存已处理的数据（可选，加速训练）
        self.cache = {}

        logger.info(
            f"IEDefectDataset初始化: {subset}/{source}/{'label' if labeled else 'no-label'}, "
            f"样本数: {len(self.files)}, return_metadata={return_metadata}"
        )

    def _collect_files(self) -> List[Path]:
        """收集H5文件路径"""
        return self.h5_reader.collect_files(self.subset, self.source, self.labeled)

    def __len__(self) -> int:
        return len(self.files)

    def _build_metadata(self, data_dict: Dict[str, Any], idx: int) -> Dict[str, Any]:
        """
        构造与样本绑定的轻量元数据。
        """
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

    def __getitem__(self, idx: int) -> Union[Tuple[torch.Tensor, int], Tuple[torch.Tensor, int, Dict[str, Any]], torch.Tensor]:
        """
        获取单个样本

        Returns:
            如果有标签: (image, label)
            如果无标签: image
        """
        file_path = self.files[idx]

        # 检查内存缓存
        if file_path in self.cache:
            data_dict = self.cache[file_path]
        elif self.disk_cache_manager is not None and self.disk_cache_manager.exists(file_path):
            data_dict = self.disk_cache_manager.load(file_path)
        else:
            # 读取H5文件
            data_dict = self.h5_reader.read_single(file_path)
            if self.signal_transform is None:
                signal = data_dict['signal']
                sample_rate = data_dict['sample_rate']
                image = self.image_processor.process(signal, sample_rate)
                data_dict['image'] = image
                if self.disk_cache_manager is not None:
                    self.disk_cache_manager.save(file_path, data_dict, image)
            if len(self.cache) < self.cache_limit:
                self.cache[file_path] = data_dict

        if self.signal_transform is not None:
            signal = data_dict['signal'].astype(np.float32).copy()
            signal = self.signal_transform(signal)
            image = self.image_processor.process(signal, data_dict['sample_rate'])
        else:
            if 'image' not in data_dict:
                image = self.image_processor.process(data_dict['signal'], data_dict['sample_rate'])
                data_dict['image'] = image
            image = data_dict['image'].copy()

        # 数据增强
        if self.transform is not None:
            image = self.transform(image)

        # 转换为Tensor
        if self.to_rgb:
            # 转换为3通道
            image = np.stack([image, image, image], axis=0)
        else:
            # 单通道
            image = image[np.newaxis, ...]

        image_tensor = torch.from_numpy(image.astype(np.float32))

        # 返回
        if self.labeled:
            label = data_dict['class_idx']
            if self.return_metadata:
                return image_tensor, label, self._build_metadata(data_dict, idx)
            return image_tensor, label
        else:
            return image_tensor


class SemiSupervisedDataset(Dataset):
    """
    半监督数据集

    同时返回有标签和无标签数据
    用于FixMatch和Mean Teacher训练
    """

    def __init__(self,
                 data_root: str,
                 subset: str = 'train',
                 n_labeled_per_class: int = 10,
                 transform_weak: Optional[Callable] = None,
                 transform_strong: Optional[Callable] = None,
                 to_rgb: bool = True):
        """
        Args:
            data_root: 数据根目录
            subset: 'train' 或 'test'
            n_labeled_per_class: 每类有标签样本数
            transform_weak: 弱增强函数
            transform_strong: 强增强函数
            to_rgb: 是否转换为3通道
        """
        from .h5_reader import H5Reader
        from .image_resize import SignalToImageProcessor

        self.data_root = Path(data_root)
        self.subset = subset
        self.n_labeled_per_class = n_labeled_per_class
        self.transform_weak = transform_weak
        self.transform_strong = transform_strong
        self.to_rgb = to_rgb

        # 初始化处理器
        self.h5_reader = H5Reader(data_root)
        self.image_processor = SignalToImageProcessor(
            resize_method='temporal_segment',
            normalize_method='zscore'
        )

        # 分离有标签和无标签数据
        self._split_labeled_unlabeled()

        logger.info(f"SemiSupervisedDataset初始化: "
                   f"有标签={len(self.labeled_files)}, "
                   f"无标签={len(self.unlabeled_files)}")

    def _split_labeled_unlabeled(self):
        """分离有标签和无标签数据"""
        # 收集真实有标签数据
        real_labeled_files = self.h5_reader.collect_files(
            self.subset, 'real', labeled=True
        )

        # 按类别分组
        class_files = {i: [] for i in range(N_CLASSES)}
        for file_path in real_labeled_files:
            data = self.h5_reader.read_single(file_path)
            class_idx = data['class_idx']
            class_files[class_idx].append(file_path)

        # 每类选择n_labeled_per_class个作为有标签数据
        self.labeled_files = []
        for class_idx in range(N_CLASSES):
            files = class_files[class_idx]
            n = min(self.n_labeled_per_class, len(files))
            self.labeled_files.extend(files[:n])

        # 剩余的真实有标签数据作为无标签数据使用
        unlabeled_pool = []
        for class_idx in range(N_CLASSES):
            files = class_files[class_idx]
            if len(files) > self.n_labeled_per_class:
                unlabeled_pool.extend(files[self.n_labeled_per_class:])

        # 收集真实无标签数据
        real_unlabeled_files = self.h5_reader.collect_files(
            self.subset, 'real', labeled=False
        )

        # 合并所有无标签数据
        self.unlabeled_files = unlabeled_pool + real_unlabeled_files

    def __len__(self) -> int:
        # 返回有标签数据集大小（epoch计算用）
        return len(self.labeled_files)

    def __getitem__(self, idx: int) -> Dict:
        """
        获取有标签和无标签样本

        Returns:
            {
                'labeled_x': 有标签图像,
                'labeled_y': 有标签类别,
                'unlabeled_x': 无标签图像,
                'unlabeled_x_weak': 弱增强无标签图像,
                'unlabeled_x_strong': 强增强无标签图像,
            }
        """
        import random

        # 有标签数据
        labeled_file = self.labeled_files[idx]
        labeled_data = self.h5_reader.read_single(labeled_file)
        labeled_signal = labeled_data['signal']
        labeled_sample_rate = labeled_data['sample_rate']
        labeled_image = self.image_processor.process(labeled_signal, labeled_sample_rate)

        # 无标签数据（随机采样，import random 已在文件开头）
        unlabeled_file = random.choice(self.unlabeled_files)
        unlabeled_data = self.h5_reader.read_single(unlabeled_file)
        unlabeled_signal = unlabeled_data['signal']
        unlabeled_sample_rate = unlabeled_data['sample_rate']
        unlabeled_image = self.image_processor.process(unlabeled_signal, unlabeled_sample_rate)

        # 应用增强
        if self.transform_weak is not None:
            labeled_image_aug = self.transform_weak(labeled_image)
        else:
            labeled_image_aug = labeled_image

        # 对无标签数据应用弱强增强
        if self.transform_weak is not None and self.transform_strong is not None:
            unlabeled_image_weak, unlabeled_image_strong = \
                self.transform_weak(unlabeled_image), self.transform_strong(unlabeled_image)
        else:
            unlabeled_image_weak = unlabeled_image
            unlabeled_image_strong = unlabeled_image

        # 转换为Tensor
        def to_tensor(img):
            if self.to_rgb:
                img = np.stack([img, img, img], axis=0)
            else:
                img = img[np.newaxis, ...]
            return torch.from_numpy(img.astype(np.float32))

        return {
            'labeled_x': to_tensor(labeled_image_aug),
            'labeled_y': labeled_data['class_idx'],
            'unlabeled_x': to_tensor(unlabeled_image),
            'unlabeled_x_weak': to_tensor(unlabeled_image_weak),
            'unlabeled_x_strong': to_tensor(unlabeled_image_strong),
        }


# ============================================================================
# 数据加载器工厂函数
# ============================================================================

def create_dataloaders(data_root: str,
                      batch_size: int = 32,
                      num_workers: int = 4,
                      method: str = 'source_only',
                      n_labeled_per_class: int = 10,
                      to_rgb: bool = True,
                      processor_kwargs: Optional[Dict[str, Any]] = None) -> Dict:
    """
    创建数据加载器

    Args:
        data_root: 数据根目录
        batch_size: 批次大小
        num_workers: 数据加载线程数
        method: 训练方法
            - 'source_only': 只使用模拟数据
            - 'finetune': 模拟数据 + 真实有标签数据
            - 'fixmatch': 半监督学习
            - 'mean_teacher': 半监督学习
        n_labeled_per_class: 每类有标签样本数
        to_rgb: 是否转换为3通道

    Returns:
        loaders: 包含训练、验证、测试数据加载器的字典
    """
    from utils.augmentation import Augmentation, build_source_only_augmentation

    loaders = {}
    processor_kwargs = processor_kwargs or {}

    # 模拟数据集（源域）
    if method in ['source_only', 'finetune', 'fixmatch', 'mean_teacher']:
        sim_dataset = IEDefectDataset(
            data_root=data_root,
            subset='train',
            source='simulate',
            labeled=True,
            transform=build_source_only_augmentation() if method == 'source_only' else Augmentation(mode='weak'),
            to_rgb=to_rgb,
            processor_kwargs=processor_kwargs,
        )
        loaders['source'] = DataLoader(
            sim_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True
        )

    # 真实有标签数据集
    if method in ['finetune', 'fixmatch', 'mean_teacher']:
        real_labeled_dataset = IEDefectDataset(
            data_root=data_root,
            subset='train',
            source='real',
            labeled=True,
            transform=Augmentation(mode='weak'),
            to_rgb=to_rgb,
            processor_kwargs=processor_kwargs,
        )
        loaders['target_labeled'] = DataLoader(
            real_labeled_dataset,
            batch_size=max(1, batch_size // 4),
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True
        )

    # 真实无标签数据集（半监督）
    if method in ['fixmatch', 'mean_teacher']:
        ssl_dataset = SemiSupervisedDataset(
            data_root=data_root,
            subset='train',
            n_labeled_per_class=n_labeled_per_class,
            transform_weak=Augmentation(mode='weak'),
            transform_strong=Augmentation(mode='strong'),
            to_rgb=to_rgb
        )
        loaders['semisup'] = DataLoader(
            ssl_dataset,
            batch_size=max(1, batch_size // 2),
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True
        )

    # 测试集
    test_dataset = IEDefectDataset(
        data_root=data_root,
        subset='test',
        source='real',
        labeled=True,
        transform=None,
        to_rgb=to_rgb,
        return_metadata=True,
        processor_kwargs=processor_kwargs,
    )
    loaders['test'] = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    return loaders


# ============================================================================
# 测试函数
# ============================================================================
