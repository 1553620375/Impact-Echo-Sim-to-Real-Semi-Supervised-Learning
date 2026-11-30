#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Source pretrain 训练器。

用途：
    使用模拟有标签数据进行单次分层划分训练，
    产出供 Fine-tune / FixMatch / Mean Teacher 共用的统一初始化权重。
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from sklearn.model_selection import StratifiedShuffleSplit

from core.dataset import IEDefectDataset
from models.backbones import BACKBONE_NAMES, Classifier
from training.source_trainer import SourceOnlyTrainer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SourcePretrainTrainer(SourceOnlyTrainer):
    """
    单一初始化权重训练器。

    仅使用模拟数据训练与验证，不在本阶段做真实测试集评估。
    """

    def split_train_val(
        self,
        labels: np.ndarray,
        val_ratio: float,
        seed: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        splitter = StratifiedShuffleSplit(
            n_splits=1,
            test_size=val_ratio,
            random_state=seed,
        )
        train_idx, val_idx = next(splitter.split(np.arange(len(labels)), labels))
        train_idx = np.array(sorted(train_idx.tolist()), dtype=np.int64)
        val_idx = np.array(sorted(val_idx.tolist()), dtype=np.int64)
        logger.info(
            f"模拟数据单次分层划分完成: train={len(train_idx)} | "
            f"val={len(val_idx)} | val_ratio={val_ratio}"
        )
        return train_idx, val_idx

    def _summarize_split(self, labels: np.ndarray, indices: np.ndarray) -> Dict[str, int]:
        class_names = self.config.get('class_names', ['Delamination', 'Void', 'Honeycomb', 'Dense'])
        summary: Dict[str, int] = {}
        for class_idx, class_name in enumerate(class_names):
            summary[class_name] = int(np.sum(labels[indices] == class_idx))
        return summary

    def _build_manifest_records(
        self,
        dataset: IEDefectDataset,
        indices: np.ndarray,
    ) -> List[Dict]:
        records = []
        for idx in indices.tolist():
            file_path = dataset.files[idx]
            data = dataset.h5_reader.read_single(file_path)
            records.append({
                'index': idx,
                'file_path': str(file_path),
                'file_name': Path(file_path).name,
                'class_idx': int(data['class_idx']),
                'class_name': data['class_name'],
                'defect_type': data['defect_type'],
                'boundary_condition': int(data['boundary_condition']),
                'sample_rate': int(data['sample_rate']),
                'signal_length': int(data['signal_length']),
            })
        return records

    def save_split_manifest(
        self,
        dataset: IEDefectDataset,
        labels: np.ndarray,
        train_indices: np.ndarray,
        val_indices: np.ndarray,
        val_ratio: float,
        seed: int,
    ) -> None:
        manifest = {
            'backbone': self.config.get('model', {}).get('backbone', 'resnet50'),
            'seed': int(seed),
            'val_ratio': float(val_ratio),
            'train_summary': self._summarize_split(labels, train_indices),
            'val_summary': self._summarize_split(labels, val_indices),
            'train_records': self._build_manifest_records(dataset, train_indices),
            'val_records': self._build_manifest_records(dataset, val_indices),
        }
        with open(self.exp_dir / 'split_manifest.json', 'w') as f:
            json.dump(manifest, f, indent=2)

    def save_summary(
        self,
        train_indices: np.ndarray,
        val_indices: np.ndarray,
        val_ratio: float,
        seed: int,
        best_ckpt_path: str,
    ) -> None:
        summary = {
            'setup': {
                'backbone': self.config.get('model', {}).get('backbone', 'resnet50'),
                'seed': int(seed),
                'val_ratio': float(val_ratio),
                'train_samples': int(len(train_indices)),
                'val_samples': int(len(val_indices)),
            },
            'val_summary': {
                'best_val_f1': float(self.best_val_f1),
                'best_val_loss': float(self.best_val_loss),
            },
            'artifacts': {
                'best_f1_checkpoint': best_ckpt_path,
            },
        }
        with open(self.exp_dir / 'summary.json', 'w') as f:
            json.dump(summary, f, indent=2)

    def run(
        self,
        data_root: str,
        num_epochs: int = 100,
        backbone: str = 'resnet50',
        val_ratio: float = 0.1,
        seed: int = 42,
        resume_ckpt: Optional[str] = None,
        max_train_samples_per_class: Optional[int] = None,
    ) -> Dict:
        if backbone not in BACKBONE_NAMES:
            raise ValueError(f"未知骨干网络: {backbone}")
        if not (0.0 < val_ratio < 1.0):
            raise ValueError(f"val_ratio 必须在 (0, 1) 内，当前为 {val_ratio}")

        self.configure_reproducibility(seed)

        logger.info(
            f"Source pretrain 启动 | backbone={backbone} | seed={seed} | val_ratio={val_ratio}"
        )
        logger.info(f"图像处理参数: {self._get_processor_kwargs()}")

        train_dataset = self.build_simulation_dataset(data_root, augment=True)
        val_dataset = self.build_simulation_dataset(data_root, augment=False)

        labels = self.collect_labels(val_dataset)
        base_indices = self.select_balanced_indices(labels, max_train_samples_per_class, seed)
        base_labels = labels[base_indices]
        train_rel, val_rel = self.split_train_val(base_labels, val_ratio=val_ratio, seed=seed)
        train_indices = base_indices[train_rel]
        val_indices = base_indices[val_rel]

        val_cache_files = [val_dataset.files[i] for i in val_indices.tolist()]
        self.prepare_image_cache(data_root, val_cache_files, description='source_pretrain_val_subset')
        if getattr(train_dataset, 'signal_transform', None) is None:
            train_cache_files = [train_dataset.files[i] for i in train_indices.tolist()]
            self.prepare_image_cache(data_root, train_cache_files, description='source_pretrain_train_subset')

        self.save_split_manifest(
            dataset=val_dataset,
            labels=labels,
            train_indices=train_indices,
            val_indices=val_indices,
            val_ratio=val_ratio,
            seed=seed,
        )

        train_loader = self.build_loader(train_dataset, train_indices, shuffle=True, drop_last=True)
        val_loader = self.build_loader(val_dataset, val_indices, shuffle=False, drop_last=False)

        model = Classifier(
            backbone_name=backbone,
            num_classes=self.config.get('model', {}).get('num_classes', 4),
            pretrained=self.config.get('model', {}).get('pretrained', True),
        )
        n_params = sum(p.numel() for p in model.parameters()) / 1e6
        logger.info(f"模型参数量: {n_params:.1f}M")

        self.fit(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            num_epochs=num_epochs,
            fold_idx=0,
            resume_from=resume_ckpt,
        )

        best_ckpt = self.ckpt_dir / 'best_f1.pth'
        self.save_summary(
            train_indices=train_indices,
            val_indices=val_indices,
            val_ratio=val_ratio,
            seed=seed,
            best_ckpt_path=str(best_ckpt),
        )
        logger.info(f"Source pretrain 完成，结果已保存到: {self.exp_dir}")

        return {
            'train_indices': train_indices,
            'val_indices': val_indices,
            'best_ckpt': str(best_ckpt),
        }
