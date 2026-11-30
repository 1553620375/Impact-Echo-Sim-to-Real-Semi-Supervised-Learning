#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Fine-Tune 训练器

第五章第二阶段流程：
    Source-only 权重初始化 -> 真实有标签 K-shot 微调 -> 真实测试集评估
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from core.dataset import IEDefectDataset
from models.backbones import BACKBONE_NAMES, Classifier
from training.source_trainer import SourceOnlyTrainer
from utils.augmentation import build_finetune_augmentation
from utils.checkpoint import CheckpointManager

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FineTuneTrainer(SourceOnlyTrainer):
    """
    Fine-tune 训练器。

    只使用真实有标签数据进行目标域微调，测试结果统一在真实测试集上报告。
    """

    def build_real_labeled_dataset(
        self,
        data_root: str,
        augment: bool,
        return_metadata: bool = False,
    ) -> IEDefectDataset:
        aug = None
        if augment:
            aug_cfg = self.config.get('augmentation', {}).get('finetune', {})
            aug = build_finetune_augmentation(aug_cfg)

        dataset = IEDefectDataset(
            data_root=data_root,
            subset='train',
            source='real',
            labeled=True,
            transform=aug,
            to_rgb=self.config.get('signal', {}).get('to_rgb', True),
            return_metadata=return_metadata,
            processor_kwargs={**self._get_processor_kwargs(), **self._get_cache_kwargs()},
        )
        logger.info(f"真实有标签数据集大小: {len(dataset)} | augment={augment}")
        return dataset

    def split_validation_pool(
        self,
        labels: np.ndarray,
        val_samples_per_class: int,
        split_seed: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(split_seed)
        val_indices: List[int] = []
        pool_indices: List[int] = []

        for class_idx in sorted(set(labels.tolist())):
            class_indices = np.where(labels == class_idx)[0]
            shuffled = rng.permutation(class_indices)
            n_val = min(val_samples_per_class, len(shuffled))
            val_indices.extend(shuffled[:n_val].tolist())
            pool_indices.extend(shuffled[n_val:].tolist())

        val_indices = np.array(sorted(val_indices), dtype=np.int64)
        pool_indices = np.array(sorted(pool_indices), dtype=np.int64)
        logger.info(
            f"固定验证集划分完成: val={len(val_indices)} | pool={len(pool_indices)} | "
            f"val_per_class={val_samples_per_class}"
        )
        return val_indices, pool_indices

    def select_k_shot_indices(
        self,
        labels: np.ndarray,
        pool_indices: np.ndarray,
        n_labeled_per_class: int,
        seed: int,
    ) -> np.ndarray:
        rng = np.random.default_rng(seed)
        selected: List[int] = []

        for class_idx in sorted(set(labels.tolist())):
            class_pool = pool_indices[labels[pool_indices] == class_idx]
            if len(class_pool) < n_labeled_per_class:
                raise ValueError(
                    f"类别 {class_idx} 可用样本不足: 需要 {n_labeled_per_class}，实际 {len(class_pool)}"
                )
            chosen = rng.choice(class_pool, size=n_labeled_per_class, replace=False)
            selected.extend(chosen.tolist())

        selected = np.array(sorted(selected), dtype=np.int64)
        logger.info(
            f"K-shot 训练集抽样完成: K={n_labeled_per_class} | 总计={len(selected)}"
        )
        return selected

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
        split_seed: int,
        shot_seed: int,
        n_labeled_per_class: int,
    ) -> None:
        manifest = {
            'backbone': self.config.get('model', {}).get('backbone', 'resnet50'),
            'split_seed': int(split_seed),
            'shot_seed': int(shot_seed),
            'n_labeled_per_class': int(n_labeled_per_class),
            'val_samples_per_class': int(self.config.get('data', {}).get('val_samples_per_class', 6)),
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
        test_metrics: Dict,
        n_labeled_per_class: int,
        split_seed: int,
        shot_seed: int,
    ) -> None:
        summary = {
            'setup': {
                'backbone': self.config.get('model', {}).get('backbone', 'resnet50'),
                'n_labeled_per_class': int(n_labeled_per_class),
                'split_seed': int(split_seed),
                'shot_seed': int(shot_seed),
                'train_samples': int(len(train_indices)),
                'val_samples': int(len(val_indices)),
            },
            'val_summary': {
                'best_val_f1': float(self.best_val_f1),
                'best_val_loss': float(self.best_val_loss),
            },
            'test_summary': {
                key: float(value)
                for key, value in test_metrics.items()
                if key != 'boundary_metrics_path'
            },
        }
        if 'boundary_metrics_path' in test_metrics:
            summary['test_summary']['boundary_metrics_path'] = test_metrics['boundary_metrics_path']
        with open(self.exp_dir / 'summary.json', 'w') as f:
            json.dump(summary, f, indent=2)

    def validate_init_checkpoint(self, init_checkpoint: Optional[str]) -> Optional[str]:
        if not init_checkpoint:
            logger.warning('未提供 init_checkpoint，将直接从当前 backbone 初始权重开始微调')
            return None

        ckpt_path = str(Path(init_checkpoint).expanduser().resolve())
        if not Path(ckpt_path).exists():
            raise FileNotFoundError(f"初始化权重文件不存在: {ckpt_path}")

        logger.info(f"初始化权重路径确认: {ckpt_path}")
        return ckpt_path

    def load_init_checkpoint(self, model: Classifier, init_checkpoint: Optional[str]) -> None:
        ckpt_path = self.validate_init_checkpoint(init_checkpoint)
        if ckpt_path is None:
            return
        manager = CheckpointManager(str(self.ckpt_dir))
        manager.load_weights_only(model, ckpt_path)
        logger.info(f"已加载 Source-only 初始化权重: {ckpt_path}")

    def run(
        self,
        data_root: str,
        num_epochs: int = 40,
        backbone: str = 'resnet50',
        n_labeled_per_class: int = 10,
        val_samples_per_class: int = 6,
        split_seed: int = 42,
        seed: int = 42,
        init_checkpoint: Optional[str] = None,
        max_test_samples_per_class: Optional[int] = None,
    ) -> Dict:
        if backbone not in BACKBONE_NAMES:
            raise ValueError(f"未知骨干网络: {backbone}")

        torch.manual_seed(seed)
        np.random.seed(seed)

        logger.info(
            f"Fine-tune 启动 | backbone={backbone} | seed={seed} | "
            f"K={n_labeled_per_class} | split_seed={split_seed}"
        )
        logger.info(f"图像处理参数: {self._get_processor_kwargs()}")
        init_checkpoint = self.validate_init_checkpoint(
            init_checkpoint or self.config.get('model', {}).get('init_checkpoint')
        )

        train_dataset = self.build_real_labeled_dataset(data_root, augment=True)
        val_dataset = self.build_real_labeled_dataset(data_root, augment=False)
        test_dataset = self.build_real_test_dataset(data_root)

        labels = self.collect_labels(val_dataset)
        val_indices, pool_indices = self.split_validation_pool(
            labels=labels,
            val_samples_per_class=val_samples_per_class,
            split_seed=split_seed,
        )
        train_indices = self.select_k_shot_indices(
            labels=labels,
            pool_indices=pool_indices,
            n_labeled_per_class=n_labeled_per_class,
            seed=seed,
        )

        test_labels = self.collect_labels(test_dataset)
        base_test_indices = self.select_balanced_indices(test_labels, max_test_samples_per_class, seed)
        if len(base_test_indices) == len(test_dataset):
            base_test_indices = None

        cache_files = [val_dataset.files[i] for i in sorted(set(train_indices.tolist() + val_indices.tolist()))]
        if base_test_indices is None:
            test_cache_files = list(test_dataset.files)
        else:
            test_cache_files = [test_dataset.files[i] for i in base_test_indices.tolist()]

        self.prepare_image_cache(data_root, cache_files, description='finetune_train_val_active_set')
        self.prepare_image_cache(data_root, test_cache_files, description='real_test_eval_set')

        self.save_split_manifest(
            dataset=val_dataset,
            labels=labels,
            train_indices=train_indices,
            val_indices=val_indices,
            split_seed=split_seed,
            shot_seed=seed,
            n_labeled_per_class=n_labeled_per_class,
        )

        train_loader = self.build_loader(train_dataset, train_indices, shuffle=True, drop_last=False)
        val_loader = self.build_loader(val_dataset, val_indices, shuffle=False, drop_last=False)
        test_loader = self.build_test_loader(test_dataset, indices=base_test_indices)

        model = Classifier(
            backbone_name=backbone,
            num_classes=self.config.get('model', {}).get('num_classes', 4),
            pretrained=self.config.get('model', {}).get('pretrained', True),
        )
        self.load_init_checkpoint(model, init_checkpoint)
        n_params = sum(p.numel() for p in model.parameters()) / 1e6
        logger.info(f"模型参数量: {n_params:.1f}M")

        self.fit(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            num_epochs=num_epochs,
            fold_idx=0,
        )

        best_ckpt = self.ckpt_dir / 'best_f1.pth'
        test_metrics = self.run_final_evaluation(
            model=model,
            test_loader=test_loader,
            ckpt_path=str(best_ckpt),
            class_names=self.config.get('class_names'),
        )

        self.save_summary(
            train_indices=train_indices,
            val_indices=val_indices,
            test_metrics=test_metrics,
            n_labeled_per_class=n_labeled_per_class,
            split_seed=split_seed,
            shot_seed=seed,
        )
        logger.info(f"Fine-tune 完成，结果已保存到: {self.exp_dir}")

        return {
            'train_indices': train_indices,
            'val_indices': val_indices,
            'test_metrics': test_metrics,
        }
