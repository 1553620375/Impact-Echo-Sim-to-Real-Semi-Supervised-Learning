#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
真实监督上限训练器

第五章补充解释实验流程：
    真实有标签训练集 -> 内部分层划分 val -> 剩余全量真实标签监督训练 -> 真实测试集评估
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from models.backbones import BACKBONE_NAMES, Classifier
from training.finetune_trainer import FineTuneTrainer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RealSupervisedTrainer(FineTuneTrainer):
    """
    当前真实标签条件下的监督参考上界训练器。

    与 Fine-tune 的关键区别：
        - 不做 K-shot 抽样
        - 训练集使用除验证集外的全部真实有标签样本
        - 不使用模拟数据
        - 不使用真实无标签数据
    """

    def split_full_train_validation(
        self,
        labels: np.ndarray,
        active_indices: np.ndarray,
        val_samples_per_class: int,
        split_seed: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(split_seed)
        val_indices: List[int] = []
        train_indices: List[int] = []

        active_indices = np.array(sorted(active_indices.tolist()), dtype=np.int64)
        active_labels = labels[active_indices]

        for class_idx in sorted(set(active_labels.tolist())):
            class_active = active_indices[active_labels == class_idx]
            shuffled = rng.permutation(class_active)
            n_val = min(val_samples_per_class, len(shuffled))
            if len(shuffled) - n_val <= 0:
                raise ValueError(
                    f"类别 {class_idx} 划分验证集后无剩余训练样本: "
                    f"active={len(shuffled)}, val={n_val}"
                )
            val_indices.extend(shuffled[:n_val].tolist())
            train_indices.extend(shuffled[n_val:].tolist())

        val_indices = np.array(sorted(val_indices), dtype=np.int64)
        train_indices = np.array(sorted(train_indices), dtype=np.int64)
        logger.info(
            f"真实监督划分完成: train={len(train_indices)} | val={len(val_indices)} | "
            f"val_per_class={val_samples_per_class}"
        )
        return train_indices, val_indices

    def save_split_manifest(
        self,
        dataset,
        labels: np.ndarray,
        train_indices: np.ndarray,
        val_indices: np.ndarray,
        split_seed: int,
        run_seed: int,
        init_checkpoint: Optional[str],
    ) -> None:
        manifest = {
            'backbone': self.config.get('model', {}).get('backbone', 'resnet50'),
            'split_seed': int(split_seed),
            'run_seed': int(run_seed),
            'val_samples_per_class': int(self.config.get('data', {}).get('val_samples_per_class', 6)),
            'init_strategy': 'source_init' if init_checkpoint else 'scratch',
            'init_checkpoint': init_checkpoint,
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
        split_seed: int,
        run_seed: int,
        init_checkpoint: Optional[str],
    ) -> None:
        summary = {
            'setup': {
                'backbone': self.config.get('model', {}).get('backbone', 'resnet50'),
                'split_seed': int(split_seed),
                'run_seed': int(run_seed),
                'init_strategy': 'source_init' if init_checkpoint else 'scratch',
                'init_checkpoint': init_checkpoint,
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

    def run(
        self,
        data_root: str,
        num_epochs: int = 40,
        backbone: str = 'resnet50',
        val_samples_per_class: int = 6,
        split_seed: int = 42,
        seed: int = 42,
        init_checkpoint: Optional[str] = None,
        max_real_samples_per_class: Optional[int] = None,
        max_test_samples_per_class: Optional[int] = None,
    ) -> Dict:
        if backbone not in BACKBONE_NAMES:
            raise ValueError(f"未知骨干网络: {backbone}")

        torch.manual_seed(seed)
        np.random.seed(seed)

        logger.info(
            f"真实监督上限启动 | backbone={backbone} | seed={seed} | split_seed={split_seed}"
        )
        logger.info(f"图像处理参数: {self._get_processor_kwargs()}")
        init_checkpoint = self.validate_init_checkpoint(
            init_checkpoint or self.config.get('model', {}).get('init_checkpoint')
        )

        train_dataset = self.build_real_labeled_dataset(data_root, augment=True)
        val_dataset = self.build_real_labeled_dataset(data_root, augment=False)
        test_dataset = self.build_real_test_dataset(data_root)

        labels = self.collect_labels(val_dataset)
        active_indices = self.select_balanced_indices(labels, max_real_samples_per_class, seed)
        train_indices, val_indices = self.split_full_train_validation(
            labels=labels,
            active_indices=active_indices,
            val_samples_per_class=val_samples_per_class,
            split_seed=split_seed,
        )

        test_labels = self.collect_labels(test_dataset)
        base_test_indices = self.select_balanced_indices(test_labels, max_test_samples_per_class, seed)
        if len(base_test_indices) == len(test_dataset):
            base_test_indices = None

        cache_files = [val_dataset.files[i] for i in active_indices.tolist()]
        if base_test_indices is None:
            test_cache_files = list(test_dataset.files)
        else:
            test_cache_files = [test_dataset.files[i] for i in base_test_indices.tolist()]

        self.prepare_image_cache(data_root, cache_files, description='real_supervised_active_set')
        self.prepare_image_cache(data_root, test_cache_files, description='real_test_eval_set')

        self.save_split_manifest(
            dataset=val_dataset,
            labels=labels,
            train_indices=train_indices,
            val_indices=val_indices,
            split_seed=split_seed,
            run_seed=seed,
            init_checkpoint=init_checkpoint,
        )

        train_loader = self.build_loader(train_dataset, train_indices, shuffle=True, drop_last=False)
        val_loader = self.build_loader(val_dataset, val_indices, shuffle=False, drop_last=False)
        test_loader = self.build_test_loader(test_dataset, indices=base_test_indices)

        pretrained = bool(self.config.get('model', {}).get('pretrained', False))
        if init_checkpoint and pretrained:
            logger.info('检测到 source_init 模式，禁用外部预训练权重以避免额外初始化干扰')
            pretrained = False

        model = Classifier(
            backbone_name=backbone,
            num_classes=self.config.get('model', {}).get('num_classes', 4),
            pretrained=pretrained,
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
            split_seed=split_seed,
            run_seed=seed,
            init_checkpoint=init_checkpoint,
        )
        logger.info(f"真实监督上限实验完成，结果已保存到: {self.exp_dir}")

        return {
            'active_indices': active_indices,
            'train_indices': train_indices,
            'val_indices': val_indices,
            'test_metrics': test_metrics,
            'best_ckpt': str(best_ckpt),
            'init_checkpoint': init_checkpoint,
        }
