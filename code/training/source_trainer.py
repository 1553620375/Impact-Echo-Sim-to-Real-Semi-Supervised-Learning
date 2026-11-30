#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Source-Only 训练器

第五章基线流程：
    模拟训练集训练 -> 模拟验证集选模 -> 真实测试集评估
"""

import csv
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, Subset

from core.dataset import IEDefectDataset
from core.h5_reader import H5Reader
from core.image_cache import ImageCacheManager
from core.image_resize import SignalToImageProcessor
from models.backbones import BACKBONE_NAMES, Classifier
from training.base_trainer import BaseTrainer
from utils.augmentation import build_source_only_augmentation, build_source_signal_randomization_lite
from utils.metrics import summarize_metric_dicts

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SourceOnlyTrainer(BaseTrainer):
    """
    Source-only 训练器。

    只用模拟有标签数据训练，最终结果在真实测试集上报告。
    """

    def _get_processor_kwargs(self) -> Dict:
        signal_cfg = self.config.get('signal', {})
        return {
            'resize_method': signal_cfg.get('resize_method', 'block_max'),
            'normalize_method': signal_cfg.get('normalize_method', 'zscore'),
            'spectrum_type': signal_cfg.get('spectrum_type', 'amplitude'),
        }

    def _get_cache_kwargs(self) -> Dict:
        cache_cfg = self.config.get('cache', {})
        if not cache_cfg.get('enabled', True):
            return {}
        return {
            'cache_root': cache_cfg.get('root_dir'),
            'cache_namespace': cache_cfg.get('namespace', 'source_only'),
        }

    def _get_dataset_cache_limit(self, key: str, default: int = 1000) -> int:
        data_cfg = self.config.get('data', {})
        return int(data_cfg.get(key, data_cfg.get('dataset_cache_limit', default)))

    def prepare_image_cache(self,
                            data_root: str,
                            file_paths: List[Path],
                            description: str):
        """
        预计算图像缓存。
        """
        processor_kwargs = self._get_processor_kwargs()
        cache_kwargs = self._get_cache_kwargs()
        if not cache_kwargs:
            logger.info("缓存已禁用，跳过预计算")
            return
        reader = H5Reader(data_root)
        files = file_paths

        cache_manager = ImageCacheManager(
            data_root=data_root,
            processor_kwargs=processor_kwargs,
            cache_root=cache_kwargs['cache_root'],
            namespace=cache_kwargs['cache_namespace'],
        )
        existing = cache_manager.count_existing(files)
        missing = len(files) - existing
        logger.info(
            f"缓存检查 {description}: "
            f"existing={existing}, missing={missing}"
        )

        if missing == 0:
            cache_manager.save_manifest()
            return

        processor = SignalToImageProcessor(**processor_kwargs)
        for idx, file_path in enumerate(files, start=1):
            if cache_manager.exists(file_path):
                continue
            data = reader.read_single(file_path)
            image = processor.process(data['signal'], data['sample_rate'])
            cache_manager.save(file_path, data, image)
            if idx % 200 == 0 or idx == len(files):
                logger.info(f"缓存预计算进度: {idx}/{len(files)}")

        cache_manager.save_manifest()

    def build_simulation_dataset(self, data_root: str, augment: bool) -> IEDefectDataset:
        aug = None
        signal_randomization = None
        if augment:
            aug_cfg = self.config.get('augmentation', {}).get('source_only', {})
            aug = build_source_only_augmentation(aug_cfg)
            signal_cfg = self.config.get('augmentation', {}).get('source_signal_randomization_lite', {})
            signal_randomization = build_source_signal_randomization_lite(signal_cfg)

        dataset = IEDefectDataset(
            data_root=data_root,
            subset='train',
            source='simulate',
            labeled=True,
            signal_transform=signal_randomization,
            transform=aug,
            to_rgb=self.config.get('signal', {}).get('to_rgb', True),
            processor_kwargs={**self._get_processor_kwargs(), **self._get_cache_kwargs()},
            cache_limit=self._get_dataset_cache_limit('source_dataset_cache_limit', 1000),
        )
        logger.info(f"模拟数据集大小: {len(dataset)} | augment={augment}")
        return dataset

    def build_real_test_dataset(self, data_root: str) -> IEDefectDataset:
        dataset = IEDefectDataset(
            data_root=data_root,
            subset='test',
            source='real',
            labeled=True,
            transform=None,
            to_rgb=self.config.get('signal', {}).get('to_rgb', True),
            return_metadata=True,
            processor_kwargs={**self._get_processor_kwargs(), **self._get_cache_kwargs()},
            cache_limit=self._get_dataset_cache_limit('test_dataset_cache_limit', 1000),
        )
        logger.info(f"真实测试集大小: {len(dataset)}")
        return dataset

    def collect_labels(self, dataset: IEDefectDataset) -> np.ndarray:
        labels = []
        for file_path in dataset.files:
            data = dataset.h5_reader.read_single(file_path)
            labels.append(data['class_idx'])
        return np.array(labels, dtype=np.int64)

    def select_balanced_indices(self,
                                labels: np.ndarray,
                                max_samples_per_class: Optional[int],
                                seed: int) -> np.ndarray:
        if max_samples_per_class is None:
            return np.arange(len(labels))

        rng = np.random.default_rng(seed)
        selected = []
        for class_idx in sorted(set(labels.tolist())):
            class_indices = np.where(labels == class_idx)[0]
            n_select = min(max_samples_per_class, len(class_indices))
            chosen = rng.choice(class_indices, size=n_select, replace=False)
            selected.extend(chosen.tolist())

        selected = np.array(sorted(selected), dtype=np.int64)
        logger.info(
            f"启用平衡子集: 每类最多 {max_samples_per_class} 个样本，总计 {len(selected)} 个"
        )
        return selected

    def get_fold_splits(self,
                        labels: np.ndarray,
                        base_indices: np.ndarray,
                        n_folds: int,
                        seed: int) -> List[Tuple[np.ndarray, np.ndarray]]:
        selected_labels = labels[base_indices]
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        splits = []
        for train_rel, val_rel in skf.split(base_indices, selected_labels):
            splits.append((base_indices[train_rel], base_indices[val_rel]))
        logger.info(f"生成 {n_folds}-fold 分层划分")
        return splits

    def build_loader(self,
                     dataset: IEDefectDataset,
                     indices: np.ndarray,
                     shuffle: bool,
                     drop_last: bool = False,
                     seed_offset: int = 0) -> DataLoader:
        train_batch_size = self.config.get('training', {}).get('batch_size', 32)
        eval_batch_size = self.config.get('training', {}).get('eval_batch_size', train_batch_size)
        batch_size = eval_batch_size if (not shuffle and not drop_last) else train_batch_size
        num_workers = self.config.get('training', {}).get('num_workers', 4)
        pin_memory = self.config.get('training', {}).get('pin_memory', True)
        if self._repro_enabled and bool(self._repro_cfg.get('force_num_workers_zero', False)):
            num_workers = 0
        persistent_workers = bool(num_workers > 0)
        if self._repro_enabled and bool(self._repro_cfg.get('disable_persistent_workers', True)):
            persistent_workers = False

        return DataLoader(
            Subset(dataset, indices.tolist()),
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=drop_last,
            persistent_workers=persistent_workers,
            **self._get_dataloader_worker_kwargs(num_workers),
            **self._get_dataloader_runtime_kwargs(seed_offset=seed_offset),
        )

    def build_test_loader(self,
                          dataset: IEDefectDataset,
                          indices: Optional[np.ndarray] = None,
                          seed_offset: int = 0) -> DataLoader:
        batch_size = self.config.get('training', {}).get(
            'eval_batch_size',
            self.config.get('training', {}).get('batch_size', 32),
        )
        num_workers = self.config.get('training', {}).get('num_workers', 4)
        pin_memory = self.config.get('training', {}).get('pin_memory', True)
        if self._repro_enabled and bool(self._repro_cfg.get('force_num_workers_zero', False)):
            num_workers = 0
        persistent_workers = bool(num_workers > 0)
        if self._repro_enabled and bool(self._repro_cfg.get('disable_persistent_workers', True)):
            persistent_workers = False

        if indices is None:
            test_dataset = dataset
        else:
            test_dataset = Subset(dataset, indices.tolist())

        return DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
            **self._get_dataloader_worker_kwargs(num_workers),
            **self._get_dataloader_runtime_kwargs(seed_offset=seed_offset),
        )

    def save_summary(self,
                     fold_results: List[Dict],
                     fold_test_results: List[Dict]):
        with open(self.exp_dir / 'fold_results.csv', 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['fold', 'best_val_f1', 'best_val_loss'])
            writer.writeheader()
            writer.writerows(fold_results)

        with open(self.exp_dir / 'fold_test_results.csv', 'w', newline='') as f:
            fieldnames = [
                'fold',
                'accuracy',
                'macro_precision',
                'macro_recall',
                'macro_f1',
                'weighted_f1',
                'boundary_metrics_path',
            ]
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in fold_test_results:
                writer.writerow({k: row.get(k, '') for k in fieldnames})

        summary = {
            'val_summary': {
                'best_val_f1': {
                    'mean': float(np.mean([r['best_val_f1'] for r in fold_results])),
                    'std': float(np.std([r['best_val_f1'] for r in fold_results])),
                },
            },
            'test_summary': summarize_metric_dicts(fold_test_results),
        }
        with open(self.exp_dir / 'test_summary.json', 'w') as f:
            json.dump(summary, f, indent=2)

    def run(self,
            data_root: str,
            num_epochs: int = 100,
            backbone: str = 'convnext_tiny',
            n_folds: int = 3,
            seed: int = 42,
            resume_fold: Optional[int] = None,
            resume_ckpt: Optional[str] = None,
            max_train_samples_per_class: Optional[int] = None,
            max_test_samples_per_class: Optional[int] = None):
        if backbone not in BACKBONE_NAMES:
            raise ValueError(f"未知骨干网络: {backbone}")

        torch.manual_seed(seed)
        np.random.seed(seed)

        logger.info(f"Source-only 启动 | backbone={backbone} | seed={seed}")
        logger.info(f"图像处理参数: {self._get_processor_kwargs()}")

        train_dataset = self.build_simulation_dataset(data_root, augment=True)
        val_dataset = self.build_simulation_dataset(data_root, augment=False)
        test_dataset = self.build_real_test_dataset(data_root)

        labels = self.collect_labels(val_dataset)
        base_train_indices = self.select_balanced_indices(labels, max_train_samples_per_class, seed)
        test_labels = self.collect_labels(test_dataset)
        base_test_indices = self.select_balanced_indices(test_labels, max_test_samples_per_class, seed)
        if len(base_test_indices) == len(test_dataset):
            base_test_indices = None

        train_cache_files = [val_dataset.files[i] for i in base_train_indices.tolist()]
        if base_test_indices is None:
            test_cache_files = list(test_dataset.files)
        else:
            test_cache_files = [test_dataset.files[i] for i in base_test_indices.tolist()]

        self.prepare_image_cache(data_root, train_cache_files, description='source_train_active_split_pool')
        self.prepare_image_cache(data_root, test_cache_files, description='real_test_eval_set')

        splits = self.get_fold_splits(labels, base_train_indices, n_folds=n_folds, seed=seed)

        fold_results = []
        fold_test_results = []

        for fold_idx, (train_idx, val_idx) in enumerate(splits):
            if resume_fold is not None and fold_idx < resume_fold:
                logger.info(f"跳过 fold {fold_idx}")
                continue

            fold_dir = self.exp_dir / f'fold_{fold_idx}'
            logger.info(f"\n{'=' * 60}")
            logger.info(f"Fold {fold_idx}/{n_folds - 1}")
            logger.info(f"训练样本: {len(train_idx)} | 验证样本: {len(val_idx)}")

            train_loader = self.build_loader(train_dataset, train_idx, shuffle=True, drop_last=True)
            val_loader = self.build_loader(val_dataset, val_idx, shuffle=False, drop_last=False)
            test_loader = self.build_test_loader(test_dataset, indices=base_test_indices)

            fold_trainer = SourceOnlyTrainer(config=self.config, exp_dir=str(fold_dir))
            model = Classifier(
                backbone_name=backbone,
                num_classes=self.config.get('model', {}).get('num_classes', 4),
                pretrained=self.config.get('model', {}).get('pretrained', True),
            )
            n_params = sum(p.numel() for p in model.parameters()) / 1e6
            logger.info(f"模型参数量: {n_params:.1f}M")

            resume = resume_ckpt if resume_fold == fold_idx else None
            fold_trainer.fit(
                model=model,
                train_loader=train_loader,
                val_loader=val_loader,
                num_epochs=num_epochs,
                fold_idx=fold_idx,
                resume_from=resume,
            )

            best_ckpt = fold_trainer.ckpt_dir / 'best_f1.pth'
            test_metrics = fold_trainer.run_final_evaluation(
                model=model,
                test_loader=test_loader,
                ckpt_path=str(best_ckpt),
                class_names=self.config.get('class_names'),
            )

            fold_results.append({
                'fold': fold_idx,
                'best_val_f1': fold_trainer.best_val_f1,
                'best_val_loss': fold_trainer.best_val_loss,
            })
            fold_test_results.append({
                'fold': fold_idx,
                **test_metrics,
            })

        if fold_results:
            self.save_summary(fold_results, fold_test_results)
            logger.info(f"Source-only 完成，结果已保存到: {self.exp_dir}")

        return fold_results, fold_test_results
