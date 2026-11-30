#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Target SSL 预适配训练器。

用途：
    source_pretrain backbone -> target real SSL pre-adaptation
    产出供后续 FixMatch + EM 使用的 backbone 权重。
"""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from core.h5_reader import H5Reader
from core.target_ssl_dataset import TargetSSLPairDataset
from models.backbones import BACKBONE_NAMES
from models.self_supervised import SimSiamPretrainModel, negative_cosine_similarity
from training.base_trainer import BaseTrainer, EarlyStopping
from utils.augmentation import (
    build_fixmatch_strong_signal_augmentation,
    build_fixmatch_weak_signal_augmentation,
)
from utils.checkpoint import CheckpointManager

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TargetSSLTrainer(BaseTrainer):
    """目标域自监督预适配训练器。"""

    def _get_processor_kwargs(self) -> Dict:
        signal_cfg = self.config.get('signal', {})
        return {
            'resize_method': signal_cfg.get('resize_method', 'block_max'),
            'normalize_method': signal_cfg.get('normalize_method', 'zscore'),
            'spectrum_type': signal_cfg.get('spectrum_type', 'amplitude'),
        }

    def _build_view_a_transform(self, config: Dict):
        return build_fixmatch_weak_signal_augmentation(config)

    def _build_view_b_transform(self, config: Dict):
        return build_fixmatch_strong_signal_augmentation(config)

    def collect_target_real_files(self, data_root: str) -> List[Path]:
        reader = H5Reader(data_root)
        labeled = reader.collect_files(subset='train', source='real', labeled=True)
        unlabeled = reader.collect_files(subset='train', source='real', labeled=False)
        return list(labeled) + list(unlabeled)

    def split_train_val(
        self,
        file_paths: Sequence[Path],
        val_ratio: float,
        seed: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        if not (0.0 < val_ratio < 1.0):
            raise ValueError(f'val_ratio 必须在 (0,1) 内，当前为 {val_ratio}')
        rng = np.random.default_rng(seed)
        indices = np.arange(len(file_paths), dtype=np.int64)
        perm = rng.permutation(indices)
        n_val = max(1, int(round(len(indices) * val_ratio)))
        val_idx = np.array(sorted(perm[:n_val].tolist()), dtype=np.int64)
        train_idx = np.array(sorted(perm[n_val:].tolist()), dtype=np.int64)
        logger.info(
            f'目标域 SSL 划分完成: train={len(train_idx)} | val={len(val_idx)} | val_ratio={val_ratio}'
        )
        return train_idx, val_idx

    def select_random_indices(
        self,
        total_size: int,
        max_samples: Optional[int],
        seed: int,
    ) -> np.ndarray:
        indices = np.arange(total_size, dtype=np.int64)
        if max_samples is None or max_samples >= total_size:
            return indices
        rng = np.random.default_rng(seed)
        chosen = rng.choice(indices, size=max_samples, replace=False)
        return np.array(sorted(chosen.tolist()), dtype=np.int64)

    def build_dataset(self, data_root: str, file_paths: Sequence[Path]) -> TargetSSLPairDataset:
        ssl_cfg = self.config.get('target_ssl', {})
        view_a_cfg = ssl_cfg.get('view_a', {})
        view_b_cfg = ssl_cfg.get('view_b', {})
        return TargetSSLPairDataset(
            data_root=data_root,
            file_paths=file_paths,
            view_a_transform=self._build_view_a_transform(view_a_cfg),
            view_b_transform=self._build_view_b_transform(view_b_cfg),
            to_rgb=self.config.get('signal', {}).get('to_rgb', True),
            processor_kwargs=self._get_processor_kwargs(),
            cache_limit=int(ssl_cfg.get('cache_limit', 512)),
            preload_raw=bool(ssl_cfg.get('preload_raw', True)),
        )

    def build_loader(
        self,
        dataset: TargetSSLPairDataset,
        indices: np.ndarray,
        shuffle: bool,
        seed_offset: int,
        drop_last: bool = False,
    ) -> DataLoader:
        batch_size = int(self.config.get('training', {}).get('batch_size', 32))
        num_workers = int(self.config.get('training', {}).get('num_workers', 4))
        pin_memory = bool(self.config.get('training', {}).get('pin_memory', True))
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
            **self._get_dataloader_runtime_kwargs(seed_offset=seed_offset),
        )

    def _save_epoch_history(self, rows: List[Dict]) -> None:
        if not rows:
            return
        csv_path = self.log_dir / 'target_ssl_epoch_stats.csv'
        json_path = self.log_dir / 'target_ssl_epoch_stats.json'
        with open(csv_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        with open(json_path, 'w') as f:
            json.dump(rows, f, indent=2)

    def _save_backbone_checkpoint(
        self,
        backbone_model,
        epoch: int,
        tag: str,
        train_loss: float,
        val_loss: float,
    ) -> Path:
        path = self.ckpt_dir / f'{tag}.pth'
        payload = {
            'epoch': int(epoch),
            'model_state_dict': backbone_model.state_dict(),
            'train_ssl_loss': float(train_loss),
            'val_ssl_loss': float(val_loss),
            'config': self.config,
        }
        torch.save(payload, path)
        logger.info(f'Target SSL backbone checkpoint 已保存: {path}')
        return path

    def fit_target_ssl(
        self,
        model: SimSiamPretrainModel,
        train_loader: DataLoader,
        val_loader: DataLoader,
        num_epochs: int,
    ) -> Dict:
        model = model.to(self.device)
        optimizer = self.build_optimizer(model)
        scheduler = self.build_scheduler(optimizer, num_epochs)
        clip_norm = float(self.config.get('training', {}).get('gradient_clip_norm', 1.0))

        early_cfg = self.config.get('training', {}).get('early_stopping', {})
        early_stopping = None
        if early_cfg.get('enabled', True):
            early_stopping = EarlyStopping(
                patience=int(early_cfg.get('patience', 10)),
                mode='min',
            )

        history_rows: List[Dict] = []
        best_backbone_path: Optional[Path] = None
        last_train_loss = None
        last_val_loss = None

        for epoch in range(1, num_epochs + 1):
            model.train()
            train_loss_sum = 0.0
            train_batches = 0

            for batch in train_loader:
                view_a = batch['view_a'].to(self.device, non_blocking=True)
                view_b = batch['view_b'].to(self.device, non_blocking=True)

                optimizer.zero_grad()
                with torch.amp.autocast('cuda', enabled=self.use_amp):
                    z1, p1 = model(view_a)
                    z2, p2 = model(view_b)
                    loss = 0.5 * negative_cosine_similarity(p1, z2) + 0.5 * negative_cosine_similarity(p2, z1)

                self.scaler.scale(loss).backward()
                self.scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
                self.scaler.step(optimizer)
                self.scaler.update()

                train_loss_sum += float(loss.item())
                train_batches += 1

            model.eval()
            val_loss_sum = 0.0
            val_batches = 0
            with torch.no_grad():
                for batch in val_loader:
                    view_a = batch['view_a'].to(self.device, non_blocking=True)
                    view_b = batch['view_b'].to(self.device, non_blocking=True)
                    with torch.amp.autocast('cuda', enabled=self.use_amp):
                        z1, p1 = model(view_a)
                        z2, p2 = model(view_b)
                        loss = 0.5 * negative_cosine_similarity(p1, z2) + 0.5 * negative_cosine_similarity(p2, z1)
                    val_loss_sum += float(loss.item())
                    val_batches += 1

            train_loss = train_loss_sum / max(train_batches, 1)
            val_loss = val_loss_sum / max(val_batches, 1)
            last_train_loss = train_loss
            last_val_loss = val_loss
            current_lr = optimizer.param_groups[0]['lr']
            scheduler.step()

            row = {
                'epoch': epoch,
                'lr': current_lr,
                'train_ssl_loss': train_loss,
                'val_ssl_loss': val_loss,
            }
            history_rows.append(row)
            self.training_logger.log_epoch(
                epoch=epoch,
                lr=current_lr,
                train_loss=train_loss,
                train_acc=0.0,
                val_loss=val_loss,
                val_acc=0.0,
                val_f1=-val_loss,
            )

            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                best_backbone_path = self._save_backbone_checkpoint(
                    model.backbone,
                    epoch=epoch,
                    tag='best_backbone',
                    train_loss=train_loss,
                    val_loss=val_loss,
                )

            self.save_checkpoint(
                model,
                optimizer,
                scheduler,
                epoch,
                val_loss,
                -val_loss,
                {'train_ssl_loss': train_loss, 'val_ssl_loss': val_loss},
                'last',
                0,
            )

            if early_stopping is not None and early_stopping.step(val_loss):
                logger.info(f'Target SSL 早停触发于 epoch {epoch}')
                break

        if best_backbone_path is None:
            best_backbone_path = self._save_backbone_checkpoint(
                model.backbone,
                epoch=num_epochs,
                tag='best_backbone',
                train_loss=float(last_train_loss if last_train_loss is not None else 0.0),
                val_loss=float(last_val_loss if last_val_loss is not None else 0.0),
            )

        self.training_logger.save_json()
        self.training_logger.plot_learning_curves()
        self._save_epoch_history(history_rows)

        last_backbone_path = self._save_backbone_checkpoint(
            model.backbone,
            epoch=len(history_rows),
            tag='last_backbone',
            train_loss=float(last_train_loss if last_train_loss is not None else 0.0),
            val_loss=float(last_val_loss if last_val_loss is not None else 0.0),
        )
        return {
            'best_backbone_path': str(best_backbone_path),
            'last_backbone_path': str(last_backbone_path),
        }

    def save_split_manifest(
        self,
        file_paths: Sequence[Path],
        train_indices: np.ndarray,
        val_indices: np.ndarray,
        seed: int,
        val_ratio: float,
    ) -> None:
        def records(indices: np.ndarray) -> List[Dict]:
            rows = []
            for idx in indices.tolist():
                path = Path(file_paths[idx])
                rows.append({
                    'index': int(idx),
                    'file_path': str(path),
                    'file_name': path.name,
                })
            return rows

        manifest = {
            'seed': int(seed),
            'val_ratio': float(val_ratio),
            'train_samples': int(len(train_indices)),
            'val_samples': int(len(val_indices)),
            'train_records': records(train_indices),
            'val_records': records(val_indices),
        }
        with open(self.exp_dir / 'split_manifest.json', 'w') as f:
            json.dump(manifest, f, indent=2)

    def save_summary(
        self,
        train_indices: np.ndarray,
        val_indices: np.ndarray,
        seed: int,
        val_ratio: float,
        artifacts: Dict,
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
                'best_val_ssl_loss': float(self.best_val_loss),
            },
            'artifacts': artifacts,
        }
        with open(self.exp_dir / 'summary.json', 'w') as f:
            json.dump(summary, f, indent=2)

    def run(
        self,
        data_root: str,
        num_epochs: int = 40,
        backbone: str = 'resnet50',
        val_ratio: float = 0.1,
        seed: int = 42,
        init_checkpoint: Optional[str] = None,
        max_labeled_samples: Optional[int] = None,
        max_unlabeled_samples: Optional[int] = None,
    ) -> Dict:
        if backbone not in BACKBONE_NAMES:
            raise ValueError(f'未知骨干网络: {backbone}')

        self.configure_reproducibility(seed)

        logger.info(
            f'Target SSL 启动 | backbone={backbone} | seed={seed} | val_ratio={val_ratio}'
        )
        init_checkpoint = init_checkpoint or self.config.get('model', {}).get('init_checkpoint')

        all_files = self.collect_target_real_files(data_root)
        reader = H5Reader(data_root)
        labeled_files = reader.collect_files(subset='train', source='real', labeled=True)
        unlabeled_files = reader.collect_files(subset='train', source='real', labeled=False)
        if max_labeled_samples is not None:
            labeled_idx = self.select_random_indices(len(labeled_files), max_labeled_samples, seed + 1)
            labeled_files = [labeled_files[i] for i in labeled_idx.tolist()]
        if max_unlabeled_samples is not None:
            unlabeled_idx = self.select_random_indices(len(unlabeled_files), max_unlabeled_samples, seed + 2)
            unlabeled_files = [unlabeled_files[i] for i in unlabeled_idx.tolist()]
        all_files = labeled_files + unlabeled_files

        dataset = self.build_dataset(data_root, all_files)
        train_indices, val_indices = self.split_train_val(all_files, val_ratio=val_ratio, seed=seed)
        self.save_split_manifest(all_files, train_indices, val_indices, seed=seed, val_ratio=val_ratio)

        train_loader = self.build_loader(dataset, train_indices, shuffle=True, seed_offset=601, drop_last=True)
        val_loader = self.build_loader(dataset, val_indices, shuffle=False, seed_offset=602, drop_last=False)

        model = SimSiamPretrainModel(
            backbone_name=backbone,
            num_classes=self.config.get('model', {}).get('num_classes', 4),
            pretrained=False,
            projection_dim=int(self.config.get('target_ssl', {}).get('projection_dim', 512)),
            prediction_dim=int(self.config.get('target_ssl', {}).get('prediction_dim', 128)),
        )

        if init_checkpoint:
            manager = CheckpointManager(str(self.ckpt_dir))
            manager.load_weights_only(model.backbone, init_checkpoint)
            logger.info(f'已加载 Source 初始化权重到 Target SSL backbone: {init_checkpoint}')

        artifacts = self.fit_target_ssl(model, train_loader, val_loader, num_epochs=num_epochs)
        self.save_summary(train_indices, val_indices, seed=seed, val_ratio=val_ratio, artifacts=artifacts)
        logger.info(f'Target SSL 完成，结果已保存到: {self.exp_dir}')
        return {
            'train_indices': train_indices,
            'val_indices': val_indices,
            'best_backbone_path': artifacts['best_backbone_path'],
        }
