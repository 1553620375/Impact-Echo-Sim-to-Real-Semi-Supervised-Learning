#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Mean Teacher 训练器。

第五章第四阶段流程：
    Source-only 初始化 -> Ds + Dt^l + Dt^u + EMA teacher 联合训练 -> Dt^test 评估
"""

import csv
import json
import logging
from itertools import cycle
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from losses.classification_loss import ClassificationLoss, ConsistencyLoss, PseudoLabelLoss
from models.backbones import BACKBONE_NAMES, Classifier, MeanTeacherModel
from training.base_trainer import EarlyStopping
from training.fixmatch_trainer import FixMatchTrainer
from utils.checkpoint import CheckpointManager

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MeanTeacherTrainer(FixMatchTrainer):
    """Mean Teacher 训练器。"""

    def _get_fixmatch_data_cfg(self) -> Dict:
        data_cfg = self.config.get('data', {})
        return data_cfg.get('mean_teacher', data_cfg.get('fixmatch', {}))

    def _compute_warmup_weight(self, epoch: int, key: str, default: float) -> float:
        semi_cfg = self.config.get('semi_supervised', {})
        max_weight = float(semi_cfg.get(key, default))
        warmup_epochs = int(semi_cfg.get('warmup_epochs', 10))
        if warmup_epochs <= 1:
            return max_weight
        progress = min(max((epoch - 1) / float(warmup_epochs - 1), 0.0), 1.0)
        return max_weight * progress

    def _save_epoch_history(self, rows: List[Dict]) -> None:
        if not rows:
            return
        csv_path = self.log_dir / 'mean_teacher_epoch_stats.csv'
        json_path = self.log_dir / 'mean_teacher_epoch_stats.json'
        fieldnames = [
            'epoch',
            'lambda_c',
            'lambda_p',
            'train_loss',
            'supervised_acc',
            'source_loss',
            'target_labeled_loss',
            'consistency_loss',
            'pseudo_loss',
            'pseudo_keep_rate',
            'pseudo_selected',
            'pseudo_total',
        ]
        with open(csv_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        with open(json_path, 'w') as f:
            json.dump(rows, f, indent=2)

    def save_checkpoint(self,
                        model: MeanTeacherModel,
                        optimizer: torch.optim.Optimizer,
                        scheduler,
                        epoch: int,
                        val_loss: float,
                        val_f1: float,
                        metrics: Dict,
                        tag: str,
                        fold_idx: int = 0):
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.teacher.state_dict(),
            'student_state_dict': model.student.state_dict(),
            'teacher_state_dict': model.teacher.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
            'loss': val_loss,
            'metrics': metrics,
            'best_val_f1': self.best_val_f1,
            'fold_idx': fold_idx,
            'class_names': self.config.get('class_names', ['Delamination', 'Void', 'Honeycomb', 'Dense']),
            'config': self.config,
            'eval_model': 'teacher',
        }
        path = self.ckpt_dir / f'{tag}.pth'
        torch.save(checkpoint, str(path))
        logger.info(f'Checkpoint 已保存: {path}')

    def load_init_checkpoint(self, model: MeanTeacherModel, init_checkpoint: Optional[str]) -> None:
        ckpt_path = self.validate_init_checkpoint(init_checkpoint)
        if ckpt_path is None:
            return
        manager = CheckpointManager(str(self.ckpt_dir))
        manager.load_weights_only(model.student, ckpt_path)
        model.teacher.load_state_dict(model.student.state_dict())
        logger.info(f'已加载 Source-only 初始化权重，并同步到 teacher: {ckpt_path}')

    def fit_mean_teacher(self,
                         model: MeanTeacherModel,
                         source_loader: DataLoader,
                         target_labeled_loader: DataLoader,
                         unlabeled_loader: DataLoader,
                         val_loader: DataLoader,
                         num_epochs: int) -> None:
        model = model.to(self.device)
        optimizer = self.build_optimizer(model.student)
        scheduler = self.build_scheduler(optimizer, num_epochs)
        clip_norm = self.config.get('training', {}).get('gradient_clip_norm', 1.0)
        label_smoothing = self.config.get('training', {}).get('label_smoothing', 0.0)
        semi_cfg = self.config.get('semi_supervised', {})

        supervised_loss_fn = ClassificationLoss(label_smoothing=label_smoothing)
        consistency_loss_fn = ConsistencyLoss(
            temperature=float(semi_cfg.get('consistency_temperature', 1.0))
        )
        pseudo_loss_fn = PseudoLabelLoss(
            confidence_threshold=float(semi_cfg.get('confidence_threshold', 0.95))
        )

        early_cfg = self.config.get('training', {}).get('early_stopping', {})
        early_stopping = None
        if early_cfg.get('enabled', True):
            early_stopping = EarlyStopping(
                patience=int(early_cfg.get('patience', 10)),
                mode=early_cfg.get('mode', 'max'),
            )
        monitor = early_cfg.get('monitor', 'val_f1')
        lambda_t = float(semi_cfg.get('lambda_t', 1.1))
        ema_decay = float(semi_cfg.get('ema_decay', 0.999))
        history_rows: List[Dict] = []

        if len(source_loader) == 0 or len(target_labeled_loader) == 0 or len(unlabeled_loader) == 0:
            raise ValueError('Mean Teacher 训练加载器为空，无法开始训练')

        logger.info(f'开始 Mean Teacher 训练: epochs={num_epochs}')
        logger.info(
            f'Mean Teacher loader步数 | source={len(source_loader)} | '
            f'target_labeled={len(target_labeled_loader)} | unlabeled={len(unlabeled_loader)}'
        )

        for epoch in range(self.start_epoch, num_epochs + 1):
            model.train()
            model.teacher.eval()
            lambda_c = self._compute_warmup_weight(epoch, 'lambda_c', 0.5)
            lambda_p = self._compute_warmup_weight(epoch, 'lambda_p', 0.5)

            source_iter = cycle(source_loader)
            target_iter = cycle(target_labeled_loader)
            unlabeled_iter = cycle(unlabeled_loader)
            n_steps = self._compute_steps_per_epoch(
                source_loader=source_loader,
                target_labeled_loader=target_labeled_loader,
                unlabeled_loader=unlabeled_loader,
            )

            total_loss_sum = 0.0
            source_loss_sum = 0.0
            target_loss_sum = 0.0
            consistency_loss_sum = 0.0
            pseudo_loss_sum = 0.0
            pseudo_keep_sum = 0.0
            pseudo_selected_sum = 0.0
            pseudo_total_sum = 0.0
            supervised_correct = 0
            supervised_total = 0

            for _ in range(n_steps):
                source_images, source_labels = next(source_iter)
                target_images, target_labels = next(target_iter)
                unlabeled_batch = next(unlabeled_iter)

                source_images = source_images.to(self.device, non_blocking=True)
                source_labels = source_labels.to(self.device, non_blocking=True)
                target_images = target_images.to(self.device, non_blocking=True)
                target_labels = target_labels.to(self.device, non_blocking=True)
                unlabeled_weak = unlabeled_batch['weak'].to(self.device, non_blocking=True)
                unlabeled_strong = unlabeled_batch['strong'].to(self.device, non_blocking=True)

                optimizer.zero_grad()

                with torch.amp.autocast('cuda', enabled=self.use_amp):
                    source_logits = model.student(source_images)
                    target_logits = model.student(target_images)
                    strong_logits = model.student(unlabeled_strong)
                    loss_s = supervised_loss_fn(source_logits, source_labels)
                    loss_t = supervised_loss_fn(target_logits, target_labels)

                with torch.no_grad():
                    with torch.amp.autocast('cuda', enabled=self.use_amp):
                        teacher_logits = model.teacher(unlabeled_weak)

                with torch.amp.autocast('cuda', enabled=self.use_amp):
                    loss_cons = consistency_loss_fn(teacher_logits.detach(), strong_logits)
                    loss_pl, mask, _ = pseudo_loss_fn(teacher_logits.detach(), strong_logits)
                    total_loss = loss_s + lambda_t * loss_t + lambda_c * loss_cons + lambda_p * loss_pl

                self.scaler.scale(total_loss).backward()
                self.scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.student.parameters(), clip_norm)
                self.scaler.step(optimizer)
                self.scaler.update()
                model.update_teacher(alpha=ema_decay)

                total_loss_sum += float(total_loss.item())
                source_loss_sum += float(loss_s.item())
                target_loss_sum += float(loss_t.item())
                consistency_loss_sum += float(loss_cons.item())
                pseudo_loss_sum += float(loss_pl.item())
                pseudo_keep_sum += float(mask.mean().item())
                pseudo_selected_sum += float(mask.sum().item())
                pseudo_total_sum += float(mask.numel())

                source_preds = source_logits.argmax(dim=-1)
                target_preds = target_logits.argmax(dim=-1)
                supervised_correct += int((source_preds == source_labels).sum().item())
                supervised_correct += int((target_preds == target_labels).sum().item())
                supervised_total += int(source_labels.numel() + target_labels.numel())

            val_result = self.evaluate(model.teacher, val_loader)
            val_loss = float(val_result['loss'])
            val_metrics = val_result['metrics']
            val_acc = float(val_metrics['accuracy'])
            val_f1 = float(val_metrics['macro_f1'])
            current_lr = optimizer.param_groups[0]['lr']
            scheduler.step()

            train_loss = total_loss_sum / max(n_steps, 1)
            supervised_acc = supervised_correct / max(supervised_total, 1)
            row = {
                'epoch': epoch,
                'lambda_c': lambda_c,
                'lambda_p': lambda_p,
                'train_loss': train_loss,
                'supervised_acc': supervised_acc,
                'source_loss': source_loss_sum / max(n_steps, 1),
                'target_labeled_loss': target_loss_sum / max(n_steps, 1),
                'consistency_loss': consistency_loss_sum / max(n_steps, 1),
                'pseudo_loss': pseudo_loss_sum / max(n_steps, 1),
                'pseudo_keep_rate': pseudo_keep_sum / max(n_steps, 1),
                'pseudo_selected': pseudo_selected_sum / max(n_steps, 1),
                'pseudo_total': pseudo_total_sum / max(n_steps, 1),
            }
            history_rows.append(row)

            self.training_logger.log_epoch(
                epoch=epoch,
                lr=current_lr,
                train_loss=train_loss,
                train_acc=supervised_acc,
                val_loss=val_loss,
                val_acc=val_acc,
                val_f1=val_f1,
            )

            if val_f1 > self.best_val_f1:
                self.best_val_f1 = val_f1
                self.save_checkpoint(model, optimizer, scheduler, epoch, val_loss, val_f1, val_metrics, 'best_f1', 0)

            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.save_checkpoint(model, optimizer, scheduler, epoch, val_loss, val_f1, val_metrics, 'best_loss', 0)

            save_freq = self.config.get('logging', {}).get('save_freq', 5)
            if epoch % save_freq == 0 or epoch == num_epochs:
                self.save_checkpoint(model, optimizer, scheduler, epoch, val_loss, val_f1, val_metrics, 'last', 0)

            if early_stopping is not None:
                monitor_value = val_f1 if monitor == 'val_f1' else val_loss
                if early_stopping.step(monitor_value):
                    logger.info(f'Mean Teacher 早停触发于 epoch {epoch}')
                    break

        self.training_logger.save_json()
        self.training_logger.plot_learning_curves()
        self._save_epoch_history(history_rows)
        logger.info(f'Mean Teacher 训练完成，最佳 Teacher Val F1: {self.best_val_f1:.4f}')

    def save_summary(self,
                     train_indices: np.ndarray,
                     val_indices: np.ndarray,
                     unlabeled_count: int,
                     test_metrics: Dict,
                     n_labeled_per_class: int,
                     split_seed: int,
                     shot_seed: int) -> None:
        semi_cfg = self.config.get('semi_supervised', {})
        summary = {
            'setup': {
                'backbone': self.config.get('model', {}).get('backbone', 'resnet50'),
                'n_labeled_per_class': int(n_labeled_per_class),
                'split_seed': int(split_seed),
                'shot_seed': int(shot_seed),
                'train_samples': int(len(train_indices)),
                'val_samples': int(len(val_indices)),
                'unlabeled_samples': int(unlabeled_count),
                'evaluation_model': 'teacher',
            },
            'mean_teacher': {
                'lambda_t': float(semi_cfg.get('lambda_t', 1.1)),
                'lambda_c': float(semi_cfg.get('lambda_c', 0.5)),
                'lambda_p': float(semi_cfg.get('lambda_p', 0.5)),
                'warmup_epochs': int(semi_cfg.get('warmup_epochs', 10)),
                'confidence_threshold': float(semi_cfg.get('confidence_threshold', 0.95)),
                'ema_decay': float(semi_cfg.get('ema_decay', 0.999)),
                'consistency_temperature': float(semi_cfg.get('consistency_temperature', 1.0)),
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

    def run(self,
            data_root: str,
            num_epochs: int = 40,
            backbone: str = 'resnet50',
            n_labeled_per_class: int = 10,
            val_samples_per_class: int = 6,
            split_seed: int = 42,
            seed: int = 42,
            init_checkpoint: Optional[str] = None,
            max_test_samples_per_class: Optional[int] = None,
            max_source_samples_per_class: Optional[int] = None,
            max_unlabeled_samples: Optional[int] = None) -> Dict:
        if backbone not in BACKBONE_NAMES:
            raise ValueError(f'未知骨干网络: {backbone}')

        torch.manual_seed(seed)
        np.random.seed(seed)

        logger.info(
            f'Mean Teacher 启动 | backbone={backbone} | seed={seed} | '
            f'K={n_labeled_per_class} | split_seed={split_seed}'
        )
        logger.info(f'图像处理参数: {self._get_processor_kwargs()}')
        init_checkpoint = self.validate_init_checkpoint(
            init_checkpoint or self.config.get('model', {}).get('init_checkpoint')
        )

        source_dataset = self.build_source_train_dataset(data_root)
        train_dataset = self.build_target_labeled_train_dataset(data_root)
        unlabeled_dataset = self.build_unlabeled_train_dataset(data_root)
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

        source_labels = self.collect_labels(source_dataset)
        source_indices = self.select_balanced_indices(source_labels, max_source_samples_per_class, seed)
        unlabeled_indices = self.select_random_indices(len(unlabeled_dataset), max_unlabeled_samples, seed)

        test_labels = self.collect_labels(test_dataset)
        base_test_indices = self.select_balanced_indices(test_labels, max_test_samples_per_class, seed)
        if len(base_test_indices) == len(test_dataset):
            base_test_indices = None

        cache_files = [val_dataset.files[i] for i in sorted(set(train_indices.tolist() + val_indices.tolist()))]
        if base_test_indices is None:
            test_cache_files = list(test_dataset.files)
        else:
            test_cache_files = [test_dataset.files[i] for i in base_test_indices.tolist()]
        self.prepare_image_cache(data_root, cache_files, description='mean_teacher_train_val_active_set')
        self.prepare_image_cache(data_root, test_cache_files, description='real_test_eval_set')

        self.save_split_manifest(
            dataset=val_dataset,
            labels=labels,
            train_indices=train_indices,
            val_indices=val_indices,
            split_seed=split_seed,
            shot_seed=seed,
            n_labeled_per_class=n_labeled_per_class,
            unlabeled_dataset=unlabeled_dataset,
        )

        training_cfg = self.config.get('training', {})
        source_loader = self.build_generic_loader(
            source_dataset,
            batch_size=int(training_cfg.get('batch_size_source', 16)),
            shuffle=True,
            indices=source_indices,
            drop_last=False,
        )
        target_labeled_loader = self.build_generic_loader(
            train_dataset,
            batch_size=int(training_cfg.get('batch_size_labeled', 8)),
            shuffle=True,
            indices=train_indices,
            drop_last=False,
        )
        unlabeled_loader = self.build_generic_loader(
            unlabeled_dataset,
            batch_size=int(training_cfg.get('batch_size_unlabeled', 24)),
            shuffle=True,
            indices=unlabeled_indices,
            drop_last=False,
        )
        val_loader = self.build_loader(val_dataset, val_indices, shuffle=False, drop_last=False)
        test_loader = self.build_test_loader(test_dataset, indices=base_test_indices)

        model = MeanTeacherModel(
            backbone_name=backbone,
            num_classes=self.config.get('model', {}).get('num_classes', 4),
            pretrained=(
                False if init_checkpoint is not None
                else self.config.get('model', {}).get('pretrained', True)
            ),
        )
        self.load_init_checkpoint(model, init_checkpoint)
        n_params = sum(p.numel() for p in model.student.parameters()) / 1e6
        logger.info(f'学生模型参数量: {n_params:.1f}M')

        self.fit_mean_teacher(
            model=model,
            source_loader=source_loader,
            target_labeled_loader=target_labeled_loader,
            unlabeled_loader=unlabeled_loader,
            val_loader=val_loader,
            num_epochs=num_epochs,
        )

        best_ckpt = self.ckpt_dir / 'best_f1.pth'
        eval_model = Classifier(
            backbone_name=backbone,
            num_classes=self.config.get('model', {}).get('num_classes', 4),
            pretrained=False,
        )
        test_metrics = self.run_final_evaluation(
            model=eval_model,
            test_loader=test_loader,
            ckpt_path=str(best_ckpt),
            class_names=self.config.get('class_names'),
        )

        self.save_summary(
            train_indices=train_indices,
            val_indices=val_indices,
            unlabeled_count=len(unlabeled_dataset) if unlabeled_indices is None else len(unlabeled_indices),
            test_metrics=test_metrics,
            n_labeled_per_class=n_labeled_per_class,
            split_seed=split_seed,
            shot_seed=seed,
        )
        logger.info(f'Mean Teacher 完成，结果已保存到: {self.exp_dir}')

        return {
            'train_indices': train_indices,
            'val_indices': val_indices,
            'source_indices': source_indices,
            'unlabeled_indices': unlabeled_indices,
            'test_metrics': test_metrics,
        }
