#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
基础训练器

提供通用训练循环：
    - AdamW 优化器 + CosineAnnealingLR 调度器
    - 混合精度训练（torch.amp）
    - 梯度裁剪
    - 早停（Early Stopping）
    - Checkpoint 保存（best_f1 / best_loss / last）
    - 训练日志记录
"""

import logging
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Optional

import csv as csv_module

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from utils.logger import TrainingLogger
from utils.metrics import compute_grouped_metrics, compute_metrics, plot_confusion_matrix, plot_roc_curves
from utils.metrics import save_metrics_json, save_classification_report

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class EarlyStopping:
    """早停器，支持按损失或指标监控。"""

    def __init__(self, patience: int = 15, min_delta: float = 1e-4, mode: str = 'min'):
        if mode not in {"min", "max"}:
            raise ValueError(f"不支持的早停模式: {mode}")
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_value = float('inf') if mode == 'min' else float('-inf')
        self.should_stop = False

    def step(self, current_value: float) -> bool:
        if self.mode == 'min':
            improved = current_value < self.best_value - self.min_delta
        else:
            improved = current_value > self.best_value + self.min_delta

        if improved:
            self.best_value = current_value
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        return self.should_stop


class BaseTrainer:
    """
    通用训练器基类

    子类需要实现 train_epoch() 方法
    """

    def __init__(self, config: Dict, exp_dir: str):
        """
        Args:
            config: 训练配置字典（来自 YAML）
            exp_dir: 实验输出目录
        """
        self.config = config
        self.exp_dir = Path(exp_dir)

        # 子目录
        self.ckpt_dir = self.exp_dir / 'checkpoints'
        self.log_dir = self.exp_dir / 'logs'
        self.eval_dir = self.exp_dir / 'evaluation'
        for d in [self.ckpt_dir, self.log_dir, self.eval_dir]:
            d.mkdir(parents=True, exist_ok=True)

        # 设备
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"使用设备: {self.device}")

        # 可复现控制
        self._repro_cfg = self.config.get('training', {}).get('reproducibility', {})
        self._repro_enabled = bool(self._repro_cfg.get('enabled', False))
        self._repro_seed: Optional[int] = None

        # 日志
        self.training_logger = TrainingLogger(
            str(self.log_dir),
            experiment_name=config.get('experiment', {}).get('name', 'experiment')
        )

        # 混合精度
        amp_enabled = config.get('amp', {}).get('enabled', True)
        if self._repro_enabled and bool(self._repro_cfg.get('disable_amp', False)):
            amp_enabled = False
        self.use_amp = amp_enabled and self.device.type == 'cuda'
        self.scaler = torch.amp.GradScaler('cuda', enabled=self.use_amp)

        # 训练状态
        self.best_val_f1 = float('-inf')
        self.best_val_loss = float('inf')
        self.start_epoch = 1

        logger.info(f"BaseTrainer初始化: exp_dir={exp_dir}, amp={self.use_amp}")

    def configure_reproducibility(self, seed: int) -> None:
        """配置严格可复现模式。"""
        self._repro_seed = int(seed)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
            torch.cuda.manual_seed_all(seed)

        if self._repro_enabled:
            cudnn_cfg = torch.backends.cudnn
            cudnn_cfg.deterministic = bool(self._repro_cfg.get('cudnn_deterministic', True))
            cudnn_cfg.benchmark = bool(self._repro_cfg.get('cudnn_benchmark', False))
            if hasattr(cudnn_cfg, 'allow_tf32'):
                cudnn_cfg.allow_tf32 = bool(self._repro_cfg.get('allow_tf32', False))
            if hasattr(torch.backends, 'cuda') and hasattr(torch.backends.cuda, 'matmul'):
                torch.backends.cuda.matmul.allow_tf32 = bool(self._repro_cfg.get('allow_tf32', False))
            torch.use_deterministic_algorithms(
                bool(self._repro_cfg.get('deterministic_algorithms', True)),
                warn_only=bool(self._repro_cfg.get('warn_only', True)),
            )
            logger.info(
                '启用严格可复现模式 | '
                f'seed={seed} | '
                f'deterministic_algorithms={bool(self._repro_cfg.get("deterministic_algorithms", True))} | '
                f'cudnn_deterministic={bool(self._repro_cfg.get("cudnn_deterministic", True))} | '
                f'cudnn_benchmark={bool(self._repro_cfg.get("cudnn_benchmark", False))} | '
                f'allow_tf32={bool(self._repro_cfg.get("allow_tf32", False))} | '
                f'disable_amp={bool(self._repro_cfg.get("disable_amp", False))}'
            )

    def _make_worker_init_fn(self):
        if not self._repro_enabled:
            return None

        def seed_worker(worker_id: int):
            worker_seed = (torch.initial_seed() + worker_id) % (2 ** 32)
            random.seed(worker_seed)
            np.random.seed(worker_seed)
            torch.manual_seed(worker_seed)

        return seed_worker

    def _make_dataloader_generator(self, seed_offset: int = 0):
        if not self._repro_enabled:
            return None
        if self._repro_seed is None:
            raise RuntimeError('可复现模式已启用，但尚未配置随机种子')
        generator = torch.Generator()
        generator.manual_seed(int(self._repro_seed + seed_offset))
        return generator

    def _get_dataloader_runtime_kwargs(self, seed_offset: int = 0) -> Dict[str, Any]:
        kwargs: Dict[str, Any] = {}
        if self._repro_enabled:
            kwargs['worker_init_fn'] = self._make_worker_init_fn()
            kwargs['generator'] = self._make_dataloader_generator(seed_offset)
        return kwargs

    def _get_dataloader_worker_kwargs(self, num_workers: int) -> Dict[str, Any]:
        """Return DataLoader kwargs that are only valid when worker processes exist."""
        if num_workers <= 0:
            return {}

        loader_cfg = self.config.get('training', {}).get('dataloader', {})
        prefetch_factor = loader_cfg.get('prefetch_factor')
        kwargs: Dict[str, Any] = {}
        if prefetch_factor is not None:
            kwargs['prefetch_factor'] = int(prefetch_factor)
        return kwargs

    def build_optimizer(self, model: nn.Module) -> torch.optim.Optimizer:
        """构建 AdamW 优化器"""
        opt_cfg = self.config.get('training', {}).get('optimizer', {})
        lr = self.config.get('training', {}).get('lr', 1e-4)
        wd = opt_cfg.get('weight_decay', 1e-4)
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

    def build_scheduler(self, optimizer: torch.optim.Optimizer,
                       num_epochs: int) -> torch.optim.lr_scheduler.CosineAnnealingLR:
        """构建 CosineAnnealingLR 调度器"""
        sch_cfg = self.config.get('training', {}).get('scheduler', {})
        eta_min = sch_cfg.get('eta_min', 1e-6)
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=num_epochs, eta_min=eta_min
        )

    def save_checkpoint(self, model: nn.Module,
                       optimizer: torch.optim.Optimizer,
                       scheduler,
                       epoch: int,
                       val_loss: float,
                       val_f1: float,
                       metrics: Dict,
                       tag: str,
                       fold_idx: int = 0):
        """保存 checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
            'loss': val_loss,
            'metrics': metrics,
            'best_val_f1': self.best_val_f1,
            'fold_idx': fold_idx,
            'class_names': self.config.get('class_names', ['Delamination', 'Void', 'Honeycomb', 'Dense']),
            'config': self.config,
        }
        path = self.ckpt_dir / f'{tag}.pth'
        torch.save(checkpoint, str(path))
        logger.info(f"Checkpoint 已保存: {path}")

    def load_checkpoint(self, model: nn.Module,
                       optimizer: torch.optim.Optimizer,
                       scheduler,
                       ckpt_path: str) -> int:
        """
        加载 checkpoint，恢复训练状态

        Returns:
            start_epoch: 恢复后的起始 epoch
        """
        checkpoint = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if scheduler and checkpoint.get('scheduler_state_dict'):
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.best_val_f1 = checkpoint.get('best_val_f1', 0.0)
        self.best_val_loss = checkpoint.get('loss', float('inf'))
        start_epoch = checkpoint['epoch'] + 1
        logger.info(f"Checkpoint 已加载: {ckpt_path}，从 epoch {start_epoch} 继续训练")
        return start_epoch

    def _expand_metadata_batch(self, metadata_batch: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        将 DataLoader 默认拼接后的元数据字典拆回逐样本记录。
        """
        if not metadata_batch:
            return []

        first_key = next(iter(metadata_batch))
        first_value = metadata_batch[first_key]
        if isinstance(first_value, torch.Tensor):
            batch_size = int(first_value.shape[0])
        else:
            batch_size = len(first_value)

        rows = []
        for i in range(batch_size):
            row = {}
            for key, value in metadata_batch.items():
                if isinstance(value, torch.Tensor):
                    item = value[i]
                    row[key] = item.item() if item.ndim == 0 else item.cpu().tolist()
                else:
                    row[key] = value[i]
            rows.append(row)
        return rows

    @torch.inference_mode()
    def evaluate(self, model: nn.Module, loader: DataLoader) -> Dict:
        """
        在数据集上评估模型

        Returns:
            result: {loss, metrics, y_true, y_pred, y_prob}
        """
        model.eval()
        from losses.classification_loss import ClassificationLoss
        loss_fn = ClassificationLoss(label_smoothing=0.0)

        total_loss = 0.0
        all_logits, all_labels = [], []
        all_metadata = []

        for batch in loader:
            metadata = None
            if isinstance(batch, (list, tuple)) and len(batch) >= 2:
                images, labels = batch[0], batch[1]
                if len(batch) >= 3:
                    metadata = batch[2]
            else:
                continue
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            with torch.amp.autocast('cuda', enabled=self.use_amp):
                logits = model(images)
                loss = loss_fn(logits, labels)

            total_loss += loss.item() * images.size(0)
            all_logits.append(logits.cpu().float())
            all_labels.append(labels.cpu())
            if metadata is not None:
                all_metadata.extend(self._expand_metadata_batch(metadata))

        all_logits = torch.cat(all_logits, dim=0)
        all_labels = torch.cat(all_labels, dim=0)
        y_prob = torch.softmax(all_logits, dim=-1).numpy()
        y_pred = all_logits.argmax(dim=-1).numpy()
        y_true = all_labels.numpy()

        avg_loss = total_loss / max(len(loader.dataset), 1)
        metrics = compute_metrics(y_true, y_pred, y_prob)

        return {
            'loss': avg_loss,
            'metrics': metrics,
            'y_true': y_true,
            'y_pred': y_pred,
            'y_prob': y_prob,
            'metadata': all_metadata,
        }

    def train_epoch(self, model: nn.Module, loader: DataLoader,
                   optimizer, loss_fn) -> Dict:
        """
        单个 epoch 训练（子类可重写）

        Returns:
            {'loss': float, 'acc': float}
        """
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        clip_norm = self.config.get('training', {}).get('gradient_clip_norm', 1.0)

        for batch in loader:
            if isinstance(batch, (list, tuple)) and len(batch) == 2:
                images, labels = batch
            else:
                continue

            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            optimizer.zero_grad()
            with torch.amp.autocast('cuda', enabled=self.use_amp):
                logits = model(images)
                loss = loss_fn(logits, labels)

            self.scaler.scale(loss).backward()
            self.scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
            self.scaler.step(optimizer)
            self.scaler.update()

            total_loss += loss.item() * images.size(0)
            preds = logits.argmax(dim=-1)
            correct += (preds == labels).sum().item()
            total += images.size(0)

        return {
            'loss': total_loss / max(total, 1),
            'acc': correct / max(total, 1),
        }

    def fit(self, model: nn.Module,
            train_loader: DataLoader,
            val_loader: DataLoader,
            num_epochs: int,
            fold_idx: int = 0,
            resume_from: Optional[str] = None):
        """
        完整训练流程

        Args:
            model: 待训练模型
            train_loader: 训练数据加载器
            val_loader: 验证数据加载器
            num_epochs: 最大训练轮次
            fold_idx: fold 索引（用于 checkpoint 命名）
            resume_from: 断点续训的 checkpoint 路径
        """
        from losses.classification_loss import ClassificationLoss

        model = model.to(self.device)
        optimizer = self.build_optimizer(model)
        scheduler = self.build_scheduler(optimizer, num_epochs)
        loss_fn = ClassificationLoss(
            label_smoothing=self.config.get('training', {}).get('label_smoothing', 0.1)
        )

        early_stopping_cfg = self.config.get('training', {}).get('early_stopping', {})
        patience = early_stopping_cfg.get('patience', 15)
        early_stopping_mode = early_stopping_cfg.get('mode', 'min')
        early_stopping_monitor = early_stopping_cfg.get('monitor', 'val_loss')
        early_stopping = None
        if early_stopping_cfg.get('enabled', True):
            early_stopping = EarlyStopping(
                patience=patience,
                mode=early_stopping_mode,
            )

        # 断点续训
        if resume_from and Path(resume_from).exists():
            self.start_epoch = self.load_checkpoint(model, optimizer, scheduler, resume_from)

        logger.info(f"开始训练: epochs={num_epochs}, fold={fold_idx}")

        for epoch in range(self.start_epoch, num_epochs + 1):
            # 训练
            train_result = self.train_epoch(model, train_loader, optimizer, loss_fn)

            # 验证
            val_result = self.evaluate(model, val_loader)
            val_metrics = val_result['metrics']
            val_loss = val_result['loss']
            val_acc = val_metrics['accuracy']
            val_f1 = val_metrics['macro_f1']

            # 学习率更新
            current_lr = optimizer.param_groups[0]['lr']
            scheduler.step()

            # 记录日志
            self.training_logger.log_epoch(
                epoch=epoch,
                lr=current_lr,
                train_loss=train_result['loss'],
                train_acc=train_result['acc'],
                val_loss=val_loss,
                val_acc=val_acc,
                val_f1=val_f1,
            )

            # 保存 best_f1
            if val_f1 > self.best_val_f1:
                self.best_val_f1 = val_f1
                self.save_checkpoint(model, optimizer, scheduler, epoch,
                                    val_loss, val_f1, val_metrics, 'best_f1', fold_idx)

            # 保存 best_loss
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.save_checkpoint(model, optimizer, scheduler, epoch,
                                    val_loss, val_f1, val_metrics, 'best_loss', fold_idx)

            # 保存 last
            save_freq = self.config.get('logging', {}).get('save_freq', 5)
            if epoch % save_freq == 0 or epoch == num_epochs:
                self.save_checkpoint(model, optimizer, scheduler, epoch,
                                    val_loss, val_f1, val_metrics, 'last', fold_idx)

            # 早停检查
            if early_stopping is not None:
                if early_stopping_monitor == 'val_f1':
                    monitor_value = val_f1
                else:
                    monitor_value = val_loss
                if early_stopping.step(monitor_value):
                    logger.info(
                        f"早停触发于 epoch {epoch}（monitor={early_stopping_monitor}, patience={patience}）"
                    )
                    break

        # 训练结束，保存完整日志和图表
        self.training_logger.save_json()
        self.training_logger.plot_learning_curves()
        logger.info(f"训练完成，最佳 Val F1: {self.best_val_f1:.4f}")

    def run_final_evaluation(self, model: nn.Module, test_loader: DataLoader,
                            ckpt_path: str, class_names: List = None):
        """
        加载最佳权重并在测试集上评估，保存评估结果

        Args:
            model: 模型（未加载权重）
            test_loader: 测试集加载器
            ckpt_path: 最佳 checkpoint 路径
            class_names: 类别名称
        """
        if class_names is None:
            class_names = self.config.get('class_names', ['Delamination', 'Void', 'Honeycomb', 'Dense'])

        checkpoint = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        model = model.to(self.device)

        result = self.evaluate(model, test_loader)
        metrics = result['metrics']
        y_true, y_pred, y_prob = result['y_true'], result['y_pred'], result['y_prob']
        metadata_rows = result.get('metadata', [])

        # 保存指标
        save_metrics_json(metrics, str(self.eval_dir / 'metrics.json'))
        save_classification_report(y_true, y_pred, str(self.eval_dir / 'classification_report.txt'), class_names)
        plot_confusion_matrix(y_true, y_pred, str(self.eval_dir / 'confusion_matrix.png'), class_names)
        if y_prob is not None:
            plot_roc_curves(y_true, y_prob, str(self.eval_dir / 'roc_curves.png'), class_names)

        with open(self.eval_dir / 'test_predictions.csv', 'w', newline='') as f:
            writer = csv_module.writer(f)
            header = ['true_label', 'pred_label'] + [f'prob_{c}' for c in class_names]
            if metadata_rows:
                meta_columns = [
                    'file_name',
                    'file_path',
                    'defect_type',
                    'boundary_condition',
                    'grid_row',
                    'grid_col',
                    'source_type',
                ]
                header += meta_columns
            writer.writerow(header)
            for i in range(len(y_true)):
                row = [y_true[i], y_pred[i]] + list(y_prob[i])
                if metadata_rows:
                    meta = metadata_rows[i]
                    row += [meta.get(col, '') for col in meta_columns]
                writer.writerow(row)

        if metadata_rows:
            boundary_conditions = np.array([m.get('boundary_condition', -1) for m in metadata_rows], dtype=int)
            boundary_metrics = compute_grouped_metrics(
                y_true=y_true,
                y_pred=y_pred,
                y_prob=y_prob,
                groups=boundary_conditions,
                class_names=class_names,
                group_name='boundary_condition',
            )
            save_metrics_json(boundary_metrics, str(self.eval_dir / 'boundary_metrics.json'))

        logger.info(
            f"测试集评估完成 | Accuracy={metrics['accuracy']:.4f} | "
            f"Macro-F1={metrics['macro_f1']:.4f}"
        )
        if metadata_rows:
            metrics = {
                **metrics,
                'boundary_metrics_path': str(self.eval_dir / 'boundary_metrics.json'),
            }
        return metrics
