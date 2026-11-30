#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
训练日志系统

功能:
    1. 每个 epoch 记录训练指标（CSV + JSON 双格式）
    2. 训练结束后生成学习曲线图（loss / accuracy / F1 vs epoch）
    3. 支持断点续训时的日志追加
"""

import csv
import json
import logging
import os
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TrainingLogger:
    """
    训练日志记录器

    记录格式:
        CSV: epoch, lr, train_loss, train_acc, val_loss, val_acc, val_f1
        JSON: 完整字典，包含所有 epoch 的数组
    """

    CSV_COLUMNS = ['epoch', 'lr', 'train_loss', 'train_acc', 'val_loss', 'val_acc', 'val_f1']

    def __init__(self, log_dir: str, experiment_name: str = 'experiment'):
        """
        Args:
            log_dir: 日志输出目录
            experiment_name: 实验名称（用于图表标题）
        """
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.experiment_name = experiment_name

        self.csv_path = self.log_dir / 'training_log.csv'
        self.json_path = self.log_dir / 'training_log.json'

        # 内存中的完整日志
        self.history: Dict[str, List] = {col: [] for col in self.CSV_COLUMNS}

        # 初始化 CSV（写入表头）
        if not self.csv_path.exists():
            with open(self.csv_path, 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=self.CSV_COLUMNS)
                writer.writeheader()
        else:
            # 断点续训：读取已有日志
            self._load_existing_csv()

        logger.info(f"TrainingLogger初始化: {log_dir}")

    def _load_existing_csv(self):
        """加载已有 CSV 日志（断点续训）"""
        with open(self.csv_path, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                for col in self.CSV_COLUMNS:
                    if col == 'epoch':
                        self.history[col].append(int(row[col]))
                    else:
                        self.history[col].append(float(row[col]))
        if self.history['epoch']:
            logger.info(f"加载已有日志: {len(self.history['epoch'])} 个 epoch")

    def log_epoch(self,
                  epoch: int,
                  lr: float,
                  train_loss: float,
                  train_acc: float,
                  val_loss: float,
                  val_acc: float,
                  val_f1: float):
        """
        记录单个 epoch 的训练结果

        Args:
            epoch: 当前 epoch（从1开始）
            lr: 当前学习率
            train_loss: 训练损失
            train_acc: 训练准确率
            val_loss: 验证损失
            val_acc: 验证准确率
            val_f1: 验证 Macro-F1
        """
        row = {
            'epoch': epoch,
            'lr': lr,
            'train_loss': train_loss,
            'train_acc': train_acc,
            'val_loss': val_loss,
            'val_acc': val_acc,
            'val_f1': val_f1,
        }

        # 追加到内存
        for col in self.CSV_COLUMNS:
            self.history[col].append(row[col])

        # 追加写入 CSV
        with open(self.csv_path, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=self.CSV_COLUMNS)
            writer.writerow(row)

        # 控制台输出
        logger.info(
            f"Epoch {epoch:3d} | lr={lr:.2e} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} val_f1={val_f1:.4f}"
        )

    def save_json(self):
        """保存完整日志为 JSON"""
        with open(self.json_path, 'w') as f:
            json.dump(self.history, f, indent=2)

    def plot_learning_curves(self, save_path: Optional[str] = None):
        """
        绘制学习曲线（3个子图：loss / accuracy / F1）

        Args:
            save_path: 保存路径（默认为 log_dir/learning_curves.png）
        """
        if not self.history['epoch']:
            logger.warning("无日志数据，跳过绘图")
            return

        if save_path is None:
            save_path = str(self.log_dir / 'learning_curves.png')

        epochs = self.history['epoch']
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        fig.suptitle(f'Training Curves - {self.experiment_name}', fontsize=12)

        # Loss
        axes[0].plot(epochs, self.history['train_loss'], 'b-', label='Train Loss')
        axes[0].plot(epochs, self.history['val_loss'], 'r-', label='Val Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].set_title('Loss')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # Accuracy
        axes[1].plot(epochs, self.history['train_acc'], 'b-', label='Train Acc')
        axes[1].plot(epochs, self.history['val_acc'], 'r-', label='Val Acc')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Accuracy')
        axes[1].set_title('Accuracy')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        axes[1].set_ylim([0, 1.05])

        # F1
        axes[2].plot(epochs, self.history['val_f1'], 'g-', label='Val Macro-F1')
        axes[2].set_xlabel('Epoch')
        axes[2].set_ylabel('Macro-F1')
        axes[2].set_title('Macro-F1')
        axes[2].legend()
        axes[2].grid(True, alpha=0.3)
        axes[2].set_ylim([0, 1.05])

        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        logger.info(f"学习曲线已保存: {save_path}")

    def get_last_epoch(self) -> int:
        """获取最后记录的 epoch（用于断点续训）"""
        if self.history['epoch']:
            return max(self.history['epoch'])
        return 0


def test_logger():
    """测试训练日志系统"""
    import tempfile
    import shutil

    print("=" * 50)
    print("TrainingLogger 测试")
    print("=" * 50)

    tmp_dir = tempfile.mkdtemp()
    try:
        log = TrainingLogger(tmp_dir, experiment_name='test_exp')

        # 模拟10个 epoch
        for ep in range(1, 11):
            log.log_epoch(
                epoch=ep,
                lr=1e-4 * (0.9 ** ep),
                train_loss=1.5 / ep,
                train_acc=0.5 + 0.04 * ep,
                val_loss=1.6 / ep,
                val_acc=0.48 + 0.04 * ep,
                val_f1=0.45 + 0.04 * ep,
            )

        log.save_json()
        log.plot_learning_curves()

        assert (Path(tmp_dir) / 'training_log.csv').exists()
        assert (Path(tmp_dir) / 'training_log.json').exists()
        assert (Path(tmp_dir) / 'learning_curves.png').exists()
        assert log.get_last_epoch() == 10

        print("\n[OK] TrainingLogger 测试通过")
    finally:
        shutil.rmtree(tmp_dir)


if __name__ == '__main__':
    test_logger()
