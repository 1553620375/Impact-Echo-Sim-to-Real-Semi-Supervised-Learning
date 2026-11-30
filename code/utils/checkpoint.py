#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Checkpoint管理工具

功能:
    1. 加载checkpoint并恢复训练状态
    2. 保存checkpoint
    3. 整合现有权重文件到项目目录

学术说明:
    继续训练需要恢复: 模型参数、优化器状态、学习率调度器、训练轮次
"""

import torch
import shutil
from pathlib import Path
from typing import Dict, Optional, Tuple
import logging

logger = logging.getLogger(__name__)


class CheckpointManager:
    """
    Checkpoint管理器

    负责加载和保存训练checkpoint，支持从已有权重继续训练
    """

    def __init__(self, checkpoint_dir: str):
        """
        Args:
            checkpoint_dir: checkpoint保存目录
        """
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"CheckpointManager初始化: {checkpoint_dir}")

    def save_checkpoint(self,
                       model: torch.nn.Module,
                       optimizer: torch.optim.Optimizer,
                       scheduler: Optional,
                       epoch: int,
                       loss: float,
                       metrics: Dict,
                       tag: str = "checkpoint",
                       config: Optional[Dict] = None) -> Path:
        """
        保存checkpoint

        Args:
            model: 模型
            optimizer: 优化器
            scheduler: 学习率调度器
            epoch: 当前轮次
            loss: 损失值
            metrics: 评估指标字典
            tag: 保存标签（文件名前缀）
            config: 配置信息

        Returns:
            保存路径
        """
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'loss': loss,
            'metrics': metrics,
        }

        # 保存scheduler状态
        if scheduler is not None:
            checkpoint['scheduler_state_dict'] = scheduler.state_dict()

        # 保存配置
        if config is not None:
            checkpoint['config'] = config

        # 保存到文件
        filename = f"{tag}_epoch_{epoch}.pth"
        if tag == "best":
            filename = f"{tag}.pth"

        save_path = self.checkpoint_dir / filename
        torch.save(checkpoint, save_path)

        logger.info(f"Checkpoint已保存: {save_path}")
        return save_path

    def load_checkpoint(self,
                       model: torch.nn.Module,
                       optimizer: Optional[torch.optim.Optimizer] = None,
                       scheduler: Optional = None,
                       checkpoint_path: Optional[str] = None,
                       tag: Optional[str] = None) -> Tuple[int, Dict]:
        """
        加载checkpoint并恢复训练状态

        Args:
            model: 模型（将被更新）
            optimizer: 优化器（将被更新）
            scheduler: 学习率调度器（将被更新）
            checkpoint_path: checkpoint文件路径
            tag: checkpoint标签（如果未指定路径）

        Returns:
            start_epoch: 开始训练的轮次
            metrics: checkpoint中的指标
        """
        # 确定checkpoint路径
        if checkpoint_path is None:
            if tag is None:
                raise ValueError("必须指定checkpoint_path或tag")
            checkpoint_path = self.checkpoint_dir / f"{tag}.pth"
        else:
            checkpoint_path = Path(checkpoint_path)

        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint文件不存在: {checkpoint_path}")

        # 加载checkpoint
        logger.info(f"加载checkpoint: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location='cpu')

        # 恢复模型参数
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
            logger.info("  模型参数已恢复")
        else:
            logger.warning("  Checkpoint中不包含model_state_dict，尝试直接加载")
            model.load_state_dict(checkpoint)

        # 恢复优化器状态
        if optimizer is not None and 'optimizer_state_dict' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            logger.info("  优化器状态已恢复")

        # 恢复scheduler状态
        if scheduler is not None and 'scheduler_state_dict' in checkpoint:
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            logger.info("  学习率调度器状态已恢复")

        # 获取训练信息
        start_epoch = checkpoint.get('epoch', 0) + 1
        metrics = checkpoint.get('metrics', {})
        config = checkpoint.get('config', {})

        logger.info(f"  从epoch {start_epoch}继续训练")
        if metrics:
            logger.info(f"  历史指标: {metrics}")

        return start_epoch, config

    def load_weights_only(self,
                          model: torch.nn.Module,
                          weights_path: str) -> Dict:
        """
        仅加载模型权重（不恢复训练状态）

        用于:
            1. 从预训练权重开始微调
            2. 从Source-only模型开始半监督训练

        Args:
            model: 模型
            weights_path: 权重文件路径

        Returns:
            checkpoint_info: checkpoint信息字典
        """
        weights_path = Path(weights_path)
        if not weights_path.exists():
            raise FileNotFoundError(f"权重文件不存在: {weights_path}")

        logger.info(f"加载权重: {weights_path}")
        checkpoint = torch.load(weights_path, map_location='cpu')

        # 提取模型状态字典
        if isinstance(checkpoint, dict):
            if 'model_state_dict' in checkpoint:
                state_dict = checkpoint['model_state_dict']
                info = {k: v for k, v in checkpoint.items() if k != 'model_state_dict'}
            else:
                state_dict = checkpoint
                info = {}
        else:
            state_dict = checkpoint
            info = {}

        # 加载权重
        model.load_state_dict(state_dict)
        logger.info("  权重加载完成")

        return info

    def copy_baseline_weights(self,
                              source_dir: str,
                              models: list) -> Dict[str, Path]:
        """
        整合现有baseline权重到项目目录

        Args:
            source_dir: 源目录（模拟/experiments/experiments/）
            models: 要复制的模型列表，格式: [(exp_name, fold, tag), ...]

        Returns:
            copied: 复制结果字典 {model_name: destination_path}
        """
        source_base = Path(source_dir)
        dest_dir = self.checkpoint_dir / 'baselines'
        dest_dir.mkdir(parents=True, exist_ok=True)

        copied = {}

        for exp_name, fold, tag in models:
            # 源文件路径
            source_file = source_base / exp_name / f'fold_{fold}' / 'checkpoints' / f'{tag}.pth'

            # 目标文件名
            # 从实验名称提取模型名称
            if 'EfficientNet' in exp_name:
                model_name = 'efficientnet_b3'
            elif 'ResNet' in exp_name:
                model_name = 'resnet50'
            elif 'ConvNeXt' in exp_name:
                model_name = 'convnext_tiny'
            else:
                model_name = exp_name.lower()

            dest_file = dest_dir / f'source_only_{model_name}.pth'

            if source_file.exists():
                shutil.copy(source_file, dest_file)
                size_mb = source_file.stat().st_size / (1024 * 1024)
                copied[model_name] = dest_file
                logger.info(f"  复制: {model_name} ({size_mb:.2f} MB)")
            else:
                logger.warning(f"  源文件不存在: {source_file}")

        return copied


def load_pretrained_checkpoint(model: torch.nn.Module,
                                checkpoint_path: str,
                                freeze_backbone: bool = False) -> None:
    """
    从checkpoint加载预训练模型

    Args:
        model: 模型
        checkpoint_path: checkpoint路径
        freeze_backbone: 是否冻结骨干网络
    """
    manager = CheckpointManager("./checkpoints")

    # 加载权重
    info = manager.load_weights_only(model, checkpoint_path)

    # 冻结骨干网络（如果需要）
    if freeze_backbone:
        for name, param in model.named_parameters():
            if 'classifier' not in name and 'head' not in name and 'fc' not in name:
                param.requires_grad = False
        logger.info("  骨干网络已冻结")

    return info


# ============================================================================
# 权重复制脚本
# ============================================================================



# ============================================================================
# 测试函数
# ============================================================================




    # 测试功能
    # test_checkpoint_manager()
