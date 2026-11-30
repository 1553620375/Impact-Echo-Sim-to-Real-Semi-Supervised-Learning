#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
显式域对齐损失。

当前提供：
    1. CORAL 特征协方差对齐损失
    2. Class-Conditional Prototype Alignment 损失
"""

from __future__ import annotations

import torch
import torch.nn as nn


def _compute_covariance(features: torch.Tensor) -> torch.Tensor:
    if features.ndim != 2:
        raise ValueError(f'CORAL 需要二维特征张量，收到形状: {tuple(features.shape)}')

    n_samples = features.shape[0]
    if n_samples < 2:
        dim = features.shape[1]
        return torch.zeros((dim, dim), device=features.device, dtype=features.dtype)

    centered = features - features.mean(dim=0, keepdim=True)
    return centered.transpose(0, 1) @ centered / float(n_samples - 1)


def coral_loss(source_features: torch.Tensor, target_features: torch.Tensor) -> torch.Tensor:
    """
    标准 CORAL 损失。

    学术公式：
        L_coral = ||Cs - Ct||_F^2 / (4 * d^2)
    """
    if source_features.ndim != 2 or target_features.ndim != 2:
        raise ValueError('CORAL 仅支持 [B, D] 形式的特征张量')
    if source_features.shape[1] != target_features.shape[1]:
        raise ValueError(
            f'源域/目标域特征维度不一致: '
            f'{source_features.shape[1]} vs {target_features.shape[1]}'
        )

    d = source_features.shape[1]
    if d <= 0:
        raise ValueError('特征维度必须大于 0')

    cov_source = _compute_covariance(source_features)
    cov_target = _compute_covariance(target_features)
    diff = cov_source - cov_target
    loss = torch.sum(diff * diff) / float(4 * d * d)
    return loss


class CoralLoss(nn.Module):
    """CORAL 损失模块封装。"""

    def forward(self, source_features: torch.Tensor, target_features: torch.Tensor) -> torch.Tensor:
        return coral_loss(source_features, target_features)


def prototype_alignment_loss(
    source_prototypes: torch.Tensor,
    target_prototypes: torch.Tensor,
    metric: str = 'cosine',
) -> torch.Tensor:
    """
    类条件原型对齐损失。

    Args:
        source_prototypes: [C, D]
        target_prototypes: [C, D]
        metric: 'cosine' 或 'l2'
    """
    if source_prototypes.ndim != 2 or target_prototypes.ndim != 2:
        raise ValueError('prototype alignment 仅支持 [C, D] 形式的原型张量')
    if source_prototypes.shape != target_prototypes.shape:
        raise ValueError(
            f'源域/目标域原型形状不一致: '
            f'{tuple(source_prototypes.shape)} vs {tuple(target_prototypes.shape)}'
        )

    metric = str(metric).lower()
    if metric == 'cosine':
        source_norm = torch.nn.functional.normalize(source_prototypes, dim=-1)
        target_norm = torch.nn.functional.normalize(target_prototypes, dim=-1)
        cosine = torch.sum(source_norm * target_norm, dim=-1)
        return (1.0 - cosine).mean()
    if metric == 'l2':
        diff = source_prototypes - target_prototypes
        return torch.mean(torch.sum(diff * diff, dim=-1))

    raise ValueError(f'未知 prototype alignment 度量: {metric}')


class PrototypeAlignmentLoss(nn.Module):
    """类条件原型对齐损失封装。"""

    def __init__(self, metric: str = 'cosine'):
        super().__init__()
        self.metric = str(metric).lower()

    def forward(self, source_prototypes: torch.Tensor, target_prototypes: torch.Tensor) -> torch.Tensor:
        return prototype_alignment_loss(
            source_prototypes=source_prototypes,
            target_prototypes=target_prototypes,
            metric=self.metric,
        )
