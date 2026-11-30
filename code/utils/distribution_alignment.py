#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Distribution Alignment utilities for semi-supervised training."""

from __future__ import annotations

from typing import Optional, Sequence

import torch


class DistributionAlignment:
    """Maintain EMA prediction distribution and align weak-view probabilities."""

    def __init__(self,
                 num_classes: int,
                 target_distribution: Optional[Sequence[float]] = None,
                 ema_momentum: float = 0.999,
                 eps: float = 1e-6):
        self.num_classes = int(num_classes)
        self.ema_momentum = float(ema_momentum)
        self.eps = float(eps)

        if target_distribution is None:
            target = torch.full((self.num_classes,), 1.0 / self.num_classes, dtype=torch.float32)
        else:
            target = torch.tensor(list(target_distribution), dtype=torch.float32)
            if target.numel() != self.num_classes:
                raise ValueError('target_distribution 维度与 num_classes 不一致')
            target = target / target.sum().clamp_min(self.eps)

        self.target_distribution = target
        self.running_model_distribution = target.clone()
        self.initialized = False

    def reset(self) -> None:
        self.running_model_distribution = self.target_distribution.clone()
        self.initialized = False

    def update(self, probs: torch.Tensor) -> torch.Tensor:
        probs = probs.detach().float()
        batch_distribution = probs.mean(dim=0)
        if not self.initialized:
            self.running_model_distribution = batch_distribution
            self.initialized = True
        else:
            self.running_model_distribution = (
                self.ema_momentum * self.running_model_distribution.to(batch_distribution.device)
                + (1.0 - self.ema_momentum) * batch_distribution
            )
        self.running_model_distribution = self.running_model_distribution / self.running_model_distribution.sum().clamp_min(self.eps)
        return self.running_model_distribution

    def align(self, probs: torch.Tensor) -> torch.Tensor:
        probs = probs.detach().float()
        running = self.running_model_distribution.to(device=probs.device, dtype=probs.dtype)
        target = self.target_distribution.to(device=probs.device, dtype=probs.dtype)
        adjusted = probs * (target / running.clamp_min(self.eps))
        adjusted = adjusted / adjusted.sum(dim=-1, keepdim=True).clamp_min(self.eps)
        return adjusted

    def get_state(self) -> dict:
        return {
            'num_classes': self.num_classes,
            'ema_momentum': self.ema_momentum,
            'eps': self.eps,
            'target_distribution': self.target_distribution.detach().cpu().tolist(),
            'running_model_distribution': self.running_model_distribution.detach().cpu().tolist(),
            'initialized': self.initialized,
        }
