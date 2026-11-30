#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Class-aware confidence threshold controller for FixMatch."""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import torch


class ClassAwareThresholdController:
    """Maintain EMA pseudo-label class distribution and produce classwise thresholds."""

    def __init__(self,
                 num_classes: int,
                 base_threshold: float = 0.95,
                 gamma: float = 0.5,
                 tau_min: float = 0.80,
                 tau_max: float = 0.99,
                 ema_momentum: float = 0.9,
                 eps: float = 1e-6,
                 initial_distribution: Optional[Sequence[float]] = None):
        self.num_classes = int(num_classes)
        self.base_threshold = float(base_threshold)
        self.gamma = float(gamma)
        self.tau_min = float(tau_min)
        self.tau_max = float(tau_max)
        self.ema_momentum = float(ema_momentum)
        self.eps = float(eps)

        if initial_distribution is None:
            distribution = np.full((self.num_classes,), 1.0 / self.num_classes, dtype=np.float32)
        else:
            distribution = np.asarray(initial_distribution, dtype=np.float32)
            if distribution.shape[0] != self.num_classes:
                raise ValueError('initial_distribution 维度与 num_classes 不一致')
            distribution = distribution / np.clip(distribution.sum(), self.eps, None)
        self.class_distribution = distribution

    def get_thresholds(self) -> np.ndarray:
        mean_share = float(np.mean(self.class_distribution))
        ratio = (self.class_distribution + self.eps) / (mean_share + self.eps)
        thresholds = self.base_threshold * np.power(ratio, self.gamma)
        thresholds = np.clip(thresholds, self.tau_min, self.tau_max)
        return thresholds.astype(np.float32)

    def get_threshold_tensor(self, device: torch.device | str) -> torch.Tensor:
        return torch.tensor(self.get_thresholds(), dtype=torch.float32, device=device)

    def update(self, class_counts: Sequence[float]) -> np.ndarray:
        counts = np.asarray(class_counts, dtype=np.float32)
        if counts.shape[0] != self.num_classes:
            raise ValueError('class_counts 维度与 num_classes 不一致')
        total = float(counts.sum())
        if total <= 0.0:
            return self.class_distribution.copy()
        current_distribution = counts / max(total, self.eps)
        self.class_distribution = (
            self.ema_momentum * self.class_distribution
            + (1.0 - self.ema_momentum) * current_distribution
        )
        self.class_distribution = self.class_distribution / np.clip(self.class_distribution.sum(), self.eps, None)
        return self.class_distribution.copy()

    def get_state(self) -> dict:
        return {
            'num_classes': self.num_classes,
            'base_threshold': self.base_threshold,
            'gamma': self.gamma,
            'tau_min': self.tau_min,
            'tau_max': self.tau_max,
            'ema_momentum': self.ema_momentum,
            'eps': self.eps,
            'class_distribution': self.class_distribution.tolist(),
            'class_thresholds': self.get_thresholds().tolist(),
        }
