#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""模拟域轻量信号随机化。"""

from __future__ import annotations

import numpy as np


class SimulationRandomizationLite:
    """基于 A1 结论的轻量物理启发式信号随机化。"""

    def __init__(
        self,
        lowpass_prob: float = 0.7,
        max_smoothing_kernel: int = 9,
        decay_prob: float = 0.8,
        decay_alpha_min: float = 0.4,
        decay_alpha_max: float = 1.2,
        tail_prob: float = 0.7,
        tail_start_min: float = 0.45,
        tail_start_max: float = 0.7,
        tail_scale_min: float = 0.2,
        tail_scale_max: float = 0.8,
        drift_prob: float = 0.6,
        drift_scale: float = 0.03,
        noise_prob: float = 0.8,
        noise_std_scale: float = 0.03,
    ):
        self.lowpass_prob = float(lowpass_prob)
        self.max_smoothing_kernel = int(max_smoothing_kernel)
        self.decay_prob = float(decay_prob)
        self.decay_alpha_min = float(decay_alpha_min)
        self.decay_alpha_max = float(decay_alpha_max)
        self.tail_prob = float(tail_prob)
        self.tail_start_min = float(tail_start_min)
        self.tail_start_max = float(tail_start_max)
        self.tail_scale_min = float(tail_scale_min)
        self.tail_scale_max = float(tail_scale_max)
        self.drift_prob = float(drift_prob)
        self.drift_scale = float(drift_scale)
        self.noise_prob = float(noise_prob)
        self.noise_std_scale = float(noise_std_scale)

    def _lowpass(self, signal: np.ndarray) -> np.ndarray:
        if np.random.rand() >= self.lowpass_prob or self.max_smoothing_kernel <= 1:
            return signal
        max_half = max(1, self.max_smoothing_kernel // 2)
        half = int(np.random.randint(1, max_half + 1))
        kernel_size = 2 * half + 1
        kernel = np.ones(kernel_size, dtype=np.float32) / float(kernel_size)
        padded = np.pad(signal, (half, half), mode='edge')
        filtered = np.convolve(padded, kernel, mode='valid')
        return filtered.astype(np.float32)

    def _decay(self, signal: np.ndarray) -> np.ndarray:
        if np.random.rand() >= self.decay_prob:
            return signal
        n = len(signal)
        alpha = np.random.uniform(self.decay_alpha_min, self.decay_alpha_max)
        t = np.linspace(0.0, 1.0, num=n, dtype=np.float32)
        envelope = np.exp(-alpha * t).astype(np.float32)
        return (signal * envelope).astype(np.float32)

    def _tail_attenuation(self, signal: np.ndarray) -> np.ndarray:
        if np.random.rand() >= self.tail_prob:
            return signal
        n = len(signal)
        start_ratio = np.random.uniform(self.tail_start_min, self.tail_start_max)
        start_idx = int(np.clip(round(start_ratio * (n - 1)), 1, n - 1))
        tail_scale = np.random.uniform(self.tail_scale_min, self.tail_scale_max)
        envelope = np.ones(n, dtype=np.float32)
        tail = np.linspace(1.0, tail_scale, num=n - start_idx, dtype=np.float32)
        envelope[start_idx:] = tail
        return (signal * envelope).astype(np.float32)

    def _baseline_drift(self, signal: np.ndarray) -> np.ndarray:
        if np.random.rand() >= self.drift_prob:
            return signal
        n = len(signal)
        std = max(float(np.std(signal)), 1e-6)
        t = np.linspace(-1.0, 1.0, num=n, dtype=np.float32)
        slope = np.random.uniform(-self.drift_scale, self.drift_scale) * std
        intercept = np.random.uniform(-0.5 * self.drift_scale, 0.5 * self.drift_scale) * std
        drift = (slope * t + intercept).astype(np.float32)
        return (signal + drift).astype(np.float32)

    def _noise(self, signal: np.ndarray) -> np.ndarray:
        if np.random.rand() >= self.noise_prob:
            return signal
        std = max(float(np.std(signal)), 1e-6)
        noise = np.random.normal(0.0, self.noise_std_scale * std, size=signal.shape).astype(np.float32)
        return (signal + noise).astype(np.float32)

    def __call__(self, signal: np.ndarray) -> np.ndarray:
        augmented = signal.astype(np.float32).copy()
        augmented = self._lowpass(augmented)
        augmented = self._decay(augmented)
        augmented = self._tail_attenuation(augmented)
        augmented = self._baseline_drift(augmented)
        augmented = self._noise(augmented)
        return augmented.astype(np.float32)
