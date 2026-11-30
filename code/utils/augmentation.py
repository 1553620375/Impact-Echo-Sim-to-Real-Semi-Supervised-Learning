#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据增强模块

功能:
    1. Source-only 轻量图像增强
    2. Fine-tune 保守图像增强
    3. FixMatch 时域弱增强/强增强
    4. 兼容旧的弱强图像增强接口

学术说明:
    - Source-only 与 Fine-tune 继续使用图像级轻量增强
    - FixMatch 正式方案要求先在时域做增强，再生成 CWT 图谱
    - 统一禁止循环平移造成的尾首折返伪影
"""

import logging
from typing import Literal

import numpy as np

from utils.sim_randomization import SimulationRandomizationLite

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def _shift_with_fill(array: np.ndarray,
                     shift: int,
                     axis: int,
                     fill_value: float = 0.0) -> np.ndarray:
    """
    非循环平移。

    与 np.roll 不同，该实现不会把尾部内容卷回到起点，
    避免产生不符合物理过程的伪影。
    """
    shifted = np.full_like(array, fill_value)
    if shift == 0:
        return array.copy()

    src_slices = [slice(None)] * array.ndim
    dst_slices = [slice(None)] * array.ndim

    if shift > 0:
        src_slices[axis] = slice(0, -shift)
        dst_slices[axis] = slice(shift, None)
    else:
        src_slices[axis] = slice(-shift, None)
        dst_slices[axis] = slice(0, shift)

    shifted[tuple(dst_slices)] = array[tuple(src_slices)]
    return shifted


class Augmentation:
    """
    时频图数据增强。

    支持:
        - 时间轴平移
        - 频率轴平移
        - 幅值缩放
        - 添加噪声
    """

    def __init__(self,
                 mode: Literal['weak', 'strong', 'none'] = 'weak',
                 time_shift_ratio: float = 0.05,
                 freq_shift_ratio: float = 0.05,
                 amplitude_scale: float = 0.1,
                 noise_std: float = 0.01):
        self.mode = mode

        if mode == 'weak':
            self.time_shift_ratio = time_shift_ratio
            self.freq_shift_ratio = freq_shift_ratio
            self.amplitude_scale = amplitude_scale
            self.noise_std = noise_std
        elif mode == 'strong':
            self.time_shift_ratio = time_shift_ratio * 2
            self.freq_shift_ratio = freq_shift_ratio * 2
            self.amplitude_scale = amplitude_scale * 2
            self.noise_std = noise_std * 3
        else:
            self.time_shift_ratio = 0.0
            self.freq_shift_ratio = 0.0
            self.amplitude_scale = 0.0
            self.noise_std = 0.0

        logger.info(f"Augmentation初始化: mode={mode}")

    def __call__(self, image: np.ndarray) -> np.ndarray:
        augmented = image.copy()

        if self.time_shift_ratio > 0:
            max_shift = int(augmented.shape[1] * self.time_shift_ratio)
            if max_shift > 0:
                shift = np.random.randint(-max_shift, max_shift + 1)
                augmented = _shift_with_fill(augmented, shift, axis=1)

        if self.freq_shift_ratio > 0:
            max_shift = int(augmented.shape[0] * self.freq_shift_ratio)
            if max_shift > 0:
                shift = np.random.randint(-max_shift, max_shift + 1)
                augmented = _shift_with_fill(augmented, shift, axis=0)

        if self.amplitude_scale > 0:
            scale = 1 + np.random.uniform(-self.amplitude_scale, self.amplitude_scale)
            augmented = augmented * scale

        if self.noise_std > 0:
            noise = np.random.normal(0, self.noise_std, augmented.shape)
            augmented = augmented + noise.astype(np.float32)

        return augmented.astype(np.float32)


class SignalAugmentation:
    """
    时域增强。

    用于 FixMatch 正式训练：
        信号 -> 时域增强 -> CWT -> 图像 -> 网络输入
    """

    def __init__(self,
                 time_shift_ratio: float = 0.02,
                 amplitude_scale: float = 0.05,
                 noise_std: float = 0.02,
                 window_jitter_ratio: float = 0.02):
        self.time_shift_ratio = time_shift_ratio
        self.amplitude_scale = amplitude_scale
        self.noise_std = noise_std
        self.window_jitter_ratio = window_jitter_ratio

    def _time_shift(self, signal: np.ndarray) -> np.ndarray:
        if self.time_shift_ratio <= 0:
            return signal
        max_shift = int(len(signal) * self.time_shift_ratio)
        if max_shift <= 0:
            return signal
        shift = np.random.randint(-max_shift, max_shift + 1)
        return _shift_with_fill(signal, shift, axis=0, fill_value=0.0)

    def _window_jitter(self, signal: np.ndarray) -> np.ndarray:
        if self.window_jitter_ratio <= 0:
            return signal

        n = len(signal)
        keep_len = max(int(round(n * (1.0 - self.window_jitter_ratio))), 8)
        if keep_len >= n:
            return signal

        max_offset = n - keep_len
        center_start = max_offset // 2
        max_jitter = max(1, int(round(max_offset / 2)))
        start = center_start + np.random.randint(-max_jitter, max_jitter + 1)
        start = int(np.clip(start, 0, max_offset))
        cropped = signal[start:start + keep_len]

        src_x = np.linspace(0.0, 1.0, num=keep_len, dtype=np.float32)
        dst_x = np.linspace(0.0, 1.0, num=n, dtype=np.float32)
        return np.interp(dst_x, src_x, cropped).astype(np.float32)

    def _amplitude_scale(self, signal: np.ndarray) -> np.ndarray:
        if self.amplitude_scale <= 0:
            return signal
        n = len(signal)
        gain = np.random.uniform(-self.amplitude_scale, self.amplitude_scale)
        center = np.random.uniform(0.25, 0.75) * max(n - 1, 1)
        sigma = max(n * 0.08, 1.0)
        t = np.arange(n, dtype=np.float32)
        envelope = 1.0 + gain * np.exp(-0.5 * ((t - center) / sigma) ** 2)
        return (signal * envelope.astype(np.float32)).astype(np.float32)

    def _add_noise(self, signal: np.ndarray) -> np.ndarray:
        if self.noise_std <= 0:
            return signal
        signal_std = max(float(np.std(signal)), 1e-6)
        noise = np.random.normal(0.0, self.noise_std * signal_std, size=signal.shape)
        return (signal + noise.astype(np.float32)).astype(np.float32)

    def __call__(self, signal: np.ndarray) -> np.ndarray:
        augmented = signal.astype(np.float32).copy()
        augmented = self._time_shift(augmented)
        augmented = self._amplitude_scale(augmented)
        augmented = self._window_jitter(augmented)
        augmented = self._add_noise(augmented)
        return augmented.astype(np.float32)


class WeakStrongAugmentation:
    """
    旧的图像级弱强增强组合。

    仅保留兼容接口；FixMatch 正式方案不应直接使用。
    """

    def __init__(self,
                 time_shift_ratio: float = 0.05,
                 freq_shift_ratio: float = 0.05,
                 amplitude_scale: float = 0.1,
                 noise_std_weak: float = 0.01,
                 noise_std_strong: float = 0.05):
        self.weak = Augmentation(
            mode='weak',
            time_shift_ratio=time_shift_ratio,
            freq_shift_ratio=freq_shift_ratio,
            amplitude_scale=amplitude_scale,
            noise_std=noise_std_weak,
        )
        self.strong = Augmentation(
            mode='strong',
            time_shift_ratio=time_shift_ratio,
            freq_shift_ratio=freq_shift_ratio,
            amplitude_scale=amplitude_scale,
            noise_std=noise_std_strong,
        )
        logger.info("WeakStrongAugmentation初始化")

    def __call__(self, image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        weak_aug = self.weak(image)
        strong_aug = self.strong(image)
        return weak_aug, strong_aug


def build_source_only_augmentation(config: dict | None = None):
    """构建 Source-only 默认图像增强。"""
    if config is None:
        config = {}
    if not config.get('enabled', True):
        return None
    return Augmentation(
        mode='weak',
        time_shift_ratio=config.get('time_shift_ratio', 0.03),
        freq_shift_ratio=config.get('freq_shift_ratio', 0.0),
        amplitude_scale=config.get('amplitude_scale', 0.08),
        noise_std=config.get('noise_std', 0.01),
    )


def build_source_signal_randomization_lite(config: dict | None = None):
    """构建模拟域轻量信号随机化。"""
    if config is None:
        config = {}
    if not config.get('enabled', False):
        return None
    return SimulationRandomizationLite(
        lowpass_prob=float(config.get('lowpass_prob', 0.7)),
        max_smoothing_kernel=int(config.get('max_smoothing_kernel', 9)),
        decay_prob=float(config.get('decay_prob', 0.8)),
        decay_alpha_min=float(config.get('decay_alpha_min', 0.4)),
        decay_alpha_max=float(config.get('decay_alpha_max', 1.2)),
        tail_prob=float(config.get('tail_prob', 0.7)),
        tail_start_min=float(config.get('tail_start_min', 0.45)),
        tail_start_max=float(config.get('tail_start_max', 0.7)),
        tail_scale_min=float(config.get('tail_scale_min', 0.2)),
        tail_scale_max=float(config.get('tail_scale_max', 0.8)),
        drift_prob=float(config.get('drift_prob', 0.6)),
        drift_scale=float(config.get('drift_scale', 0.03)),
        noise_prob=float(config.get('noise_prob', 0.8)),
        noise_std_scale=float(config.get('noise_std_scale', 0.03)),
    )


def build_finetune_augmentation(config: dict | None = None):
    """构建 Fine-tune 默认图像增强。"""
    if config is None:
        config = {}
    if not config.get('enabled', True):
        return None
    return Augmentation(
        mode='weak',
        time_shift_ratio=config.get('time_shift_ratio', 0.02),
        freq_shift_ratio=config.get('freq_shift_ratio', 0.0),
        amplitude_scale=config.get('amplitude_scale', 0.05),
        noise_std=config.get('noise_std', 0.005),
    )


def build_fixmatch_weak_signal_augmentation(config: dict | None = None):
    """构建 FixMatch 时域弱增强。"""
    if config is None:
        config = {}
    if not config.get('enabled', True):
        return None
    return SignalAugmentation(
        time_shift_ratio=config.get('time_shift_ratio', 0.02),
        amplitude_scale=config.get('amplitude_scale', 0.05),
        noise_std=config.get('noise_std', 0.02),
        window_jitter_ratio=config.get('window_jitter_ratio', 0.02),
    )


def build_fixmatch_strong_signal_augmentation(config: dict | None = None):
    """构建 FixMatch 时域强增强。"""
    if config is None:
        config = {}
    if not config.get('enabled', True):
        return None
    return SignalAugmentation(
        time_shift_ratio=config.get('time_shift_ratio', 0.05),
        amplitude_scale=config.get('amplitude_scale', 0.12),
        noise_std=config.get('noise_std', 0.05),
        window_jitter_ratio=config.get('window_jitter_ratio', 0.05),
    )
