#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Morlet连续小波变换模块

功能:
    1. 执行Morlet CWT变换
    2. 支持两种信号长度（10240和1024）
    3. 输出能量谱（取模值）
    4. 使用对数频率刻度

学术说明:
    Morlet小波: ψ(t) = (1/√(σ√π)) · e^(-t²/2σ²) · e^(iω₀t)
    参数 cmor1.5-1.0: 带宽=1.5, 中心频率=1.0
    频率范围: 1kHz - 30kHz（覆盖IE主要频率成分）
"""

import numpy as np
import pywt
from typing import Tuple, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MorletWaveletTransform:
    """
    Morlet连续小波变换器

    将时域信号转换为时频表示
    """

    # Morlet小波参数 (cmor{带宽}-{中心频率})
    WAVELET_NAME = 'cmor1.5-1.0'

    # 频率分析范围（根据IE信号特性）
    MIN_FREQ = 1000      # 1 kHz
    MAX_FREQ = 30000     # 30 kHz
    N_FREQS = 224        # 频率轴分辨率

    def __init__(self,
                 wavelet: str = WAVELET_NAME,
                 n_freqs: int = N_FREQS,
                 min_freq: float = MIN_FREQ,
                 max_freq: float = MAX_FREQ):
        """
        Args:
            wavelet: 小波名称（默认cmor1.5-1.0）
            n_freqs: 频率轴分辨率
            min_freq: 最小分析频率（Hz）
            max_freq: 最大分析频率（Hz）
        """
        self.wavelet = wavelet
        self.n_freqs = n_freqs
        self.min_freq = min_freq
        self.max_freq = max_freq

        # 预计算频率序列（对数刻度）
        self.frequencies = np.geomspace(min_freq, max_freq, num=n_freqs)

        logger.info(f"MorletWaveletTransform初始化: {wavelet}, "
                   f"频率范围: {min_freq/1000:.1f}-{max_freq/1000:.1f}kHz, "
                   f"分辨率: {n_freqs}")

    def transform(self,
                  signal: np.ndarray,
                  sample_rate: int) -> np.ndarray:
        """
        执行连续小波变换

        Args:
            signal: 输入时域信号 (N,)
            sample_rate: 采样率（Hz）

        Returns:
            coefficients: 小波系数矩阵 (n_freqs, signal_length)
        """
        signal_length = len(signal)

        # 验证输入
        if signal_length not in [1024, 10240]:
            logger.warning(f"未知信号长度: {signal_length}，预期1024或10240")

        # 将物理频率转换为小波尺度
        # 尺度与频率成反比: scale = (center_freq * sample_rate) / freq
        scales = pywt.frequency2scale(self.wavelet, self.frequencies) * sample_rate

        # 执行CWT（使用FFT加速）
        try:
            coefficients, _ = pywt.cwt(
                signal,
                scales,
                self.wavelet,
                sampling_period=1.0 / sample_rate,
                method='fft'  # FFT方法加速
            )
        except Exception as e:
            logger.error(f"CWT变换失败: {e}")
            raise

        return coefficients.astype(np.complex64)

    def get_amplitude_spectrum(self,
                              coefficients: np.ndarray) -> np.ndarray:
        """
        计算幅值谱：|W(a,b)|

        学术说明:
            小波系数模值，线性尺度，保留信号幅值的相对大小。
            适合可视化和一般CNN输入。
        """
        return np.abs(coefficients).astype(np.float32)

    def get_energy_spectrum(self, coefficients: np.ndarray) -> np.ndarray:
        """
        get_amplitude_spectrum 的别名（向后兼容）
        """
        return self.get_amplitude_spectrum(coefficients)

    def get_power_spectrum(self,
                          coefficients: np.ndarray) -> np.ndarray:
        """
        计算功率谱：|W(a,b)|²

        学术说明:
            功率谱与信号物理能量成正比，数值范围扩大（平方放大差异），
            可能提升类间区分度，但高幅值区域主导特征。
        """
        return (np.abs(coefficients) ** 2).astype(np.float32)

    def get_log_power_spectrum(self,
                              coefficients: np.ndarray) -> np.ndarray:
        """
        计算对数功率谱：log(1 + |W(a,b)|²)

        学术说明:
            对数压缩动态范围，类似声学 mel-spectrogram 的 log 压缩。
            避免高幅值区域对 CNN 特征的过度主导，保留弱频率成分信息。
            +1 保证非负性，避免 log(0)。
        """
        return np.log1p(np.abs(coefficients) ** 2).astype(np.float32)

    def transform_with_energy(self,
                             signal: np.ndarray,
                             sample_rate: int) -> np.ndarray:
        """
        一站式变换：信号 → CWT → 能量谱

        Args:
            signal: 输入时域信号
            sample_rate: 采样率

        Returns:
            energy: 能量谱 (n_freqs, signal_length)
        """
        coefficients = self.transform(signal, sample_rate)
        energy = self.get_energy_spectrum(coefficients)
        return energy

    def get_frequencies(self) -> np.ndarray:
        """
        获取频率序列

        Returns:
            frequencies: 频率数组 (n_freqs,)
        """
        return self.frequencies.copy()

    def get_frequency_info(self) -> dict:
        """
        获取频率范围信息

        Returns:
            info: 频率信息字典
        """
        return {
            'min_freq': self.min_freq,
            'max_freq': self.max_freq,
            'n_freqs': self.n_freqs,
            'frequencies': self.frequencies.copy(),
        }

    def batch_transform(self,
                       signals: np.ndarray,
                       sample_rate: int) -> np.ndarray:
        """
        批量小波变换

        Args:
            signals: 输入信号数组 (batch_size, signal_length)
            sample_rate: 采样率

        Returns:
            energies: 能量谱数组 (batch_size, n_freqs, signal_length)
        """
        batch_size = signals.shape[0]
        signal_length = signals.shape[1]

        energies = np.zeros((batch_size, self.n_freqs, signal_length),
                           dtype=np.float32)

        for i in range(batch_size):
            energies[i] = self.transform_with_energy(signals[i], sample_rate)

        return energies


# ============================================================================
# 测试函数
# ============================================================================
