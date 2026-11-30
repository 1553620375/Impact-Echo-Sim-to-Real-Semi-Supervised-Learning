#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
时域信号处理模块

功能:
    1. 去均值（消除直流偏移）
    2. 幅值归一化（统一尺度）
    3. Z-score标准化（零均值单位方差）
    4. 处理两种长度（10240和1024）

学术说明:
    - 模拟数据幅值约[-108, +42]，真实数据约[-8, +7]
    - Z-score标准化可将不同幅值的数据统一到相同尺度
    - 标准化公式: x_norm = (x - μ) / σ
"""

import numpy as np
from typing import Literal, Tuple
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SignalProcessor:
    """
    时域信号处理器

    提供多种预处理方法，统一处理模拟数据和真实数据
    """

    def __init__(self,
                 method: Literal['zscore', 'minmax', 'robust'] = 'zscore',
                 remove_dc: bool = True):
        """
        Args:
            method: 标准化方法
                - 'zscore': Z-score标准化（默认，推荐）
                - 'minmax': 幅值归一化到[-1, 1]
                - 'robust': 鲁棒标准化（使用中位数和四分位距）
            remove_dc: 是否去除直流分量（去均值）
        """
        self.method = method
        self.remove_dc = remove_dc
        logger.info(f"SignalProcessor初始化: method={method}, remove_dc={remove_dc}")

    def preprocess(self, signal: np.ndarray) -> np.ndarray:
        """
        完整预处理流程

        Args:
            signal: 输入信号 (N,)

        Returns:
            processed: 处理后的信号 (N,)
        """
        # Step 1: 去除直流分量
        if self.remove_dc:
            signal = signal - np.mean(signal)

        # Step 2: 标准化
        if self.method == 'zscore':
            processed = self._zscore_normalize(signal)
        elif self.method == 'minmax':
            processed = self._minmax_normalize(signal)
        elif self.method == 'robust':
            processed = self._robust_normalize(signal)
        else:
            raise ValueError(f"未知的标准化方法: {self.method}")

        return processed

    def _zscore_normalize(self, signal: np.ndarray) -> np.ndarray:
        """
        Z-score标准化

        学术公式:
            z = (x - μ) / σ
        其中:
            μ = mean(x) - 均值
            σ = std(x) - 标准差

        Args:
            signal: 输入信号

        Returns:
            normalized: 标准化后的信号（均值0，标准差1）
        """
        mean = np.mean(signal)
        std = np.std(signal)

        # 避免除以零
        if std < 1e-8:
            logger.warning("信号标准差接近零，返回零信号")
            return np.zeros_like(signal)

        normalized = (signal - mean) / (std + 1e-8)
        return normalized.astype(np.float32)

    def _minmax_normalize(self, signal: np.ndarray) -> np.ndarray:
        """
        幅值归一化到[-1, 1]

        学术公式:
            x_norm = 2 * (x - min(x)) / (max(x) - min(x)) - 1

        Args:
            signal: 输入信号

        Returns:
            normalized: 归一化到[-1, 1]的信号
        """
        min_val = np.min(signal)
        max_val = np.max(signal)

        # 避免除以零
        range_val = max_val - min_val
        if range_val < 1e-8:
            logger.warning("信号幅值范围接近零，返回零信号")
            return np.zeros_like(signal)

        normalized = 2 * (signal - min_val) / (range_val + 1e-8) - 1
        return normalized.astype(np.float32)

    def _robust_normalize(self, signal: np.ndarray) -> np.ndarray:
        """
        鲁棒标准化（使用中位数和四分位距）

        学术公式:
            x_norm = (x - median) / IQR
        其中:
            median = 中位数
            IQR = Q3 - Q1 (四分位距)

        优点: 对异常值不敏感

        Args:
            signal: 输入信号

        Returns:
            normalized: 鲁棒标准化后的信号
        """
        median = np.median(signal)
        q1 = np.percentile(signal, 25)
        q3 = np.percentile(signal, 75)
        iqr = q3 - q1

        # 避免除以零
        if iqr < 1e-8:
            logger.warning("信号IQR接近零，返回零信号")
            return np.zeros_like(signal)

        normalized = (signal - median) / (iqr + 1e-8)
        return normalized.astype(np.float32)

    def normalize(self, signal: np.ndarray) -> np.ndarray:
        """
        预处理的别名（向后兼容）

        Args:
            signal: 输入信号

        Returns:
            processed: 处理后的信号
        """
        return self.preprocess(signal)

    def batch_preprocess(self, signals: np.ndarray) -> np.ndarray:
        """
        批量预处理

        Args:
            signals: 输入信号数组 (batch_size, signal_length)

        Returns:
            processed: 处理后的信号数组
        """
        if signals.ndim == 1:
            return self.preprocess(signals)

        processed = np.zeros_like(signals, dtype=np.float32)
        for i in range(signals.shape[0]):
            processed[i] = self.preprocess(signals[i])
        return processed

    def get_stats(self, signal: np.ndarray) -> dict:
        """
        获取信号统计信息

        Args:
            signal: 输入信号

        Returns:
            stats: 统计信息字典
        """
        return {
            'length': len(signal),
            'mean': float(np.mean(signal)),
            'std': float(np.std(signal)),
            'min': float(np.min(signal)),
            'max': float(np.max(signal)),
            'median': float(np.median(signal)),
            'rms': float(np.sqrt(np.mean(signal ** 2))),
        }


# ============================================================================
# 测试函数
# ============================================================================
