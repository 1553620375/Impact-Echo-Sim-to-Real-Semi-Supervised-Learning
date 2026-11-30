#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
小波变换图尺寸处理模块

功能:
    1. 将小波变换结果（224×10240或224×1024）转换为224×224
    2. 支持多种处理方法（由对比实验确定最优）
    3. 提供完整信号处理流程集成

方法说明:
    - temporal_segment: 时间轴均匀分段均值池化，保留时域分段结构
    - bilinear: 双线性插值，计算最快，平滑过渡
    - adaptive_avg: 非重叠窗口均值池化（真正的自适应平均池化）
    - block_max: 分块最大池化，保留局部极值
"""

import numpy as np
from scipy.ndimage import zoom
from skimage.measure import block_reduce
from typing import Literal
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ImageResizer:
    """
    小波变换图尺寸处理器

    将不同长度的时频图统一转换为224×224
    """

    def __init__(self,
                 output_size: int = 224,
                 method: Literal['temporal_segment', 'bilinear', 'adaptive_avg', 'block_max'] = 'temporal_segment'):
        """
        Args:
            output_size: 输出尺寸（默认224×224）
            method: 处理方法
                - 'temporal_segment': 时间轴均匀分段均值池化（推荐）
                - 'bilinear': 双线性插值（最快）
                - 'adaptive_avg': 非重叠窗口均值池化
                - 'block_max': 分块最大池化
        """
        self.output_size = output_size
        self.method = method
        logger.info(f"ImageResizer初始化: output_size={output_size}, method={method}")

    def resize(self, matrix: np.ndarray) -> np.ndarray:
        """
        调整矩阵尺寸

        Args:
            matrix: 输入矩阵 (H, W)，H=224（频率），W=时间

        Returns:
            resized: 调整后的矩阵 (output_size, output_size)
        """
        if self.method == 'temporal_segment':
            return self._temporal_segment_pool(matrix)
        elif self.method == 'bilinear':
            return self._bilinear_interpolation(matrix)
        elif self.method == 'adaptive_avg':
            return self._adaptive_avg_pool(matrix)
        elif self.method == 'block_max':
            return self._block_max_pool(matrix)
        else:
            raise ValueError(f"未知方法: {self.method}")

    def _temporal_segment_pool(self, matrix: np.ndarray) -> np.ndarray:
        """
        时间轴均匀分段均值池化（推荐）

        学术原理:
            对于小波变换结果 (频率×时间)，保持频率轴不变，
            将时间轴均分为 output_size 段，每段取均值。
            保留了时域分段结构和能量分布特性。

        Args:
            matrix: 输入矩阵 (H, W)

        Returns:
            pooled: 池化后的矩阵 (output_size, output_size)
        """
        h, w = matrix.shape
        output_size = self.output_size
        pooled = np.zeros((output_size, output_size), dtype=np.float32)

        # 频率轴处理（如非 output_size，先插值）
        if h != output_size:
            scale = output_size / h
            matrix = zoom(matrix, [scale, 1], order=1, mode='nearest')

        # 时间轴均匀分段均值
        for i in range(output_size):
            start = int(i * w / output_size)
            end = int((i + 1) * w / output_size)
            end = max(end, start + 1)
            end = min(end, w)
            pooled[:, i] = np.mean(matrix[:, start:end], axis=1)

        return pooled

    def _bilinear_interpolation(self, matrix: np.ndarray) -> np.ndarray:
        """
        双线性插值

        学术原理:
            使用双线性插值将任意尺寸矩阵缩放到目标尺寸。
            优点：计算快，输出平滑。
            缺点：可能模糊高频细节，引入插值伪影。
        """
        h, w = matrix.shape
        scale_h = self.output_size / h
        scale_w = self.output_size / w
        resized = zoom(matrix, [scale_h, scale_w], order=1, mode='nearest')
        return resized.astype(np.float32)

    def _adaptive_avg_pool(self, matrix: np.ndarray) -> np.ndarray:
        """
        自适应均值池化（非重叠窗口）

        学术原理:
            将矩阵均分为 output_size × output_size 个非重叠窗口，
            每个窗口取均值作为输出像素值。
            与双线性插值不同：无插值伪影，保留局部均值信息。

        Args:
            matrix: 输入矩阵 (H, W)

        Returns:
            pooled: 均值池化后的矩阵 (output_size, output_size)
        """
        h, w = matrix.shape
        output_size = self.output_size
        pooled = np.zeros((output_size, output_size), dtype=np.float32)

        for i in range(output_size):
            row_start = int(i * h / output_size)
            row_end = int((i + 1) * h / output_size)
            row_end = max(row_end, row_start + 1)
            row_end = min(row_end, h)
            for j in range(output_size):
                col_start = int(j * w / output_size)
                col_end = int((j + 1) * w / output_size)
                col_end = max(col_end, col_start + 1)
                col_end = min(col_end, w)
                pooled[i, j] = np.mean(matrix[row_start:row_end, col_start:col_end])

        return pooled

    def _block_max_pool(self, matrix: np.ndarray) -> np.ndarray:
        """
        分块最大池化

        学术原理:
            使用 skimage.measure.block_reduce 进行分块最大值聚合，
            保留每个局部区域的极值信息，适合检测尖锐的频率成分。
            缺点：可能产生锯齿效应，对噪声敏感。
        """
        h, w = matrix.shape
        block_h = int(np.ceil(h / self.output_size))
        block_w = int(np.ceil(w / self.output_size))

        pooled = block_reduce(matrix, (block_h, block_w), np.max)

        # 裁剪到目标尺寸
        pooled = pooled[:self.output_size, :self.output_size]

        # 如果不足则填充
        if pooled.shape[0] < self.output_size or pooled.shape[1] < self.output_size:
            padded = np.zeros((self.output_size, self.output_size), dtype=np.float32)
            padded[:pooled.shape[0], :pooled.shape[1]] = pooled
            pooled = padded

        return pooled.astype(np.float32)

    def batch_resize(self, matrices: np.ndarray) -> np.ndarray:
        """
        批量调整尺寸

        Args:
            matrices: 输入数组 (batch_size, H, W)

        Returns:
            resized: 调整后的数组 (batch_size, output_size, output_size)
        """
        batch_size = matrices.shape[0]
        output_size = self.output_size
        resized = np.zeros((batch_size, output_size, output_size), dtype=np.float32)
        for i in range(batch_size):
            resized[i] = self.resize(matrices[i])
        return resized


# ============================================================================
# 完整处理流程（信号→224×224）
# ============================================================================

class SignalToImageProcessor:
    """
    完整处理流程：时域信号 → 224×224图像

    整合:
        1. 信号预处理（去均值、归一化）
        2. Morlet CWT变换
        3. 能量谱提取（幅值/功率谱/对数功率谱）
        4. 尺寸调整
    """

    def __init__(self,
                 resize_method: str = 'temporal_segment',
                 normalize_method: str = 'zscore',
                 spectrum_type: str = 'amplitude'):
        """
        Args:
            resize_method: 尺寸调整方法
            normalize_method: 信号标准化方法
            spectrum_type: CWT谱类型
                - 'amplitude': |W(a,b)|（幅值，默认）
                - 'power': |W(a,b)|²（功率谱）
                - 'log_power': log(1 + |W(a,b)|²)（对数功率谱）
        """
        from .signal_processor import SignalProcessor
        from .wavelet_transform import MorletWaveletTransform

        self.signal_processor = SignalProcessor(method=normalize_method, remove_dc=True)
        self.cwt = MorletWaveletTransform()
        self.resizer = ImageResizer(method=resize_method)
        self.spectrum_type = spectrum_type

        logger.info(f"SignalToImageProcessor初始化: "
                   f"normalize={normalize_method}, resize={resize_method}, "
                   f"spectrum={spectrum_type}")

    def process(self, signal: np.ndarray, sample_rate: int) -> np.ndarray:
        """
        完整处理流程

        Args:
            signal: 输入时域信号
            sample_rate: 采样率

        Returns:
            image: 224×224的时频图
        """
        # Step 1: 信号预处理
        processed_signal = self.signal_processor.preprocess(signal)

        # Step 2: CWT变换
        coefficients = self.cwt.transform(processed_signal, sample_rate)

        # Step 3: 根据 spectrum_type 提取特征
        if self.spectrum_type == 'amplitude':
            energy = self.cwt.get_amplitude_spectrum(coefficients)
        elif self.spectrum_type == 'power':
            energy = self.cwt.get_power_spectrum(coefficients)
        elif self.spectrum_type == 'log_power':
            energy = self.cwt.get_log_power_spectrum(coefficients)
        else:
            raise ValueError(f"未知 spectrum_type: {self.spectrum_type}")

        # Step 4: 尺寸调整
        image = self.resizer.resize(energy)

        # Step 5: Z-score归一化（确保数值稳定性）
        mean = image.mean()
        std = image.std()
        if std > 1e-8:
            image = (image - mean) / std

        return image.astype(np.float32)

    def batch_process(self, signals: np.ndarray, sample_rates: np.ndarray) -> np.ndarray:
        """
        批量处理

        Args:
            signals: 信号数组 (batch_size, signal_length)
            sample_rates: 采样率数组 (batch_size,)

        Returns:
            images: 图像数组 (batch_size, 224, 224)
        """
        batch_size = signals.shape[0]
        images = np.zeros((batch_size, 224, 224), dtype=np.float32)
        for i in range(batch_size):
            images[i] = self.process(signals[i], sample_rates[i])
        return images


# ============================================================================
# 测试函数
# ============================================================================
