import numpy as np
from scipy.ndimage import zoom
from skimage.measure import block_reduce
from typing import Literal
import logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ImageResizer:

    def __init__(self, output_size: int=224, method: Literal['temporal_segment', 'bilinear', 'adaptive_avg', 'block_max']='temporal_segment'):
        self.output_size = output_size
        self.method = method
        logger.info(f'ImageResizer初始化: output_size={output_size}, method={method}')

    def resize(self, matrix: np.ndarray) -> np.ndarray:
        if self.method == 'temporal_segment':
            return self._temporal_segment_pool(matrix)
        elif self.method == 'bilinear':
            return self._bilinear_interpolation(matrix)
        elif self.method == 'adaptive_avg':
            return self._adaptive_avg_pool(matrix)
        elif self.method == 'block_max':
            return self._block_max_pool(matrix)
        else:
            raise ValueError(f'未知方法: {self.method}')

    def _temporal_segment_pool(self, matrix: np.ndarray) -> np.ndarray:
        h, w = matrix.shape
        output_size = self.output_size
        pooled = np.zeros((output_size, output_size), dtype=np.float32)
        if h != output_size:
            scale = output_size / h
            matrix = zoom(matrix, [scale, 1], order=1, mode='nearest')
        for i in range(output_size):
            start = int(i * w / output_size)
            end = int((i + 1) * w / output_size)
            end = max(end, start + 1)
            end = min(end, w)
            pooled[:, i] = np.mean(matrix[:, start:end], axis=1)
        return pooled

    def _bilinear_interpolation(self, matrix: np.ndarray) -> np.ndarray:
        h, w = matrix.shape
        scale_h = self.output_size / h
        scale_w = self.output_size / w
        resized = zoom(matrix, [scale_h, scale_w], order=1, mode='nearest')
        return resized.astype(np.float32)

    def _adaptive_avg_pool(self, matrix: np.ndarray) -> np.ndarray:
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
        h, w = matrix.shape
        block_h = int(np.ceil(h / self.output_size))
        block_w = int(np.ceil(w / self.output_size))
        pooled = block_reduce(matrix, (block_h, block_w), np.max)
        pooled = pooled[:self.output_size, :self.output_size]
        if pooled.shape[0] < self.output_size or pooled.shape[1] < self.output_size:
            padded = np.zeros((self.output_size, self.output_size), dtype=np.float32)
            padded[:pooled.shape[0], :pooled.shape[1]] = pooled
            pooled = padded
        return pooled.astype(np.float32)

    def batch_resize(self, matrices: np.ndarray) -> np.ndarray:
        batch_size = matrices.shape[0]
        output_size = self.output_size
        resized = np.zeros((batch_size, output_size, output_size), dtype=np.float32)
        for i in range(batch_size):
            resized[i] = self.resize(matrices[i])
        return resized

class SignalToImageProcessor:

    def __init__(self, resize_method: str='temporal_segment', normalize_method: str='zscore', spectrum_type: str='amplitude'):
        from .signal_processor import SignalProcessor
        from .wavelet_transform import MorletWaveletTransform
        self.signal_processor = SignalProcessor(method=normalize_method, remove_dc=True)
        self.cwt = MorletWaveletTransform()
        self.resizer = ImageResizer(method=resize_method)
        self.spectrum_type = spectrum_type
        logger.info(f'SignalToImageProcessor初始化: normalize={normalize_method}, resize={resize_method}, spectrum={spectrum_type}')

    def process(self, signal: np.ndarray, sample_rate: int) -> np.ndarray:
        processed_signal = self.signal_processor.preprocess(signal)
        coefficients = self.cwt.transform(processed_signal, sample_rate)
        if self.spectrum_type == 'amplitude':
            energy = self.cwt.get_amplitude_spectrum(coefficients)
        elif self.spectrum_type == 'power':
            energy = self.cwt.get_power_spectrum(coefficients)
        elif self.spectrum_type == 'log_power':
            energy = self.cwt.get_log_power_spectrum(coefficients)
        else:
            raise ValueError(f'未知 spectrum_type: {self.spectrum_type}')
        image = self.resizer.resize(energy)
        mean = image.mean()
        std = image.std()
        if std > 1e-08:
            image = (image - mean) / std
        return image.astype(np.float32)

    def batch_process(self, signals: np.ndarray, sample_rates: np.ndarray) -> np.ndarray:
        batch_size = signals.shape[0]
        images = np.zeros((batch_size, 224, 224), dtype=np.float32)
        for i in range(batch_size):
            images[i] = self.process(signals[i], sample_rates[i])
        return images

def test_image_resizer():
    print('=' * 60)
    print('图像尺寸处理器测试')
    print('=' * 60)
    np.random.seed(42)
    test_matrix_sim = np.random.rand(224, 10240).astype(np.float32)
    test_matrix_real = np.random.rand(224, 1024).astype(np.float32)
    methods = ['temporal_segment', 'bilinear', 'adaptive_avg', 'block_max']
    results = {}
    print('\n[测试1] 模拟数据 (224×10240 → 224×224):')
    for method in methods:
        resizer = ImageResizer(method=method)
        resized = resizer.resize(test_matrix_sim)
        assert resized.shape == (224, 224), f'{method} 输出形状错误: {resized.shape}'
        results[f'sim_{method}'] = resized
        print(f'  {method:20s}: shape={resized.shape}, mean={resized.mean():.4f}, std={resized.std():.4f}')
    print('\n[测试2] 真实数据 (224×1024 → 224×224):')
    for method in methods:
        resizer = ImageResizer(method=method)
        resized = resizer.resize(test_matrix_real)
        assert resized.shape == (224, 224), f'{method} 输出形状错误: {resized.shape}'
        results[f'real_{method}'] = resized
        print(f'  {method:20s}: shape={resized.shape}, mean={resized.mean():.4f}, std={resized.std():.4f}')
    print('\n[测试3] 验证4种方法实现独立性（输出差异）:')
    for i, m1 in enumerate(methods):
        for m2 in methods[i + 1:]:
            diff = np.abs(results[f'real_{m1}'] - results[f'real_{m2}']).mean()
            print(f'  {m1} vs {m2}: MAE={diff:.4f}')
    diff_aa_bl = np.abs(results['real_adaptive_avg'] - results['real_bilinear']).mean()
    assert diff_aa_bl > 0.001, 'adaptive_avg 与 bilinear 输出相同，实现可能重复'
    print(f'\n  [OK] adaptive_avg 与 bilinear 输出不同（MAE={diff_aa_bl:.4f}），实现独立')
    print('\n' + '=' * 60)
    print('测试完成!')
    print('=' * 60)
if __name__ == '__main__':
    test_image_resizer()
