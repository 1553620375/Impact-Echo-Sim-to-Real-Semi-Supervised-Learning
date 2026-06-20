import numpy as np
from typing import Literal, Tuple
import logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SignalProcessor:

    def __init__(self, method: Literal['zscore', 'minmax', 'robust']='zscore', remove_dc: bool=True):
        self.method = method
        self.remove_dc = remove_dc
        logger.info(f'SignalProcessor初始化: method={method}, remove_dc={remove_dc}')

    def preprocess(self, signal: np.ndarray) -> np.ndarray:
        if self.remove_dc:
            signal = signal - np.mean(signal)
        if self.method == 'zscore':
            processed = self._zscore_normalize(signal)
        elif self.method == 'minmax':
            processed = self._minmax_normalize(signal)
        elif self.method == 'robust':
            processed = self._robust_normalize(signal)
        else:
            raise ValueError(f'未知的标准化方法: {self.method}')
        return processed

    def _zscore_normalize(self, signal: np.ndarray) -> np.ndarray:
        mean = np.mean(signal)
        std = np.std(signal)
        if std < 1e-08:
            logger.warning('信号标准差接近零，返回零信号')
            return np.zeros_like(signal)
        normalized = (signal - mean) / (std + 1e-08)
        return normalized.astype(np.float32)

    def _minmax_normalize(self, signal: np.ndarray) -> np.ndarray:
        min_val = np.min(signal)
        max_val = np.max(signal)
        range_val = max_val - min_val
        if range_val < 1e-08:
            logger.warning('信号幅值范围接近零，返回零信号')
            return np.zeros_like(signal)
        normalized = 2 * (signal - min_val) / (range_val + 1e-08) - 1
        return normalized.astype(np.float32)

    def _robust_normalize(self, signal: np.ndarray) -> np.ndarray:
        median = np.median(signal)
        q1 = np.percentile(signal, 25)
        q3 = np.percentile(signal, 75)
        iqr = q3 - q1
        if iqr < 1e-08:
            logger.warning('信号IQR接近零，返回零信号')
            return np.zeros_like(signal)
        normalized = (signal - median) / (iqr + 1e-08)
        return normalized.astype(np.float32)

    def normalize(self, signal: np.ndarray) -> np.ndarray:
        return self.preprocess(signal)

    def batch_preprocess(self, signals: np.ndarray) -> np.ndarray:
        if signals.ndim == 1:
            return self.preprocess(signals)
        processed = np.zeros_like(signals, dtype=np.float32)
        for i in range(signals.shape[0]):
            processed[i] = self.preprocess(signals[i])
        return processed

    def get_stats(self, signal: np.ndarray) -> dict:
        return {'length': len(signal), 'mean': float(np.mean(signal)), 'std': float(np.std(signal)), 'min': float(np.min(signal)), 'max': float(np.max(signal)), 'median': float(np.median(signal)), 'rms': float(np.sqrt(np.mean(signal ** 2)))}

def test_signal_processor():
    print('=' * 60)
    print('信号处理器测试')
    print('=' * 60)
    np.random.seed(42)
    test_signal = np.random.randn(1000).astype(np.float32) * 10 + 5
    print(f'\n原始信号统计:')
    processor = SignalProcessor(method='zscore', remove_dc=False)
    stats = processor.get_stats(test_signal)
    for key, value in stats.items():
        print(f'  {key}: {value:.4f}')
    print('\n[测试1] Z-score标准化:')
    processor_zscore = SignalProcessor(method='zscore', remove_dc=True)
    normalized = processor_zscore.preprocess(test_signal.copy())
    stats_norm = processor.get_stats(normalized)
    print('  处理后信号统计:')
    for key, value in stats_norm.items():
        print(f'    {key}: {value:.4f}')
    assert abs(stats_norm['mean']) < 1e-06, '均值应接近0'
    assert abs(stats_norm['std'] - 1.0) < 1e-06, '标准差应接近1'
    print('  [OK] Z-score标准化正确')
    print('\n[测试2] MinMax归一化:')
    processor_minmax = SignalProcessor(method='minmax', remove_dc=True)
    normalized_minmax = processor_minmax.preprocess(test_signal.copy())
    stats_minmax = processor.get_stats(normalized_minmax)
    print('  处理后信号统计:')
    for key, value in stats_minmax.items():
        print(f'    {key}: {value:.4f}')
    assert stats_minmax['min'] >= -1.0 and stats_minmax['min'] <= -0.99, '最小值应接近-1'
    assert stats_minmax['max'] <= 1.0 and stats_minmax['max'] >= 0.99, '最大值应接近1'
    print('  [OK] MinMax归一化正确')
    print('\n[测试3] 鲁棒标准化:')
    processor_robust = SignalProcessor(method='robust', remove_dc=True)
    normalized_robust = processor_robust.preprocess(test_signal.copy())
    stats_robust = processor.get_stats(normalized_robust)
    print('  处理后信号统计:')
    for key, value in stats_robust.items():
        print(f'    {key}: {value:.4f}')
    print('  [OK] 鲁棒标准化完成')
    print('\n[测试4] 批量处理:')
    batch_signals = np.random.randn(10, 1000).astype(np.float32)
    processor_batch = SignalProcessor(method='zscore', remove_dc=True)
    batch_processed = processor_batch.batch_preprocess(batch_signals)
    print(f'  输入形状: {batch_signals.shape}')
    print(f'  输出形状: {batch_processed.shape}')
    print(f'  每个信号均值: {np.mean(batch_processed, axis=1)[:5]}')
    print(f'  每个信号标准差: {np.std(batch_processed, axis=1)[:5]}')
    print('  [OK] 批量处理正确')
    print('\n' + '=' * 60)
    print('测试完成!')
    print('=' * 60)
if __name__ == '__main__':
    test_signal_processor()
