import numpy as np
import pywt
from typing import Tuple, Optional
import logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class MorletWaveletTransform:
    WAVELET_NAME = 'cmor1.5-1.0'
    MIN_FREQ = 1000
    MAX_FREQ = 30000
    N_FREQS = 224

    def __init__(self, wavelet: str=WAVELET_NAME, n_freqs: int=N_FREQS, min_freq: float=MIN_FREQ, max_freq: float=MAX_FREQ):
        self.wavelet = wavelet
        self.n_freqs = n_freqs
        self.min_freq = min_freq
        self.max_freq = max_freq
        self.frequencies = np.geomspace(min_freq, max_freq, num=n_freqs)
        logger.info(f'MorletWaveletTransform初始化: {wavelet}, 频率范围: {min_freq / 1000:.1f}-{max_freq / 1000:.1f}kHz, 分辨率: {n_freqs}')

    def transform(self, signal: np.ndarray, sample_rate: int) -> np.ndarray:
        signal_length = len(signal)
        if signal_length not in [1024, 10240]:
            logger.warning(f'未知信号长度: {signal_length}，预期1024或10240')
        scales = pywt.frequency2scale(self.wavelet, self.frequencies) * sample_rate
        try:
            coefficients, _ = pywt.cwt(signal, scales, self.wavelet, sampling_period=1.0 / sample_rate, method='fft')
        except Exception as e:
            logger.error(f'CWT变换失败: {e}')
            raise
        return coefficients.astype(np.complex64)

    def get_amplitude_spectrum(self, coefficients: np.ndarray) -> np.ndarray:
        return np.abs(coefficients).astype(np.float32)

    def get_energy_spectrum(self, coefficients: np.ndarray) -> np.ndarray:
        return self.get_amplitude_spectrum(coefficients)

    def get_power_spectrum(self, coefficients: np.ndarray) -> np.ndarray:
        return (np.abs(coefficients) ** 2).astype(np.float32)

    def get_log_power_spectrum(self, coefficients: np.ndarray) -> np.ndarray:
        return np.log1p(np.abs(coefficients) ** 2).astype(np.float32)

    def transform_with_energy(self, signal: np.ndarray, sample_rate: int) -> np.ndarray:
        coefficients = self.transform(signal, sample_rate)
        energy = self.get_energy_spectrum(coefficients)
        return energy

    def get_frequencies(self) -> np.ndarray:
        return self.frequencies.copy()

    def get_frequency_info(self) -> dict:
        return {'min_freq': self.min_freq, 'max_freq': self.max_freq, 'n_freqs': self.n_freqs, 'frequencies': self.frequencies.copy()}

    def batch_transform(self, signals: np.ndarray, sample_rate: int) -> np.ndarray:
        batch_size = signals.shape[0]
        signal_length = signals.shape[1]
        energies = np.zeros((batch_size, self.n_freqs, signal_length), dtype=np.float32)
        for i in range(batch_size):
            energies[i] = self.transform_with_energy(signals[i], sample_rate)
        return energies

def test_wavelet_transform():
    print('=' * 60)
    print('Morlet小波变换测试')
    print('=' * 60)
    cwt = MorletWaveletTransform()
    print('\n[测试1] 模拟数据变换:')
    print('  生成测试信号（含多频成分）...')
    sample_rate_sim = 1000000
    t_sim = np.arange(10240) / sample_rate_sim
    signal_sim = (np.sin(2 * np.pi * 5000 * t_sim) + 0.5 * np.sin(2 * np.pi * 10000 * t_sim) + 0.3 * np.sin(2 * np.pi * 20000 * t_sim)).astype(np.float32)
    print(f'  信号长度: {len(signal_sim)}')
    print(f'  采样率: {sample_rate_sim} Hz')
    energy_sim = cwt.transform_with_energy(signal_sim, sample_rate_sim)
    print(f'  输出形状: {energy_sim.shape} (预期: (224, 10240))')
    print(f'  能量范围: [{energy_sim.min():.4f}, {energy_sim.max():.4f}]')
    print(f'  频率范围: {cwt.frequencies[0] / 1000:.1f} - {cwt.frequencies[-1] / 1000:.1f} kHz')
    assert energy_sim.shape == (224, 10240), '模拟数据输出形状错误'
    print('  [OK] 模拟数据变换正确')
    print('\n[测试2] 真实数据变换:')
    sample_rate_real = 125000
    t_real = np.arange(1024) / sample_rate_real
    signal_real = (np.sin(2 * np.pi * 5000 * t_real) + 0.5 * np.sin(2 * np.pi * 15000 * t_real)).astype(np.float32)
    print(f'  信号长度: {len(signal_real)}')
    print(f'  采样率: {sample_rate_real} Hz')
    energy_real = cwt.transform_with_energy(signal_real, sample_rate_real)
    print(f'  输出形状: {energy_real.shape} (预期: (224, 1024))')
    print(f'  能量范围: [{energy_real.min():.4f}, {energy_real.max():.4f}]')
    assert energy_real.shape == (224, 1024), '真实数据输出形状错误'
    print('  [OK] 真实数据变换正确')
    print('\n[测试3] 频率分辨率验证:')
    freq_info = cwt.get_frequency_info()
    print(f"  频率点数: {freq_info['n_freqs']}")
    print(f"  最小频率: {freq_info['min_freq'] / 1000:.1f} kHz")
    print(f"  最大频率: {freq_info['max_freq'] / 1000:.1f} kHz")
    print(f"  前5个频率: {freq_info['frequencies'][:5] / 1000}")
    print(f"  后5个频率: {freq_info['frequencies'][-5:] / 1000}")
    print('\n[测试4] 批量变换:')
    batch_signals = np.random.randn(5, 1024).astype(np.float32)
    batch_energies = cwt.batch_transform(batch_signals, sample_rate_real)
    print(f'  输入形状: {batch_signals.shape}')
    print(f'  输出形状: {batch_energies.shape}')
    print(f'  预期形状: (5, 224, 1024)')
    assert batch_energies.shape == (5, 224, 1024), '批量变换输出形状错误'
    print('  [OK] 批量变换正确')
    print('\n[测试5] 计算效率测试:')
    import time
    start = time.time()
    for _ in range(10):
        _ = cwt.transform_with_energy(signal_sim, sample_rate_sim)
    time_sim = (time.time() - start) / 10
    print(f'  模拟数据(10240点): {time_sim * 1000:.2f} ms/次')
    start = time.time()
    for _ in range(10):
        _ = cwt.transform_with_energy(signal_real, sample_rate_real)
    time_real = (time.time() - start) / 10
    print(f'  真实数据(1024点): {time_real * 1000:.2f} ms/次')
    print('\n' + '=' * 60)
    print('测试完成!')
    print('=' * 60)
if __name__ == '__main__':
    test_wavelet_transform()
