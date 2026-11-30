#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""原始冲击回波信号域统计分析工具。"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import h5py
import numpy as np
import pandas as pd
from scipy.signal import find_peaks, hilbert, resample_poly, welch
from scipy.stats import kurtosis, mannwhitneyu, skew
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from core.h5_reader import CLASS_NAMES, CLASS_TO_IDX, DEFECT_TO_CLASS

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

REAL_TARGET_RATE = 125_000
REAL_TARGET_DURATION_MS = 8.192
DEFAULT_FREQ_BANDS = (
    ('band_1_5khz', 1_000.0, 5_000.0),
    ('band_5_10khz', 5_000.0, 10_000.0),
    ('band_10_20khz', 10_000.0, 20_000.0),
    ('band_20_30khz', 20_000.0, 30_000.0),
)
DEFAULT_KEY_FEATURES = (
    'impact_detected_ms',
    'impact_shift_ms',
    'peak_abs_amplitude',
    'pre_noise_rms',
    'w1_energy',
    'w2_energy',
    'w3_energy',
    'w2_over_w1_energy',
    'w3_over_w2_energy',
    'envelope_decay_50_ms',
    'envelope_decay_90_ms',
    'envelope_log_slope',
    'dominant_freq_hz',
    'spectral_centroid_hz',
    'spectral_bandwidth_hz',
    'spectral_entropy',
    'autocorr_peak_lag_ms',
    'autocorr_peak_value',
)


def _safe_float(value: Any, default: float = float('nan')) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _to_jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _to_jsonable(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def _safe_div(num: float, denom: float) -> float:
    if not np.isfinite(denom) or abs(denom) < 1e-12:
        return float('nan')
    return float(num / denom)


def _mean_square(signal: np.ndarray) -> float:
    if signal.size == 0:
        return float('nan')
    return float(np.mean(np.square(signal.astype(np.float64))))


def _rms(signal: np.ndarray) -> float:
    value = _mean_square(signal)
    return float(math.sqrt(value)) if np.isfinite(value) else float('nan')


def _window(signal: np.ndarray, start_idx: int, end_idx: int) -> np.ndarray:
    n = signal.shape[0]
    start = max(0, min(int(start_idx), n))
    end = max(start, min(int(end_idx), n))
    return signal[start:end]


def _ms_to_samples(duration_ms: float, sample_rate: int) -> int:
    return max(int(round(duration_ms * 1e-3 * sample_rate)), 1)


def _samples_to_ms(index: int, sample_rate: int) -> float:
    return float(index) / float(sample_rate) * 1e3


def infer_class_name(defect_type: str, labeled: bool) -> Optional[str]:
    if not labeled:
        return None
    for base_type, mapped in DEFECT_TO_CLASS.items():
        if str(defect_type).startswith(base_type):
            return mapped
    return None


def read_signal_record(file_path: str | Path, domain_name: str, labeled: bool) -> Dict[str, Any]:
    file_path = Path(file_path)
    with h5py.File(file_path, 'r') as handle:
        signal = handle['signal']['acc_y'][:].astype(np.float32)
        metadata = dict(handle['metadata'].attrs)

    defect_type = str(metadata.get('defect_type', 'Unknown'))
    class_name = infer_class_name(defect_type, labeled)
    class_idx = CLASS_TO_IDX[class_name] if class_name is not None else None

    boundary_value = metadata.get('boundary_condition', -1)
    try:
        boundary_condition = int(boundary_value)
    except (TypeError, ValueError):
        boundary_condition = -1

    sample_rate = int(metadata.get('sampling_rate_Hz', 0))
    impact_force = _safe_float(metadata.get('impact_force_N', float('nan')))
    impact_time_us = _safe_float(metadata.get('impact_time_us', float('nan')))

    return {
        'file_path': str(file_path),
        'file_name': file_path.name,
        'domain_name': domain_name,
        'source_family': 'simulate' if domain_name == 'simulate' else 'real',
        'labeled': bool(labeled),
        'signal': signal,
        'signal_length': int(signal.shape[0]),
        'sample_rate': sample_rate,
        'sample_duration_ms': float(signal.shape[0] / float(sample_rate) * 1e3) if sample_rate > 0 else float('nan'),
        'defect_type': defect_type,
        'class_name': class_name,
        'class_idx': class_idx,
        'boundary_condition': boundary_condition,
        'impact_force': impact_force,
        'impact_time_us': impact_time_us,
    }


def build_comparable_view(
    signal: np.ndarray,
    sample_rate: int,
    target_rate: int = REAL_TARGET_RATE,
    target_duration_ms: float = REAL_TARGET_DURATION_MS,
) -> Tuple[np.ndarray, int]:
    target_length = int(round(target_duration_ms * 1e-3 * target_rate))
    keep_length = int(round(target_duration_ms * 1e-3 * sample_rate))
    clipped = signal[: min(signal.shape[0], keep_length)].astype(np.float32)

    if sample_rate == target_rate:
        if clipped.shape[0] < target_length:
            clipped = np.pad(clipped, (0, target_length - clipped.shape[0]), mode='constant')
        elif clipped.shape[0] > target_length:
            clipped = clipped[:target_length]
        return clipped.astype(np.float32), target_rate

    gcd = math.gcd(int(sample_rate), int(target_rate))
    up = target_rate // gcd
    down = sample_rate // gcd
    resampled = resample_poly(clipped.astype(np.float64), up=up, down=down).astype(np.float32)

    if resampled.shape[0] < target_length:
        resampled = np.pad(resampled, (0, target_length - resampled.shape[0]), mode='constant')
    elif resampled.shape[0] > target_length:
        resampled = resampled[:target_length]
    return resampled.astype(np.float32), target_rate


def detect_impact_index(
    signal: np.ndarray,
    sample_rate: int,
    impact_time_us: Optional[float],
) -> int:
    n = signal.shape[0]
    if n == 0 or sample_rate <= 0:
        return 0

    derivative = np.abs(np.diff(signal, prepend=signal[0])).astype(np.float64)
    smooth_window = max(int(round(sample_rate * 0.00008)), 3)
    kernel = np.ones(smooth_window, dtype=np.float64) / float(smooth_window)
    energy = np.convolve(derivative, kernel, mode='same')

    if impact_time_us is not None and np.isfinite(impact_time_us):
        center = int(round(float(impact_time_us) * 1e-6 * sample_rate))
        left = max(0, center - int(round(sample_rate * 0.0006)))
        right = min(n, center + int(round(sample_rate * 0.0010)))
    else:
        left = 0
        right = min(n, int(round(sample_rate * 0.0020)))

    if right - left < 8:
        left = 0
        right = min(n, max(int(round(sample_rate * 0.0020)), 8))

    local = energy[left:right]
    if local.size == 0:
        return 0

    baseline_right = max(1, min(local.size // 3, max(1, center - left) if 'center' in locals() else local.size // 3))
    baseline = local[:baseline_right]
    threshold = float(np.mean(baseline) + 4.0 * np.std(baseline))
    crossings = np.flatnonzero(local > threshold)
    if crossings.size > 0:
        return int(left + crossings[0])
    return int(left + np.argmax(local))


def _envelope(signal: np.ndarray) -> np.ndarray:
    if signal.size == 0:
        return np.zeros(0, dtype=np.float32)
    analytic = hilbert(signal.astype(np.float64))
    return np.abs(analytic).astype(np.float32)


def _first_below(signal: np.ndarray, threshold: float) -> Optional[int]:
    indices = np.flatnonzero(signal <= threshold)
    if indices.size == 0:
        return None
    return int(indices[0])


def _spectral_features(signal: np.ndarray, sample_rate: int) -> Dict[str, float]:
    if signal.size < 8 or sample_rate <= 0:
        result = {
            'dominant_freq_hz': float('nan'),
            'spectral_centroid_hz': float('nan'),
            'spectral_bandwidth_hz': float('nan'),
            'spectral_entropy': float('nan'),
        }
        for band_name, _, _ in DEFAULT_FREQ_BANDS:
            result[band_name] = float('nan')
        return result

    nperseg = min(256, signal.size)
    freqs, psd = welch(signal.astype(np.float64), fs=sample_rate, nperseg=nperseg)
    psd = np.maximum(psd, 0.0)
    total_power = float(np.trapz(psd, freqs))
    if total_power < 1e-16:
        total_power = float('nan')

    peak_idx = int(np.argmax(psd))
    dominant_freq = float(freqs[peak_idx])
    centroid = float(np.sum(freqs * psd) / np.sum(psd)) if np.sum(psd) > 0 else float('nan')
    bandwidth = float(
        math.sqrt(np.sum(np.square(freqs - centroid) * psd) / np.sum(psd))
    ) if np.sum(psd) > 0 and np.isfinite(centroid) else float('nan')

    prob = psd / np.sum(psd) if np.sum(psd) > 0 else np.zeros_like(psd)
    spectral_entropy = float(-np.sum(prob * np.log(prob + 1e-12)) / np.log(prob.size)) if prob.size > 1 else float('nan')

    result = {
        'dominant_freq_hz': dominant_freq,
        'spectral_centroid_hz': centroid,
        'spectral_bandwidth_hz': bandwidth,
        'spectral_entropy': spectral_entropy,
    }
    for band_name, f_low, f_high in DEFAULT_FREQ_BANDS:
        mask = (freqs >= f_low) & (freqs < f_high)
        band_power = float(np.trapz(psd[mask], freqs[mask])) if int(mask.sum()) > 1 else 0.0
        result[band_name] = _safe_div(band_power, total_power)
    return result


def _autocorr_features(signal: np.ndarray, sample_rate: int) -> Dict[str, float]:
    if signal.size < 16 or sample_rate <= 0:
        return {
            'autocorr_peak_lag_ms': float('nan'),
            'autocorr_peak_value': float('nan'),
        }

    centered = signal.astype(np.float64) - float(np.mean(signal))
    autocorr = np.correlate(centered, centered, mode='full')[signal.size - 1:]
    if autocorr[0] <= 0:
        return {
            'autocorr_peak_lag_ms': float('nan'),
            'autocorr_peak_value': float('nan'),
        }
    autocorr = autocorr / autocorr[0]
    min_lag = max(int(round(sample_rate * 0.00005)), 1)
    max_lag = min(int(round(sample_rate * 0.0025)), autocorr.size - 1)
    if max_lag <= min_lag:
        return {
            'autocorr_peak_lag_ms': float('nan'),
            'autocorr_peak_value': float('nan'),
        }

    peaks, _ = find_peaks(autocorr[min_lag:max_lag])
    if peaks.size == 0:
        return {
            'autocorr_peak_lag_ms': float('nan'),
            'autocorr_peak_value': float('nan'),
        }

    best = int(peaks[np.argmax(autocorr[min_lag:max_lag][peaks])]) + min_lag
    return {
        'autocorr_peak_lag_ms': _samples_to_ms(best, sample_rate),
        'autocorr_peak_value': float(autocorr[best]),
    }


def extract_ie_signal_features(
    signal: np.ndarray,
    sample_rate: int,
    impact_time_us: Optional[float],
    view_name: str,
) -> Dict[str, float]:
    signal = signal.astype(np.float32)
    impact_idx = detect_impact_index(signal, sample_rate, impact_time_us)
    impact_meta_ms = float(impact_time_us) * 1e-3 if impact_time_us is not None and np.isfinite(impact_time_us) else float('nan')
    impact_detected_ms = _samples_to_ms(impact_idx, sample_rate)
    impact_shift_ms = impact_detected_ms - impact_meta_ms if np.isfinite(impact_meta_ms) else float('nan')

    w0_start = impact_idx - _ms_to_samples(0.40, sample_rate)
    w0_end = impact_idx
    w1_start = impact_idx
    w1_end = impact_idx + _ms_to_samples(0.40, sample_rate)
    w2_start = impact_idx + _ms_to_samples(0.40, sample_rate)
    w2_end = impact_idx + _ms_to_samples(2.00, sample_rate)
    w3_start = impact_idx + _ms_to_samples(2.00, sample_rate)
    w3_end = signal.shape[0]

    w0 = _window(signal, w0_start, w0_end)
    w1 = _window(signal, w1_start, w1_end)
    w2 = _window(signal, w2_start, w2_end)
    w3 = _window(signal, w3_start, w3_end)
    post = _window(signal, impact_idx, signal.shape[0])

    peak_abs = float(np.max(np.abs(post))) if post.size else float('nan')
    peak_local_idx = int(np.argmax(np.abs(post))) if post.size else 0
    peak_latency_ms = _samples_to_ms(peak_local_idx, sample_rate) if post.size else float('nan')
    peak_value = float(post[peak_local_idx]) if post.size else float('nan')

    derivative = np.diff(post.astype(np.float64), prepend=post[0] if post.size else 0.0)
    max_rise_slope = float(np.max(np.abs(derivative)) * sample_rate) if derivative.size else float('nan')

    envelope = _envelope(post)
    env_peak = float(np.max(envelope)) if envelope.size else float('nan')
    env_50_idx = _first_below(envelope, env_peak * 0.5) if np.isfinite(env_peak) else None
    env_10_idx = _first_below(envelope, env_peak * 0.1) if np.isfinite(env_peak) else None
    decay_50_ms = _samples_to_ms(env_50_idx, sample_rate) if env_50_idx is not None else float('nan')
    decay_90_ms = _samples_to_ms(env_10_idx, sample_rate) if env_10_idx is not None else float('nan')

    fit_start = _ms_to_samples(0.40, sample_rate)
    fit_signal = envelope[fit_start:]
    positive_idx = np.flatnonzero(fit_signal > 1e-8)
    if positive_idx.size >= 8:
        times = positive_idx.astype(np.float64) / float(sample_rate)
        log_env = np.log(fit_signal[positive_idx].astype(np.float64))
        slope = float(np.polyfit(times, log_env, deg=1)[0])
    else:
        slope = float('nan')

    features = {
        'view_name': view_name,
        'sample_duration_ms': float(signal.shape[0] / float(sample_rate) * 1e3),
        'impact_meta_ms': impact_meta_ms,
        'impact_detected_ms': impact_detected_ms,
        'impact_shift_ms': impact_shift_ms,
        'effective_w0_ms': float(w0.shape[0] / float(sample_rate) * 1e3),
        'effective_w1_ms': float(w1.shape[0] / float(sample_rate) * 1e3),
        'effective_w2_ms': float(w2.shape[0] / float(sample_rate) * 1e3),
        'effective_w3_ms': float(w3.shape[0] / float(sample_rate) * 1e3),
        'mean': float(np.mean(signal)),
        'std': float(np.std(signal)),
        'rms': _rms(signal),
        'median': float(np.median(signal)),
        'iqr': float(np.percentile(signal, 75) - np.percentile(signal, 25)),
        'skewness': float(skew(signal.astype(np.float64), bias=False)) if signal.size > 2 else float('nan'),
        'kurtosis': float(kurtosis(signal.astype(np.float64), fisher=False, bias=False)) if signal.size > 3 else float('nan'),
        'zero_crossing_rate': float(np.mean(signal[:-1] * signal[1:] < 0)) if signal.size > 1 else float('nan'),
        'pre_noise_rms': _rms(w0),
        'peak_value': peak_value,
        'peak_abs_amplitude': peak_abs,
        'peak_latency_ms': peak_latency_ms,
        'max_rise_slope': max_rise_slope,
        'w1_energy': _mean_square(w1),
        'w2_energy': _mean_square(w2),
        'w3_energy': _mean_square(w3),
        'w2_over_w1_energy': _safe_div(_mean_square(w2), _mean_square(w1)),
        'w3_over_w2_energy': _safe_div(_mean_square(w3), _mean_square(w2)),
        'crest_factor_w1': _safe_div(float(np.max(np.abs(w1))) if w1.size else float('nan'), _rms(w1)),
        'envelope_peak': env_peak,
        'envelope_decay_50_ms': decay_50_ms,
        'envelope_decay_90_ms': decay_90_ms,
        'envelope_log_slope': slope,
    }
    features.update(_autocorr_features(w2 if w2.size >= 16 else post, sample_rate))
    features.update(_spectral_features(post, sample_rate))
    return features


class RawSignalFeatureCacheManager:
    """单样本原始信号特征缓存。"""

    def __init__(
        self,
        data_root: str,
        cache_root: Optional[str] = None,
        namespace: str = 'raw_signal_analysis',
        version: str = 'v1',
        target_rate: int = REAL_TARGET_RATE,
        target_duration_ms: float = REAL_TARGET_DURATION_MS,
    ):
        self.data_root = Path(data_root).resolve()
        self.namespace = namespace
        self.version = version
        self.target_rate = int(target_rate)
        self.target_duration_ms = float(target_duration_ms)

        if cache_root is None:
            cache_root = self.data_root / 'dataset_cache'
        else:
            cache_root = Path(cache_root)
            if not cache_root.is_absolute():
                cache_root = self.data_root / cache_root

        self.cache_root = Path(cache_root).resolve()
        signature = f'{self.version}__rate-{self.target_rate}__dur-{self.target_duration_ms:.3f}ms'
        self.cache_dir = self.cache_root / self.namespace / signature
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.hits = 0
        self.misses = 0

    def _relative_key(self, file_path: str | Path) -> Path:
        file_path = Path(file_path).resolve()
        try:
            rel = file_path.relative_to(self.data_root)
        except ValueError:
            rel = Path(file_path.name)
        return rel.with_suffix('.json')

    def get_cache_path(self, file_path: str | Path) -> Path:
        return self.cache_dir / self._relative_key(file_path)

    def exists(self, file_path: str | Path) -> bool:
        return self.get_cache_path(file_path).exists()

    def load(self, file_path: str | Path) -> Dict[str, Any]:
        payload = json.loads(self.get_cache_path(file_path).read_text(encoding='utf-8'))
        self.hits += 1
        return payload

    def save(self, file_path: str | Path, payload: Dict[str, Any]) -> None:
        cache_path = self.get_cache_path(file_path)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(
            json.dumps(_to_jsonable(payload), ensure_ascii=False),
            encoding='utf-8',
        )
        self.misses += 1

    def extract_or_load(self, record: Dict[str, Any], force_recompute: bool = False) -> Dict[str, Any]:
        file_path = record['file_path']
        if not force_recompute and self.exists(file_path):
            return self.load(file_path)

        signal = record['signal']
        sample_rate = int(record['sample_rate'])
        impact_time_us = _safe_float(record.get('impact_time_us'), float('nan'))
        native_features = extract_ie_signal_features(signal, sample_rate, impact_time_us, view_name='native')
        aligned_signal, aligned_rate = build_comparable_view(
            signal,
            sample_rate,
            target_rate=self.target_rate,
            target_duration_ms=self.target_duration_ms,
        )
        aligned_features = extract_ie_signal_features(aligned_signal, aligned_rate, impact_time_us, view_name='aligned')

        payload = {
            'metadata': {
                key: value for key, value in record.items()
                if key != 'signal'
            },
            'features': {
                'native': native_features,
                'aligned': aligned_features,
            },
        }
        self.save(file_path, payload)
        return payload


def flatten_cached_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    record = dict(payload['metadata'])
    for view_name, features in payload['features'].items():
        for key, value in features.items():
            if key == 'view_name':
                continue
            record[f'{view_name}_{key}'] = value
    return record


def numeric_feature_columns(frame: pd.DataFrame, prefix: str) -> List[str]:
    return [
        column for column in frame.columns
        if column.startswith(prefix)
        and pd.api.types.is_numeric_dtype(frame[column])
        and not column.endswith('_idx')
    ]


def summarize_groups(frame: pd.DataFrame, group_cols: Sequence[str], feature_cols: Sequence[str]) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for group_values, group_frame in frame.groupby(list(group_cols), dropna=False):
        if not isinstance(group_values, tuple):
            group_values = (group_values,)
        base = {group_cols[i]: group_values[i] for i in range(len(group_cols))}
        for feature_name in feature_cols:
            values = pd.to_numeric(group_frame[feature_name], errors='coerce').dropna()
            if values.empty:
                continue
            rows.append({
                **base,
                'feature': feature_name,
                'count': int(values.shape[0]),
                'mean': float(values.mean()),
                'std': float(values.std(ddof=1)) if values.shape[0] > 1 else 0.0,
                'median': float(values.median()),
                'q25': float(values.quantile(0.25)),
                'q75': float(values.quantile(0.75)),
            })
    return pd.DataFrame(rows)


def cliffs_delta(x: Sequence[float], y: Sequence[float]) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.size == 0 or y.size == 0:
        return float('nan')
    diff = x[:, None] - y[None, :]
    return float((np.sum(diff > 0) - np.sum(diff < 0)) / (x.size * y.size))


def holm_correction(p_values: Sequence[float]) -> List[float]:
    indexed = sorted(enumerate(p_values), key=lambda item: item[1])
    m = len(indexed)
    corrected = [float('nan')] * m
    running_max = 0.0
    for rank, (original_idx, p_value) in enumerate(indexed, start=1):
        adjusted = min((m - rank + 1) * p_value, 1.0)
        running_max = max(running_max, adjusted)
        corrected[original_idx] = running_max
    return corrected


def pairwise_feature_tests(
    frame: pd.DataFrame,
    group_col: str,
    feature_cols: Sequence[str],
    group_pairs: Sequence[Tuple[str, str]],
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for left_group, right_group in group_pairs:
        pair_rows: List[Dict[str, Any]] = []
        left_frame = frame[frame[group_col] == left_group]
        right_frame = frame[frame[group_col] == right_group]
        for feature_name in feature_cols:
            left_values = pd.to_numeric(left_frame[feature_name], errors='coerce').dropna().to_numpy(dtype=np.float64)
            right_values = pd.to_numeric(right_frame[feature_name], errors='coerce').dropna().to_numpy(dtype=np.float64)
            if left_values.size < 3 or right_values.size < 3:
                continue
            stat, p_value = mannwhitneyu(left_values, right_values, alternative='two-sided')
            pair_rows.append({
                'left_group': left_group,
                'right_group': right_group,
                'feature': feature_name,
                'left_n': int(left_values.size),
                'right_n': int(right_values.size),
                'left_mean': float(np.mean(left_values)),
                'right_mean': float(np.mean(right_values)),
                'delta_mean': float(np.mean(left_values) - np.mean(right_values)),
                'mannwhitney_u': float(stat),
                'p_value': float(p_value),
                'cliffs_delta': cliffs_delta(left_values, right_values),
            })
        if pair_rows:
            corrected = holm_correction([row['p_value'] for row in pair_rows])
            for row, corrected_p in zip(pair_rows, corrected):
                row['p_value_holm'] = corrected_p
            rows.extend(pair_rows)
    return pd.DataFrame(rows)


def domain_classifier_metrics(
    frame: pd.DataFrame,
    feature_cols: Sequence[str],
    group_pairs: Sequence[Tuple[str, str]],
    group_col: str = 'domain_name',
    seed: int = 42,
) -> Dict[str, Dict[str, float]]:
    metrics: Dict[str, Dict[str, float]] = {}
    for left_group, right_group in group_pairs:
        subset = frame[frame[group_col].isin([left_group, right_group])].copy()
        if subset.empty:
            continue
        x_frame = subset.loc[:, feature_cols].copy()
        x_frame = x_frame.apply(pd.to_numeric, errors='coerce')
        valid_cols = [column for column in x_frame.columns if x_frame[column].notna().any()]
        if not valid_cols:
            continue
        x_frame = x_frame.loc[:, valid_cols]
        x_frame = x_frame.fillna(x_frame.median())
        subset = subset.loc[x_frame.index]
        if subset.empty:
            continue

        labels = subset[group_col].map({left_group: 0, right_group: 1}).to_numpy(dtype=np.int64)
        unique, counts = np.unique(labels, return_counts=True)
        if unique.size < 2 or int(np.min(counts)) < 2:
            continue

        x = x_frame.to_numpy(dtype=np.float32)
        x = StandardScaler().fit_transform(x)
        n_splits = min(5, int(np.min(counts)))
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        scores: List[float] = []
        for train_idx, test_idx in splitter.split(x, labels):
            clf = LogisticRegression(
                max_iter=2000,
                solver='lbfgs',
                class_weight='balanced',
                random_state=seed,
            )
            clf.fit(x[train_idx], labels[train_idx])
            scores.append(float(clf.score(x[test_idx], labels[test_idx])))

        metrics[f'{left_group}_vs_{right_group}'] = {
            'mean_accuracy': float(np.mean(scores)),
            'std_accuracy': float(np.std(scores)),
            'n_samples': int(subset.shape[0]),
            'n_features': int(x_frame.shape[1]),
        }
    return metrics


def top_effect_features(
    tests_frame: pd.DataFrame,
    left_group: str,
    right_group: str,
    top_k: int = 10,
) -> List[Dict[str, Any]]:
    if tests_frame.empty:
        return []
    subset = tests_frame[
        (tests_frame['left_group'] == left_group) &
        (tests_frame['right_group'] == right_group)
    ].copy()
    if subset.empty:
        return []
    subset['abs_cliffs_delta'] = subset['cliffs_delta'].abs()
    subset = subset.sort_values(['abs_cliffs_delta', 'p_value_holm'], ascending=[False, True]).head(top_k)
    return subset.to_dict(orient='records')


def save_json(path: str | Path, payload: Dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_to_jsonable(payload), indent=2, ensure_ascii=False),
        encoding='utf-8',
    )


def representative_signal_bundle(
    file_paths: Iterable[str | Path],
    domain_name: str,
    labeled: bool,
    cache_manager: RawSignalFeatureCacheManager,
) -> List[Dict[str, Any]]:
    bundles: List[Dict[str, Any]] = []
    for file_path in file_paths:
        record = read_signal_record(file_path, domain_name=domain_name, labeled=labeled)
        impact_time_us = _safe_float(record.get('impact_time_us'), float('nan'))
        native_features = extract_ie_signal_features(
            record['signal'],
            int(record['sample_rate']),
            impact_time_us,
            view_name='native',
        )
        aligned_signal, aligned_rate = build_comparable_view(
            record['signal'],
            int(record['sample_rate']),
            target_rate=cache_manager.target_rate,
            target_duration_ms=cache_manager.target_duration_ms,
        )
        bundles.append({
            'file_name': record['file_name'],
            'domain_name': record['domain_name'],
            'class_name': record['class_name'] or 'Unlabeled',
            'native_signal': record['signal'],
            'native_rate': int(record['sample_rate']),
            'native_t0_ms': native_features['impact_detected_ms'],
            'aligned_signal': aligned_signal,
            'aligned_rate': aligned_rate,
            'aligned_t0_ms': extract_ie_signal_features(
                aligned_signal,
                aligned_rate,
                impact_time_us,
                view_name='aligned',
            )['impact_detected_ms'],
        })
    return bundles
