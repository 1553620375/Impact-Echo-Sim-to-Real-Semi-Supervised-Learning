#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""原始冲击回波信号域统计分析脚本。"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CODE_ROOT = PROJECT_ROOT / 'code'
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from core.h5_reader import H5Reader
from utils.raw_signal_analysis import (
    REAL_TARGET_DURATION_MS,
    REAL_TARGET_RATE,
    RawSignalFeatureCacheManager,
    build_comparable_view,
    domain_classifier_metrics,
    extract_ie_signal_features,
    flatten_cached_payload,
    numeric_feature_columns,
    pairwise_feature_tests,
    read_signal_record,
    representative_signal_bundle,
    save_json,
    summarize_groups,
    top_effect_features,
)

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger(__name__)

DOMAIN_GROUPS = (
    ('simulate', 'train', 'simulate', True),
    ('real_label', 'train', 'real', True),
    ('real_unlabel', 'train', 'real', False),
    ('real_test', 'test', 'real', True),
)
DOMAIN_PAIRS = (
    ('simulate', 'real_label'),
    ('simulate', 'real_test'),
    ('real_label', 'real_unlabel'),
    ('real_label', 'real_test'),
    ('real_unlabel', 'real_test'),
)
PLOT_FEATURES = (
    'native_peak_abs_amplitude',
    'native_impact_shift_ms',
    'aligned_peak_abs_amplitude',
    'aligned_envelope_decay_50_ms',
    'aligned_dominant_freq_hz',
    'aligned_spectral_centroid_hz',
)


def parse_args():
    parser = argparse.ArgumentParser(description='Raw IE signal domain statistics analysis')
    parser.add_argument('--data_root', type=str, default=str(PROJECT_ROOT))
    parser.add_argument('--exp_root', type=str, default=str(PROJECT_ROOT / 'experiments' / '12_domain_audit' / 'raw_signal_statistics'))
    parser.add_argument('--run_name', type=str, default='main')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--cache_root', type=str, default='dataset_cache')
    parser.add_argument('--disable_cache', action='store_true')
    parser.add_argument('--force_recompute', action='store_true')
    parser.add_argument('--max_files_per_group', type=int, default=None)
    parser.add_argument('--representatives_per_group', type=int, default=2)
    return parser.parse_args()


def collect_group_files(data_root: str, max_files_per_group: int | None = None) -> Dict[str, List[Path]]:
    reader = H5Reader(data_root)
    grouped: Dict[str, List[Path]] = {}
    for domain_name, subset, source, labeled in DOMAIN_GROUPS:
        files = reader.collect_files(subset=subset, source=source, labeled=labeled)
        if max_files_per_group is not None:
            files = files[:max_files_per_group]
        grouped[domain_name] = list(files)
        logger.info('%s -> %d files', domain_name, len(files))
    return grouped


def build_feature_table(
    grouped_files: Dict[str, Sequence[Path]],
    cache_manager: RawSignalFeatureCacheManager | None,
    force_recompute: bool = False,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    rows: List[Dict] = []
    cache_stats = {'hits': 0, 'misses': 0}

    for domain_name, _, _, labeled in DOMAIN_GROUPS:
        files = grouped_files[domain_name]
        for file_path in tqdm(files, desc=f'Extract {domain_name}', leave=False):
            if cache_manager is not None and not force_recompute and cache_manager.exists(file_path):
                payload = cache_manager.load(file_path)
            else:
                record = read_signal_record(file_path, domain_name=domain_name, labeled=labeled)
                if cache_manager is None:
                    impact_time_us = record['impact_time_us']
                    native_features = extract_ie_signal_features(
                        record['signal'],
                        int(record['sample_rate']),
                        impact_time_us,
                        view_name='native',
                    )
                    aligned_signal, aligned_rate = build_comparable_view(
                        record['signal'],
                        int(record['sample_rate']),
                        target_rate=REAL_TARGET_RATE,
                        target_duration_ms=REAL_TARGET_DURATION_MS,
                    )
                    aligned_features = extract_ie_signal_features(
                        aligned_signal,
                        aligned_rate,
                        impact_time_us,
                        view_name='aligned',
                    )
                    payload = {
                        'metadata': {key: value for key, value in record.items() if key != 'signal'},
                        'features': {
                            'native': native_features,
                            'aligned': aligned_features,
                        },
                    }
                else:
                    payload = cache_manager.extract_or_load(record, force_recompute=force_recompute)
            rows.append(flatten_cached_payload(payload))

    if cache_manager is not None:
        cache_stats['hits'] = cache_manager.hits
        cache_stats['misses'] = cache_manager.misses

    frame = pd.DataFrame(rows)
    frame['is_real'] = frame['source_family'] == 'real'
    frame['has_label'] = frame['labeled'].astype(bool)
    return frame, cache_stats


def build_group_tables(frame: pd.DataFrame, seed: int) -> Dict[str, pd.DataFrame]:
    native_cols = numeric_feature_columns(frame, 'native_')
    aligned_cols = numeric_feature_columns(frame, 'aligned_')

    domain_stats = pd.concat([
        summarize_groups(frame, ['domain_name'], native_cols).assign(view='native'),
        summarize_groups(frame, ['domain_name'], aligned_cols).assign(view='aligned'),
    ], ignore_index=True)

    labeled_frame = frame[frame['class_name'].notna()].copy()
    class_domain_stats = pd.concat([
        summarize_groups(labeled_frame, ['domain_name', 'class_name'], native_cols).assign(view='native'),
        summarize_groups(labeled_frame, ['domain_name', 'class_name'], aligned_cols).assign(view='aligned'),
    ], ignore_index=True)

    boundary_frame = frame[frame['boundary_condition'] >= 0].copy()
    ei_domain_stats = pd.concat([
        summarize_groups(boundary_frame, ['domain_name', 'boundary_condition'], native_cols).assign(view='native'),
        summarize_groups(boundary_frame, ['domain_name', 'boundary_condition'], aligned_cols).assign(view='aligned'),
    ], ignore_index=True)

    tests = []
    for view_name, feature_cols in [('native', native_cols), ('aligned', aligned_cols)]:
        test_frame = pairwise_feature_tests(frame, 'domain_name', feature_cols, DOMAIN_PAIRS)
        if not test_frame.empty:
            test_frame['view'] = view_name
            tests.append(test_frame)
    significance_tests = pd.concat(tests, ignore_index=True) if tests else pd.DataFrame()

    classifier_metrics = {
        'native': domain_classifier_metrics(frame, native_cols, DOMAIN_PAIRS, seed=seed),
        'aligned': domain_classifier_metrics(frame, aligned_cols, DOMAIN_PAIRS, seed=seed),
    }
    return {
        'domain_stats': domain_stats,
        'class_domain_stats': class_domain_stats,
        'ei_domain_stats': ei_domain_stats,
        'significance_tests': significance_tests,
        'classifier_metrics': classifier_metrics,
        'native_cols': pd.DataFrame({'feature': native_cols}),
        'aligned_cols': pd.DataFrame({'feature': aligned_cols}),
    }


def plot_representatives(
    grouped_files: Dict[str, Sequence[Path]],
    cache_manager: RawSignalFeatureCacheManager,
    out_path: Path,
    representatives_per_group: int,
) -> None:
    bundles: List[Dict] = []
    for domain_name, _, _, labeled in DOMAIN_GROUPS:
        selected = list(grouped_files[domain_name])[:representatives_per_group]
        bundles.extend(representative_signal_bundle(selected, domain_name, labeled, cache_manager))

    if not bundles:
        return

    fig, axes = plt.subplots(len(bundles), 2, figsize=(12, max(4, 2.6 * len(bundles))), squeeze=False)
    for row_idx, bundle in enumerate(bundles):
        native_axis = axes[row_idx, 0]
        aligned_axis = axes[row_idx, 1]

        native_time = np.arange(bundle['native_signal'].shape[0]) / float(bundle['native_rate']) * 1e3
        aligned_time = np.arange(bundle['aligned_signal'].shape[0]) / float(bundle['aligned_rate']) * 1e3

        native_axis.plot(native_time, bundle['native_signal'], linewidth=0.9)
        native_axis.axvline(bundle['native_t0_ms'], color='r', linestyle='--', linewidth=0.9)
        native_axis.set_title(f"{bundle['domain_name']} | {bundle['class_name']} | native")
        native_axis.set_xlabel('Time (ms)')
        native_axis.set_ylabel('Amplitude')

        aligned_axis.plot(aligned_time, bundle['aligned_signal'], linewidth=0.9)
        aligned_axis.axvline(bundle['aligned_t0_ms'], color='r', linestyle='--', linewidth=0.9)
        aligned_axis.set_title(f"{bundle['domain_name']} | {bundle['class_name']} | aligned")
        aligned_axis.set_xlabel('Time (ms)')
        aligned_axis.set_ylabel('Amplitude')

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close(fig)


def plot_feature_boxplots(frame: pd.DataFrame, out_path: Path) -> None:
    available = [feature for feature in PLOT_FEATURES if feature in frame.columns]
    if not available:
        return

    fig, axes = plt.subplots(len(available), 1, figsize=(10, 3.2 * len(available)), squeeze=False)
    domain_order = [group[0] for group in DOMAIN_GROUPS]

    for axis, feature in zip(axes.ravel(), available):
        grouped_data = []
        for domain_name in domain_order:
            values = pd.to_numeric(frame.loc[frame['domain_name'] == domain_name, feature], errors='coerce').dropna()
            grouped_data.append(values.to_numpy(dtype=np.float64))
        axis.boxplot(grouped_data, tick_labels=domain_order, showfliers=False)
        axis.set_title(feature)
        axis.tick_params(axis='x', rotation=20)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close(fig)


def plot_kde_like_hist(frame: pd.DataFrame, out_path: Path) -> None:
    available = [feature for feature in PLOT_FEATURES[:4] if feature in frame.columns]
    if not available:
        return

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), squeeze=False)
    domain_order = [group[0] for group in DOMAIN_GROUPS]

    for axis, feature in zip(axes.ravel(), available):
        for domain_name in domain_order:
            values = pd.to_numeric(frame.loc[frame['domain_name'] == domain_name, feature], errors='coerce').dropna().to_numpy(dtype=np.float64)
            if values.size == 0:
                continue
            axis.hist(values, bins=30, density=True, alpha=0.35, label=domain_name)
        axis.set_title(feature)
        axis.legend(fontsize=8)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close(fig)


def build_summary(
    frame: pd.DataFrame,
    grouped_tables: Dict[str, pd.DataFrame],
    cache_stats: Dict[str, int],
    args,
) -> Dict:
    significance = grouped_tables['significance_tests']
    top_native = top_effect_features(significance[significance['view'] == 'native'], 'simulate', 'real_test', top_k=8) if not significance.empty else []
    top_aligned = top_effect_features(significance[significance['view'] == 'aligned'], 'simulate', 'real_test', top_k=8) if not significance.empty else []

    group_counts = {
        domain_name: int(frame[frame['domain_name'] == domain_name].shape[0])
        for domain_name, _, _, _ in DOMAIN_GROUPS
    }

    return {
        'setup': {
            'seed': int(args.seed),
            'target_rate': REAL_TARGET_RATE,
            'target_duration_ms': REAL_TARGET_DURATION_MS,
            'max_files_per_group': args.max_files_per_group,
            'representatives_per_group': args.representatives_per_group,
        },
        'group_counts': group_counts,
        'cache': cache_stats,
        'classifier_metrics': grouped_tables['classifier_metrics'],
        'top_shifted_features': {
            'native_simulate_vs_real_test': top_native,
            'aligned_simulate_vs_real_test': top_aligned,
        },
    }


def run_raw_signal_domain_statistics(args) -> Dict:
    exp_dir = Path(args.exp_root) / args.run_name
    figures_dir = exp_dir / 'figures'
    exp_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    grouped_files = collect_group_files(args.data_root, args.max_files_per_group)
    cache_manager = None if args.disable_cache else RawSignalFeatureCacheManager(
        data_root=args.data_root,
        cache_root=args.cache_root,
    )

    frame, cache_stats = build_feature_table(
        grouped_files=grouped_files,
        cache_manager=cache_manager,
        force_recompute=args.force_recompute,
    )

    frame.to_csv(exp_dir / 'feature_table.csv', index=False)
    grouped_tables = build_group_tables(frame, seed=args.seed)
    grouped_tables['domain_stats'].to_csv(exp_dir / 'domain_stats.csv', index=False)
    grouped_tables['class_domain_stats'].to_csv(exp_dir / 'class_domain_stats.csv', index=False)
    grouped_tables['ei_domain_stats'].to_csv(exp_dir / 'ei_domain_stats.csv', index=False)
    grouped_tables['significance_tests'].to_csv(exp_dir / 'significance_tests.csv', index=False)
    grouped_tables['native_cols'].to_csv(exp_dir / 'native_feature_columns.csv', index=False)
    grouped_tables['aligned_cols'].to_csv(exp_dir / 'aligned_feature_columns.csv', index=False)
    save_json(exp_dir / 'domain_classifier_metrics.json', grouped_tables['classifier_metrics'])

    if cache_manager is not None:
        plot_representatives(grouped_files, cache_manager, figures_dir / 'representative_waveforms.png', args.representatives_per_group)
    plot_feature_boxplots(frame, figures_dir / 'feature_boxplots.png')
    plot_kde_like_hist(frame, figures_dir / 'feature_histograms.png')

    summary = build_summary(frame, grouped_tables, cache_stats, args)
    save_json(exp_dir / 'summary.json', summary)
    logger.info('Raw signal domain statistics completed: %s', exp_dir)
    return summary


def main():
    args = parse_args()
    run_raw_signal_domain_statistics(args)


if __name__ == '__main__':
    main()
