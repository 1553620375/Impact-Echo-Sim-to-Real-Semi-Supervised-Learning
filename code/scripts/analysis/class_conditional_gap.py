#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""A2 类别条件域差分解分析脚本。"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.decomposition import IncrementalPCA

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CODE_ROOT = PROJECT_ROOT / 'code'
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from core.h5_reader import CLASS_NAMES, H5Reader
from core.image_cache import ImageCacheManager
from core.image_resize import SignalToImageProcessor
from utils.class_conditional_gap import (
    SPACE_DISPLAY_NAMES,
    build_class_gap_ranking,
    build_metric_summary_rows,
    pair_key,
    reduce_to_2d,
    repeated_balanced_pair_metrics,
    sample_balanced_projection_mask,
    save_json,
    save_overlap_heatmap,
)
from utils.raw_signal_analysis import (
    RawSignalFeatureCacheManager,
    flatten_cached_payload,
    infer_class_name,
    numeric_feature_columns,
    read_signal_record,
)

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger(__name__)

DOMAIN_SPECS = (
    ('simulate', 'train', 'simulate', True),
    ('real_label', 'train', 'real', True),
    ('real_test', 'test', 'real', True),
)
DOMAIN_PAIRS = (
    ('simulate', 'real_label'),
    ('simulate', 'real_test'),
    ('real_label', 'real_test'),
)


def parse_args():
    parser = argparse.ArgumentParser(description='Class-conditional domain gap analysis')
    parser.add_argument('--config', type=str, default=str(PROJECT_ROOT / 'configs' / 'fixmatch.yaml'))
    parser.add_argument('--data_root', type=str, default=str(PROJECT_ROOT))
    parser.add_argument('--exp_root', type=str, default=str(PROJECT_ROOT / 'experiments' / '12_domain_audit' / 'class_conditional_gap'))
    parser.add_argument('--run_name', type=str, default='main')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--repeats', type=int, default=200)
    parser.add_argument('--image_pca_dim', type=int, default=32)
    parser.add_argument('--image_batch_size', type=int, default=64)
    parser.add_argument(
        '--raw_feature_table',
        type=str,
        default=str(PROJECT_ROOT / 'experiments' / '12_domain_audit' / 'raw_signal_statistics' / 'main' / 'feature_table.csv'),
    )
    parser.add_argument('--cache_root', type=str, default='dataset_cache')
    parser.add_argument('--max_files_per_domain_class', type=int, default=None)
    parser.add_argument('--pca_fit_samples_per_domain_class', type=int, default=None)
    parser.add_argument('--force_recompute_raw', action='store_true')
    parser.add_argument('--force_recompute_image', action='store_true')
    return parser.parse_args()


def load_config(config_path: str) -> Dict:
    with open(config_path, 'r') as handle:
        return yaml.safe_load(handle)


def build_processor_kwargs(config: Dict) -> Dict:
    signal_cfg = config.get('signal', {})
    cache_cfg = config.get('cache', {})
    kwargs = {
        'resize_method': signal_cfg.get('resize_method', 'block_max'),
        'normalize_method': signal_cfg.get('normalize_method', 'zscore'),
        'spectrum_type': signal_cfg.get('spectrum_type', 'amplitude'),
    }
    if cache_cfg.get('enabled', True):
        kwargs['cache_root'] = cache_cfg.get('root_dir', 'dataset_cache')
    return kwargs


def subsample_frame_by_domain_class(frame: pd.DataFrame, max_files_per_domain_class: int | None, seed: int) -> pd.DataFrame:
    if max_files_per_domain_class is None:
        return frame.reset_index(drop=True)

    chunks: List[pd.DataFrame] = []
    for _, group in frame.groupby(['domain_name', 'class_name'], sort=False):
        chunks.append(group.sample(n=min(int(max_files_per_domain_class), group.shape[0]), random_state=seed))
    return pd.concat(chunks, ignore_index=True)


def collect_files_by_class(
    data_root: str,
    subset: str,
    source: str,
    labeled: bool,
    max_files_per_domain_class: int | None,
) -> List[Path]:
    reader = H5Reader(data_root)
    files = reader.collect_files(subset=subset, source=source, labeled=labeled)
    if max_files_per_domain_class is None:
        return list(files)

    grouped: Dict[str, List[Path]] = defaultdict(list)
    for file_path in files:
        metadata = reader.get_metadata(file_path)
        class_name = infer_class_name(str(metadata.get('defect_type', 'Unknown')), labeled=labeled)
        if class_name is None:
            continue
        grouped[class_name].append(file_path)

    selected: List[Path] = []
    for class_name in CLASS_NAMES:
        selected.extend(sorted(grouped.get(class_name, []))[: int(max_files_per_domain_class)])
    return selected


def build_raw_feature_frame(args) -> pd.DataFrame:
    raw_feature_table = Path(args.raw_feature_table)
    if raw_feature_table.exists() and not args.force_recompute_raw:
        logger.info('load raw feature table from %s', raw_feature_table)
        frame = pd.read_csv(raw_feature_table)
        frame = frame[frame['domain_name'].isin(['simulate', 'real_label', 'real_test'])].copy()
        frame = frame[frame['class_name'].isin(CLASS_NAMES)].reset_index(drop=True)
        return subsample_frame_by_domain_class(frame, args.max_files_per_domain_class, args.seed)

    logger.info('build raw feature table from caches/h5')
    rows: List[Dict] = []
    cache_manager = RawSignalFeatureCacheManager(
        data_root=args.data_root,
        cache_root=args.cache_root,
        namespace='raw_signal_analysis',
    )
    for domain_name, subset, source, labeled in DOMAIN_SPECS:
        files = collect_files_by_class(
            data_root=args.data_root,
            subset=subset,
            source=source,
            labeled=labeled,
            max_files_per_domain_class=args.max_files_per_domain_class,
        )
        logger.info('%s -> %d files', domain_name, len(files))
        for file_path in files:
            record = read_signal_record(file_path, domain_name=domain_name, labeled=labeled)
            payload = cache_manager.extract_or_load(record, force_recompute=args.force_recompute_raw)
            rows.append(flatten_cached_payload(payload))

    frame = pd.DataFrame(rows)
    frame = frame[frame['class_name'].isin(CLASS_NAMES)].reset_index(drop=True)
    return frame


def load_or_create_cached_image(
    file_path: str | Path,
    reader: H5Reader,
    processor: SignalToImageProcessor,
    cache_manager: ImageCacheManager,
) -> np.ndarray:
    if cache_manager.exists(file_path):
        cached = cache_manager.load(file_path)
        return cached['image'].astype(np.float32)

    data = reader.read_single(file_path)
    image = processor.process(data['signal'], int(data['sample_rate']))
    cache_manager.save(file_path, data, image)
    return image.astype(np.float32)


def iter_batches(indices: Sequence[int], batch_size: int) -> Iterable[np.ndarray]:
    for start in range(0, len(indices), batch_size):
        yield np.asarray(indices[start:start + batch_size], dtype=np.int64)


def load_flat_image_batch(
    batch_indices: np.ndarray,
    metadata_frame: pd.DataFrame,
    reader: H5Reader,
    processor: SignalToImageProcessor,
    cache_manager: ImageCacheManager,
) -> np.ndarray:
    images: List[np.ndarray] = []
    for idx in batch_indices.tolist():
        file_path = metadata_frame.iloc[idx]['file_path']
        image = load_or_create_cached_image(file_path, reader, processor, cache_manager)
        images.append(image.reshape(-1).astype(np.float32))
    return np.stack(images, axis=0)


def select_balanced_pca_reference(
    metadata_frame: pd.DataFrame,
    seed: int,
    requested_per_domain_class: int | None,
) -> np.ndarray:
    counts = metadata_frame.groupby(['domain_name', 'class_name']).size()
    limit = int(counts.min())
    if requested_per_domain_class is not None:
        limit = min(limit, int(requested_per_domain_class))

    sampled_indices: List[int] = []
    for _, group in metadata_frame.groupby(['domain_name', 'class_name'], sort=False):
        sampled = group.sample(n=limit, random_state=seed)
        sampled_indices.extend(sampled.index.tolist())
    return np.asarray(sorted(sampled_indices), dtype=np.int64)


def build_image_embedding_table(
    raw_frame: pd.DataFrame,
    args,
    config: Dict,
    output_dir: Path,
) -> Tuple[pd.DataFrame, Dict]:
    embeddings_path = output_dir / 'image_embedding_table.csv'
    pca_stats_path = output_dir / 'image_pca_stats.json'
    if embeddings_path.exists() and pca_stats_path.exists() and not args.force_recompute_image:
        logger.info('load image embeddings from %s', embeddings_path)
        frame = pd.read_csv(embeddings_path)
        stats = json_load(pca_stats_path)
        return frame, stats

    metadata_cols = ['file_path', 'domain_name', 'class_name', 'boundary_condition']
    metadata_frame = raw_frame.loc[:, metadata_cols].copy().reset_index(drop=True)

    reader = H5Reader(args.data_root)
    processor_kwargs = build_processor_kwargs(config)
    cache_manager = ImageCacheManager(
        data_root=args.data_root,
        processor_kwargs=processor_kwargs,
        cache_root=args.cache_root,
        namespace='class_conditional_gap',
    )
    cache_manager.save_manifest()
    processor = SignalToImageProcessor(
        resize_method=processor_kwargs['resize_method'],
        normalize_method=processor_kwargs['normalize_method'],
        spectrum_type=processor_kwargs['spectrum_type'],
    )

    reference_indices = select_balanced_pca_reference(
        metadata_frame=metadata_frame,
        seed=args.seed,
        requested_per_domain_class=args.pca_fit_samples_per_domain_class,
    )
    reference_count = int(reference_indices.shape[0])
    image_dim = 224 * 224
    n_components = min(int(args.image_pca_dim), max(reference_count - 1, 1), image_dim)
    batch_size = max(int(args.image_batch_size), n_components)
    ipca = IncrementalPCA(n_components=n_components, batch_size=batch_size)

    logger.info('fit image PCA: reference_samples=%d, n_components=%d', reference_count, n_components)
    for batch_indices in iter_batches(reference_indices.tolist(), batch_size=batch_size):
        batch = load_flat_image_batch(batch_indices, metadata_frame, reader, processor, cache_manager)
        ipca.partial_fit(batch)

    embeddings: List[np.ndarray] = []
    all_indices = np.arange(metadata_frame.shape[0], dtype=np.int64)
    logger.info('transform all images: total=%d', all_indices.shape[0])
    for batch_indices in iter_batches(all_indices.tolist(), batch_size=int(args.image_batch_size)):
        batch = load_flat_image_batch(batch_indices, metadata_frame, reader, processor, cache_manager)
        embeddings.append(ipca.transform(batch).astype(np.float32))

    embedding_matrix = np.concatenate(embeddings, axis=0)
    image_cols = [f'image_pc_{idx:03d}' for idx in range(embedding_matrix.shape[1])]
    image_frame = metadata_frame.copy()
    for idx, column in enumerate(image_cols):
        image_frame[column] = embedding_matrix[:, idx]

    stats = {
        'reference_samples': reference_count,
        'n_components': int(n_components),
        'explained_variance_ratio_sum': float(np.sum(ipca.explained_variance_ratio_)),
        'cache_dir': str(cache_manager.cache_dir),
    }
    image_frame.to_csv(embeddings_path, index=False)
    save_json(pca_stats_path, stats)
    return image_frame, stats


def json_load(path: str | Path) -> Dict:
    with open(path, 'r', encoding='utf-8') as handle:
        return json.load(handle)


def build_space_payloads(raw_frame: pd.DataFrame, image_frame: pd.DataFrame) -> Dict[str, Dict]:
    metadata_cols = ['file_path', 'domain_name', 'class_name', 'boundary_condition']
    raw_feature_cols = numeric_feature_columns(raw_frame, 'aligned_')
    image_feature_cols = [column for column in image_frame.columns if column.startswith('image_pc_')]

    return {
        'raw_aligned': {
            'metadata': raw_frame.loc[:, metadata_cols].reset_index(drop=True),
            'features': raw_frame.loc[:, raw_feature_cols].to_numpy(dtype=np.float32),
            'feature_names': raw_feature_cols,
        },
        'image_pca': {
            'metadata': image_frame.loc[:, metadata_cols].reset_index(drop=True),
            'features': image_frame.loc[:, image_feature_cols].to_numpy(dtype=np.float32),
            'feature_names': image_feature_cols,
        },
    }


def build_class_ei_composition(raw_frame: pd.DataFrame) -> pd.DataFrame:
    composition = (
        raw_frame.groupby(['domain_name', 'class_name', 'boundary_condition'])
        .size()
        .reset_index(name='count')
    )
    totals = composition.groupby(['domain_name', 'class_name'])['count'].transform('sum')
    composition['proportion'] = composition['count'] / totals
    return composition.sort_values(['domain_name', 'class_name', 'boundary_condition']).reset_index(drop=True)


def run_metric_analysis(space_payloads: Dict[str, Dict], seed: int, repeats: int) -> pd.DataFrame:
    metric_rows: List[Dict] = []

    for space_name, payload in space_payloads.items():
        metadata = payload['metadata']
        features = payload['features']
        for class_name in CLASS_NAMES:
            class_mask = metadata['class_name'] == class_name
            class_metadata = metadata.loc[class_mask].reset_index(drop=True)
            class_features = features[class_mask.to_numpy()]
            for left_domain, right_domain in DOMAIN_PAIRS:
                pair_name = pair_key(left_domain, right_domain)
                metric_records, n_per_domain = repeated_balanced_pair_metrics(
                    features=class_features,
                    domains=class_metadata['domain_name'].to_numpy(),
                    left_domain=left_domain,
                    right_domain=right_domain,
                    repeats=repeats,
                    seed=seed,
                )
                metric_rows.extend(
                    build_metric_summary_rows(
                        metric_records=metric_records,
                        space_name=space_name,
                        class_name=class_name,
                        pair_name=pair_name,
                        n_per_domain=n_per_domain,
                    )
                )

    return pd.DataFrame(metric_rows)


def save_per_class_projection_figures(
    space_payloads: Dict[str, Dict],
    output_dir: Path,
    seed: int,
) -> None:
    projection_dir = output_dir / 'per_class_projection'
    projection_dir.mkdir(parents=True, exist_ok=True)

    for class_idx, class_name in enumerate(CLASS_NAMES):
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        has_any = False
        for axis_idx, space_name in enumerate(['raw_aligned', 'image_pca']):
            payload = space_payloads[space_name]
            metadata = payload['metadata']
            features = payload['features']
            mask = sample_balanced_projection_mask(metadata, class_name=class_name, seed=seed + class_idx)
            coords = reduce_to_2d(features[mask], seed=seed + class_idx)
            domains = metadata.loc[mask, 'domain_name'].to_numpy()
            if coords.shape[0] == 0:
                axes[axis_idx].set_axis_off()
                continue

            has_any = True
            colors = {'simulate': '#1f77b4', 'real_label': '#ff7f0e', 'real_test': '#2ca02c'}
            for domain_name in ['simulate', 'real_label', 'real_test']:
                domain_mask = domains == domain_name
                if int(domain_mask.sum()) == 0:
                    continue
                axes[axis_idx].scatter(
                    coords[domain_mask, 0],
                    coords[domain_mask, 1],
                    s=26,
                    alpha=0.80,
                    c=colors[domain_name],
                    label=domain_name,
                )
            axes[axis_idx].set_title(f"{class_name} | {SPACE_DISPLAY_NAMES.get(space_name, space_name)}")
            axes[axis_idx].set_xticks([])
            axes[axis_idx].set_yticks([])
            axes[axis_idx].legend(fontsize=8)

        if has_any:
            fig.tight_layout()
            fig.savefig(projection_dir / f'{class_name.lower()}_projection.png', dpi=200, bbox_inches='tight')
        plt.close(fig)


def save_hardest_vs_easiest_figure(
    ranking_frame: pd.DataFrame,
    space_payloads: Dict[str, Dict],
    output_path: Path,
    seed: int,
) -> None:
    combined = ranking_frame[ranking_frame['space_name'] == 'combined'].sort_values('hardness_rank')
    if combined.shape[0] < 2:
        return

    hardest = str(combined.iloc[0]['class_name'])
    easiest = str(combined.iloc[-1]['class_name'])
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    for row_idx, class_name in enumerate([hardest, easiest]):
        for col_idx, space_name in enumerate(['raw_aligned', 'image_pca']):
            payload = space_payloads[space_name]
            metadata = payload['metadata']
            features = payload['features']
            mask = sample_balanced_projection_mask(metadata, class_name=class_name, seed=seed + row_idx * 17 + col_idx)
            coords = reduce_to_2d(features[mask], seed=seed + row_idx * 17 + col_idx)
            domains = metadata.loc[mask, 'domain_name'].to_numpy()
            axis = axes[row_idx, col_idx]
            colors = {'simulate': '#1f77b4', 'real_label': '#ff7f0e', 'real_test': '#2ca02c'}
            for domain_name in ['simulate', 'real_label', 'real_test']:
                domain_mask = domains == domain_name
                if int(domain_mask.sum()) == 0:
                    continue
                axis.scatter(
                    coords[domain_mask, 0],
                    coords[domain_mask, 1],
                    s=26,
                    alpha=0.80,
                    c=colors[domain_name],
                    label=domain_name,
                )
            label = 'Hardest' if row_idx == 0 else 'Easiest'
            axis.set_title(f"{label}: {class_name} | {SPACE_DISPLAY_NAMES.get(space_name, space_name)}")
            axis.set_xticks([])
            axis.set_yticks([])
            axis.legend(fontsize=8)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches='tight')
    plt.close(fig)


def build_summary(
    args,
    raw_frame: pd.DataFrame,
    image_pca_stats: Dict,
    ranking_frame: pd.DataFrame,
    metrics_frame: pd.DataFrame,
) -> Dict:
    counts = (
        raw_frame.groupby(['domain_name', 'class_name'])
        .size()
        .reset_index(name='count')
        .sort_values(['domain_name', 'class_name'])
    )
    summary = {
        'setup': {
            'seed': int(args.seed),
            'repeats': int(args.repeats),
            'max_files_per_domain_class': None if args.max_files_per_domain_class is None else int(args.max_files_per_domain_class),
            'image_pca_dim': int(args.image_pca_dim),
        },
        'counts': counts.to_dict(orient='records'),
        'image_pca_stats': image_pca_stats,
        'hardest_classes': {},
        'easiest_classes': {},
    }

    if ranking_frame.empty:
        summary['simulate_vs_real_test_overview'] = []
        return summary

    for space_name, group in ranking_frame.groupby('space_name'):
        ordered = group.sort_values('hardness_rank')
        summary['hardest_classes'][space_name] = str(ordered.iloc[0]['class_name'])
        summary['easiest_classes'][space_name] = str(ordered.iloc[-1]['class_name'])

    key_pair = metrics_frame[metrics_frame['pair_name'] == 'simulate_vs_real_test'].copy()
    summary['simulate_vs_real_test_overview'] = (
        key_pair[['space_name', 'class_name', 'metric_name', 'mean', 'ci_low', 'ci_high']]
        .sort_values(['space_name', 'metric_name', 'class_name'])
        .to_dict(orient='records')
    )
    return summary


def run_class_conditional_gap(args) -> Dict:
    output_dir = Path(args.exp_root) / args.run_name
    output_dir.mkdir(parents=True, exist_ok=True)

    config = load_config(args.config)
    raw_frame = build_raw_feature_frame(args)
    raw_frame.to_csv(output_dir / 'raw_feature_table_used.csv', index=False)

    image_frame, image_pca_stats = build_image_embedding_table(
        raw_frame=raw_frame,
        args=args,
        config=config,
        output_dir=output_dir,
    )

    composition = build_class_ei_composition(raw_frame)
    composition.to_csv(output_dir / 'class_ei_composition.csv', index=False)

    space_payloads = build_space_payloads(raw_frame=raw_frame, image_frame=image_frame)
    metrics_frame = run_metric_analysis(space_payloads=space_payloads, seed=args.seed, repeats=args.repeats)
    metrics_frame.to_csv(output_dir / 'per_class_pair_metrics.csv', index=False)
    save_json(output_dir / 'per_class_pair_metrics.json', {'rows': metrics_frame.to_dict(orient='records')})

    ranking_frame = build_class_gap_ranking(metrics_frame=metrics_frame, class_names=CLASS_NAMES)
    ranking_frame.to_csv(output_dir / 'class_gap_ranking.csv', index=False)

    save_overlap_heatmap(metrics_frame, output_dir / 'overlap_heatmap.png', class_names=CLASS_NAMES)
    save_per_class_projection_figures(space_payloads, output_dir, seed=args.seed)
    save_hardest_vs_easiest_figure(ranking_frame, space_payloads, output_dir / 'hardest_vs_easiest_projection.png', seed=args.seed)

    summary = build_summary(
        args=args,
        raw_frame=raw_frame,
        image_pca_stats=image_pca_stats,
        ranking_frame=ranking_frame,
        metrics_frame=metrics_frame,
    )
    save_json(output_dir / 'class_gap_summary.json', summary)
    logger.info('class conditional gap analysis completed: %s', output_dir)
    return summary


def main():
    args = parse_args()
    run_class_conditional_gap(args)


if __name__ == '__main__':
    main()
