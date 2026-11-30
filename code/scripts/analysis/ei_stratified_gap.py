#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""A3 EI 分层域差分析脚本。"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CODE_ROOT = PROJECT_ROOT / 'code'
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from core.h5_reader import CLASS_NAMES
from scripts.analysis.class_conditional_gap import (
    build_image_embedding_table,
    build_raw_feature_frame,
    build_space_payloads,
    load_config,
)
from utils.class_conditional_gap import (
    build_metric_summary_rows,
    pair_key,
    reduce_to_2d,
    repeated_balanced_pair_metrics,
    save_json,
)
from utils.ei_stratified_gap import (
    EI_VALUES,
    PAIR_TO_DOMAINS,
    audit_ei_coverage,
    build_ei_gap_ranking,
    combo_key,
    sample_balanced_combo_mask,
    save_ei_gap_matrix,
)

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description='EI-stratified domain gap analysis')
    parser.add_argument('--config', type=str, default=str(PROJECT_ROOT / 'configs' / 'fixmatch.yaml'))
    parser.add_argument('--data_root', type=str, default=str(PROJECT_ROOT))
    parser.add_argument('--exp_root', type=str, default=str(PROJECT_ROOT / 'experiments' / '12_domain_audit' / 'ei_stratified_gap'))
    parser.add_argument('--run_name', type=str, default='main')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--repeats', type=int, default=200)
    parser.add_argument('--raw_feature_table', type=str, default=str(PROJECT_ROOT / 'experiments' / '12_domain_audit' / 'raw_signal_statistics' / 'main' / 'feature_table.csv'))
    parser.add_argument('--reuse_a2_image_embedding_table', type=str, default=str(PROJECT_ROOT / 'experiments' / '12_domain_audit' / 'class_conditional_gap' / 'main' / 'image_embedding_table.csv'))
    parser.add_argument('--reuse_a2_image_pca_stats', type=str, default=str(PROJECT_ROOT / 'experiments' / '12_domain_audit' / 'class_conditional_gap' / 'main' / 'image_pca_stats.json'))
    parser.add_argument('--cache_root', type=str, default='dataset_cache')
    parser.add_argument('--image_pca_dim', type=int, default=32)
    parser.add_argument('--image_batch_size', type=int, default=64)
    parser.add_argument('--max_files_per_domain_class', type=int, default=None)
    parser.add_argument('--pca_fit_samples_per_domain_class', type=int, default=None)
    parser.add_argument('--force_recompute_raw', action='store_true')
    parser.add_argument('--force_recompute_image', action='store_true')
    parser.add_argument('--min_simulate_count', type=int, default=12)
    parser.add_argument('--min_real_label_count', type=int, default=6)
    parser.add_argument('--min_real_test_count', type=int, default=6)
    return parser.parse_args()


def load_reused_image_embedding_table(
    embedding_path: str | Path,
    pca_stats_path: str | Path,
    raw_frame: pd.DataFrame,
) -> Tuple[pd.DataFrame, Dict] | Tuple[None, None]:
    embedding_path = Path(embedding_path)
    pca_stats_path = Path(pca_stats_path)
    if not embedding_path.exists() or not pca_stats_path.exists():
        return None, None

    image_frame = pd.read_csv(embedding_path)
    with open(pca_stats_path, 'r', encoding='utf-8') as handle:
        stats = json.load(handle)

    if raw_frame.empty:
        return image_frame, stats

    raw_keys = raw_frame[['file_path', 'domain_name', 'class_name', 'boundary_condition']].copy()
    merged = raw_keys.merge(
        image_frame,
        on=['file_path', 'domain_name', 'class_name', 'boundary_condition'],
        how='left',
        validate='one_to_one',
    )
    missing = merged.filter(like='image_pc_').isna().all(axis=1).sum()
    if int(missing) > 0:
        logger.warning('reuse A2 image embeddings miss %d rows; fallback to recompute', int(missing))
        return None, None
    return merged, stats


def build_coverage_tables(raw_frame: pd.DataFrame, args) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    min_counts = {
        'simulate': int(args.min_simulate_count),
        'real_label': int(args.min_real_label_count),
        'real_test': int(args.min_real_test_count),
    }
    coverage = audit_ei_coverage(
        frame=raw_frame[['class_name', 'boundary_condition', 'domain_name']],
        class_names=CLASS_NAMES,
        ei_values=EI_VALUES,
        min_counts=min_counts,
    )
    eligible = coverage[coverage['overall_status'] == 'eligible'].reset_index(drop=True)
    limited = coverage[coverage['overall_status'] == 'limited_evidence'].reset_index(drop=True)
    return coverage, eligible, limited


def run_metric_analysis(space_payloads: Dict[str, Dict], coverage: pd.DataFrame, seed: int, repeats: int) -> pd.DataFrame:
    coverage_lookup = {
        (row['class_name'], int(row['boundary_condition'])): row
        for _, row in coverage.iterrows()
    }
    rows: List[Dict] = []

    for space_name, payload in space_payloads.items():
        logger.info('A3 metric analysis space=%s', space_name)
        metadata = payload['metadata']
        features = payload['features']
        for class_name in CLASS_NAMES:
            for boundary_condition in EI_VALUES:
                combo_mask = (
                    (metadata['class_name'] == class_name) &
                    (metadata['boundary_condition'] == int(boundary_condition))
                )
                combo_metadata = metadata.loc[combo_mask].reset_index(drop=True)
                combo_features = features[combo_mask.to_numpy()]
                coverage_row = coverage_lookup[(class_name, int(boundary_condition))]
                overall_status = str(coverage_row['overall_status'])
                if overall_status != 'not_comparable':
                    logger.info(
                        'A3 combo %s EI=%d | status=%s | counts(sim=%d,label=%d,test=%d)',
                        class_name,
                        int(boundary_condition),
                        overall_status,
                        int(coverage_row['simulate_count']),
                        int(coverage_row['real_label_count']),
                        int(coverage_row['real_test_count']),
                    )

                for pair_name, (left_domain, right_domain) in PAIR_TO_DOMAINS.items():
                    pair_status = str(coverage_row[f'{pair_name}_status'])
                    left_count = int(coverage_row[f'{left_domain}_count'])
                    right_count = int(coverage_row[f'{right_domain}_count'])
                    metric_records = []
                    n_per_domain = int(min(left_count, right_count))
                    if left_count >= 2 and right_count >= 2:
                        metric_records, n_per_domain = repeated_balanced_pair_metrics(
                            features=combo_features,
                            domains=combo_metadata['domain_name'].to_numpy(),
                            left_domain=left_domain,
                            right_domain=right_domain,
                            repeats=repeats,
                            seed=seed,
                        )

                    summary_rows = build_metric_summary_rows(
                        metric_records=metric_records,
                        space_name=space_name,
                        class_name=class_name,
                        pair_name=pair_name,
                        n_per_domain=n_per_domain,
                    )
                    for row in summary_rows:
                        row['boundary_condition'] = int(boundary_condition)
                        row['combo_key'] = combo_key(class_name, boundary_condition)
                        row['overall_status'] = overall_status
                        row['pair_status'] = pair_status
                        row['simulate_count'] = int(coverage_row['simulate_count'])
                        row['real_label_count'] = int(coverage_row['real_label_count'])
                        row['real_test_count'] = int(coverage_row['real_test_count'])
                    rows.extend(summary_rows)

    return pd.DataFrame(rows)


def save_per_combo_projection_figures(space_payloads: Dict[str, Dict], coverage: pd.DataFrame, output_dir: Path, seed: int) -> None:
    projection_dir = output_dir / 'per_class_ei_projection'
    projection_dir.mkdir(parents=True, exist_ok=True)

    combos = coverage[coverage['overall_status'].isin(['eligible', 'limited_evidence'])].copy()
    colors = {'simulate': '#1f77b4', 'real_label': '#ff7f0e', 'real_test': '#2ca02c'}

    for _, combo in combos.iterrows():
        class_name = str(combo['class_name'])
        boundary_condition = int(combo['boundary_condition'])
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        has_any = False

        for axis_idx, space_name in enumerate(['raw_aligned', 'image_pca']):
            payload = space_payloads[space_name]
            metadata = payload['metadata']
            features = payload['features']
            mask = sample_balanced_combo_mask(
                metadata=metadata,
                class_name=class_name,
                boundary_condition=boundary_condition,
                seed=seed + boundary_condition + axis_idx,
            )
            coords = reduce_to_2d(features[mask], seed=seed + boundary_condition + axis_idx)
            domains = metadata.loc[mask, 'domain_name'].to_numpy()
            if coords.shape[0] == 0:
                axes[axis_idx].set_axis_off()
                continue

            has_any = True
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
            axes[axis_idx].set_title(f'{space_name} | {class_name} EI={boundary_condition}')
            axes[axis_idx].set_xticks([])
            axes[axis_idx].set_yticks([])
            axes[axis_idx].legend(fontsize=8)

        if has_any:
            fig.tight_layout()
            fig.savefig(projection_dir / f'{class_name.lower()}_ei{boundary_condition}_projection.png', dpi=200, bbox_inches='tight')
        plt.close(fig)


def build_summary(args, coverage: pd.DataFrame, ranking_frame: pd.DataFrame, image_pca_stats: Dict) -> Dict:
    summary = {
        'setup': {
            'seed': int(args.seed),
            'repeats': int(args.repeats),
            'min_simulate_count': int(args.min_simulate_count),
            'min_real_label_count': int(args.min_real_label_count),
            'min_real_test_count': int(args.min_real_test_count),
        },
        'coverage': {
            'eligible': int((coverage['overall_status'] == 'eligible').sum()),
            'limited_evidence': int((coverage['overall_status'] == 'limited_evidence').sum()),
            'not_comparable': int((coverage['overall_status'] == 'not_comparable').sum()),
        },
        'image_pca_stats': image_pca_stats,
    }

    if ranking_frame.empty:
        summary['hardest_combinations'] = {}
        summary['easiest_combinations'] = {}
        return summary

    hardest = {}
    easiest = {}
    for space_name, group in ranking_frame.groupby('space_name'):
        ordered = group.sort_values('hardness_rank')
        top_row = ordered.iloc[0]
        bottom_row = ordered.iloc[-1]
        hardest[space_name] = {
            'class_name': str(top_row['class_name']),
            'boundary_condition': int(top_row['boundary_condition']),
            'combo_key': str(top_row['combo_key']),
            'hardness_score': float(top_row['hardness_score']),
        }
        easiest[space_name] = {
            'class_name': str(bottom_row['class_name']),
            'boundary_condition': int(bottom_row['boundary_condition']),
            'combo_key': str(bottom_row['combo_key']),
            'hardness_score': float(bottom_row['hardness_score']),
        }
    summary['hardest_combinations'] = hardest
    summary['easiest_combinations'] = easiest
    return summary


def run_ei_stratified_gap(args) -> Dict:
    output_dir = Path(args.exp_root) / args.run_name
    output_dir.mkdir(parents=True, exist_ok=True)

    config = load_config(args.config)
    raw_frame = build_raw_feature_frame(args)
    raw_frame.to_csv(output_dir / 'raw_feature_table_used.csv', index=False)

    image_frame = None
    image_pca_stats = None
    if not args.force_recompute_image:
        image_frame, image_pca_stats = load_reused_image_embedding_table(
            embedding_path=args.reuse_a2_image_embedding_table,
            pca_stats_path=args.reuse_a2_image_pca_stats,
            raw_frame=raw_frame,
        )
        if image_frame is not None:
            logger.info('reuse A2 image embeddings from %s', args.reuse_a2_image_embedding_table)

    if image_frame is None or image_pca_stats is None:
        image_frame, image_pca_stats = build_image_embedding_table(
            raw_frame=raw_frame,
            args=args,
            config=config,
            output_dir=output_dir,
        )
    else:
        image_frame.to_csv(output_dir / 'image_embedding_table.csv', index=False)
        save_json(output_dir / 'image_pca_stats.json', image_pca_stats)

    coverage, eligible, limited = build_coverage_tables(raw_frame=raw_frame, args=args)
    logger.info(
        'A3 coverage audit | eligible=%d | limited=%d | not_comparable=%d',
        int(eligible.shape[0]),
        int(limited.shape[0]),
        int((coverage['overall_status'] == 'not_comparable').sum()),
    )
    coverage.to_csv(output_dir / 'coverage_audit.csv', index=False)
    eligible.to_csv(output_dir / 'eligible_combinations.csv', index=False)
    limited.to_csv(output_dir / 'limited_evidence_combinations.csv', index=False)

    space_payloads = build_space_payloads(raw_frame=raw_frame, image_frame=image_frame)
    metrics_frame = run_metric_analysis(
        space_payloads=space_payloads,
        coverage=coverage,
        seed=args.seed,
        repeats=args.repeats,
    )
    metrics_frame.to_csv(output_dir / 'per_class_ei_pair_metrics.csv', index=False)
    save_json(output_dir / 'per_class_ei_pair_metrics.json', {'rows': metrics_frame.to_dict(orient='records')})

    ranking_frame = build_ei_gap_ranking(metrics_frame=metrics_frame)
    ranking_frame.to_csv(output_dir / 'class_ei_gap_ranking.csv', index=False)

    save_ei_gap_matrix(ranking_frame, output_dir / 'class_ei_gap_matrix_raw_aligned.png', CLASS_NAMES, EI_VALUES, 'raw_aligned')
    save_ei_gap_matrix(ranking_frame, output_dir / 'class_ei_gap_matrix_image_pca.png', CLASS_NAMES, EI_VALUES, 'image_pca')
    save_per_combo_projection_figures(space_payloads, coverage, output_dir, seed=args.seed)

    summary = build_summary(args=args, coverage=coverage, ranking_frame=ranking_frame, image_pca_stats=image_pca_stats)
    save_json(output_dir / 'class_ei_gap_summary.json', summary)
    logger.info('EI stratified gap analysis completed: %s', output_dir)
    return summary


def main():
    args = parse_args()
    run_ei_stratified_gap(args)


if __name__ == '__main__':
    main()
