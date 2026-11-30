#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""A3 EI 分层域差分析工具。"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from utils.class_conditional_gap import GAP_METRIC_DIRECTIONS, SPACE_DISPLAY_NAMES

EI_VALUES = (0, 1, 2)
PAIR_TO_DOMAINS = {
    'simulate_vs_real_label': ('simulate', 'real_label'),
    'simulate_vs_real_test': ('simulate', 'real_test'),
    'real_label_vs_real_test': ('real_label', 'real_test'),
}


def combo_key(class_name: str, boundary_condition: int) -> str:
    return f'{class_name}|EI={int(boundary_condition)}'


def audit_ei_coverage(
    frame: pd.DataFrame,
    class_names: Sequence[str],
    ei_values: Sequence[int],
    min_counts: Dict[str, int],
) -> pd.DataFrame:
    grouped = (
        frame.groupby(['class_name', 'boundary_condition', 'domain_name'])
        .size()
        .to_dict()
    )

    rows: List[Dict[str, int | str | bool]] = []
    for class_name in class_names:
        for boundary_condition in ei_values:
            counts = {
                domain_name: int(grouped.get((class_name, boundary_condition, domain_name), 0))
                for domain_name in ['simulate', 'real_label', 'real_test']
            }

            eligible = all(counts[domain_name] >= int(min_counts[domain_name]) for domain_name in counts)
            any_pair_possible = False
            pair_status: Dict[str, str] = {}

            for pair_name, (left_domain, right_domain) in PAIR_TO_DOMAINS.items():
                left_count = counts[left_domain]
                right_count = counts[right_domain]
                if left_count == 0 or right_count == 0:
                    pair_status[pair_name] = 'missing_domain'
                elif left_count < 2 or right_count < 2:
                    pair_status[pair_name] = 'too_few_for_metrics'
                elif left_count >= int(min_counts[left_domain]) and right_count >= int(min_counts[right_domain]):
                    pair_status[pair_name] = 'eligible'
                    any_pair_possible = True
                else:
                    pair_status[pair_name] = 'limited_evidence'
                    any_pair_possible = True

            if eligible:
                overall_status = 'eligible'
                reason = 'all_domain_counts_meet_threshold'
            elif any_pair_possible:
                overall_status = 'limited_evidence'
                reason = 'at_least_one_pair_computable_but_overall_threshold_not_met'
            else:
                overall_status = 'not_comparable'
                reason = 'missing_domain_or_too_few_samples'

            rows.append({
                'class_name': class_name,
                'boundary_condition': int(boundary_condition),
                'combo_key': combo_key(class_name, boundary_condition),
                'simulate_count': counts['simulate'],
                'real_label_count': counts['real_label'],
                'real_test_count': counts['real_test'],
                'overall_status': overall_status,
                'reason': reason,
                'simulate_vs_real_label_status': pair_status['simulate_vs_real_label'],
                'simulate_vs_real_test_status': pair_status['simulate_vs_real_test'],
                'real_label_vs_real_test_status': pair_status['real_label_vs_real_test'],
            })

    return pd.DataFrame(rows).sort_values(['class_name', 'boundary_condition']).reset_index(drop=True)


def sample_balanced_combo_mask(
    metadata: pd.DataFrame,
    class_name: str,
    boundary_condition: int,
    seed: int,
    min_domains_required: int = 2,
) -> np.ndarray:
    subset = metadata[
        (metadata['class_name'] == class_name) &
        (metadata['boundary_condition'] == int(boundary_condition))
    ].copy()
    if subset.empty:
        return np.zeros(metadata.shape[0], dtype=bool)

    counts = subset.groupby('domain_name').size()
    available_domains = [domain_name for domain_name, count in counts.items() if int(count) > 0]
    if len(available_domains) < int(min_domains_required):
        return np.zeros(metadata.shape[0], dtype=bool)

    n_per_domain = int(counts.loc[available_domains].min())
    rng = np.random.default_rng(seed)
    chosen_indices: List[int] = []
    for domain_name in sorted(available_domains):
        group = subset[subset['domain_name'] == domain_name]
        group_indices = group.index.to_numpy(dtype=np.int64)
        if group_indices.size == n_per_domain:
            chosen = group_indices
        else:
            chosen = rng.choice(group_indices, size=n_per_domain, replace=False)
        chosen_indices.extend(chosen.tolist())

    mask = np.zeros(metadata.shape[0], dtype=bool)
    mask[np.asarray(sorted(chosen_indices), dtype=np.int64)] = True
    return mask


def build_ei_gap_ranking(metrics_frame: pd.DataFrame) -> pd.DataFrame:
    target = metrics_frame[
        (metrics_frame['pair_name'] == 'simulate_vs_real_test') &
        (metrics_frame['overall_status'] == 'eligible')
    ].copy()
    if target.empty:
        return pd.DataFrame()

    ranking_rows: List[Dict[str, float | int | str]] = []
    combined_scores: Dict[str, List[float]] = {}

    for space_name, space_frame in target.groupby('space_name'):
        metric_pivot = space_frame.pivot_table(
            index='combo_key',
            columns='metric_name',
            values='mean',
            aggfunc='first',
        )
        if metric_pivot.empty:
            continue

        rank_table = pd.DataFrame(index=metric_pivot.index)
        for metric_name, direction in GAP_METRIC_DIRECTIONS.items():
            if metric_name not in metric_pivot.columns:
                continue
            series = metric_pivot[metric_name]
            if direction == 'higher_worse':
                rank_table[metric_name] = series.rank(ascending=False, method='average')
            else:
                rank_table[metric_name] = series.rank(ascending=True, method='average')

        if rank_table.empty:
            continue

        mean_rank = rank_table.mean(axis=1)
        n_items = max(int(rank_table.shape[0]), 1)
        hardness_score = 1.0 - (mean_rank - 1.0) / max(n_items - 1, 1)
        for key in rank_table.index.tolist():
            combined_scores.setdefault(key, []).append(float(hardness_score.loc[key]))
            class_name, ei_label = key.split('|')
            ranking_rows.append({
                'combo_key': key,
                'class_name': class_name,
                'boundary_condition': int(ei_label.split('=')[1]),
                'space_name': space_name,
                'mean_rank': float(mean_rank.loc[key]),
                'hardness_score': float(hardness_score.loc[key]),
            })

    ranking_frame = pd.DataFrame(ranking_rows)
    if ranking_frame.empty:
        return ranking_frame

    combined_rows: List[Dict[str, float | int | str]] = []
    for key, values in combined_scores.items():
        class_name, ei_label = key.split('|')
        combined_rows.append({
            'combo_key': key,
            'class_name': class_name,
            'boundary_condition': int(ei_label.split('=')[1]),
            'space_name': 'combined',
            'mean_rank': float('nan'),
            'hardness_score': float(np.mean(values)),
        })

    ranking_frame = pd.concat([ranking_frame, pd.DataFrame(combined_rows)], ignore_index=True)
    for space_name in ranking_frame['space_name'].unique().tolist():
        mask = ranking_frame['space_name'] == space_name
        ranking_frame.loc[mask, 'hardness_rank'] = ranking_frame.loc[mask, 'hardness_score'].rank(
            ascending=False,
            method='average',
        )

    return ranking_frame.sort_values(['space_name', 'hardness_rank', 'class_name', 'boundary_condition']).reset_index(drop=True)


def save_ei_gap_matrix(
    ranking_frame: pd.DataFrame,
    output_path: str | Path,
    class_names: Sequence[str],
    ei_values: Sequence[int],
    space_name: str,
) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    subset = ranking_frame[ranking_frame['space_name'] == space_name].copy()
    if subset.empty:
        return

    matrix = np.full((len(class_names), len(ei_values)), np.nan, dtype=np.float64)
    for i, class_name in enumerate(class_names):
        for j, boundary_condition in enumerate(ei_values):
            matched = subset[
                (subset['class_name'] == class_name) &
                (subset['boundary_condition'] == int(boundary_condition))
            ]
            if not matched.empty:
                matrix[i, j] = float(matched['hardness_score'].iloc[0])

    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    image = ax.imshow(matrix, cmap='magma', vmin=0.0, vmax=1.0, aspect='auto')
    ax.set_title(f"{SPACE_DISPLAY_NAMES.get(space_name, space_name)} Class x EI Hardness")
    ax.set_xticks(np.arange(len(ei_values)))
    ax.set_xticklabels([f'EI={int(value)}' for value in ei_values])
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_yticklabels(list(class_names))

    for i in range(len(class_names)):
        for j in range(len(ei_values)):
            if np.isfinite(matrix[i, j]):
                ax.text(j, i, f'{matrix[i, j]:.2f}', ha='center', va='center', color='white', fontsize=9)

    fig.colorbar(image, ax=ax, shrink=0.90)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
