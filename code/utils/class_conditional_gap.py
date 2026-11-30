#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""A2 类别条件域差分解通用工具。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.linalg import sqrtm
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from utils.domain_analysis import compute_coral_distance, compute_mmd_rbf

GAP_METRIC_DIRECTIONS = {
    'mmd_rbf': 'higher_worse',
    'coral_distance': 'higher_worse',
    'frechet_distance': 'higher_worse',
    'center_distance': 'higher_worse',
    'normalized_center_distance': 'higher_worse',
    'cross_domain_1nn_rate': 'lower_worse',
    'linear_domain_accuracy': 'higher_worse',
}

PAIR_DISPLAY_NAMES = {
    'simulate_vs_real_label': 'Sim vs RealLabel',
    'simulate_vs_real_test': 'Sim vs RealTest',
    'real_label_vs_real_test': 'RealLabel vs RealTest',
}

SPACE_DISPLAY_NAMES = {
    'raw_aligned': 'Raw Aligned',
    'image_pca': 'Image PCA',
}


def pair_key(left_domain: str, right_domain: str) -> str:
    return f'{left_domain}_vs_{right_domain}'


def save_json(output_path: str | Path, payload: Dict) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8')


def standardize_subset(features: np.ndarray) -> np.ndarray:
    return StandardScaler().fit_transform(features.astype(np.float32))


def compute_frechet_distance(features_a: np.ndarray, features_b: np.ndarray, eps: float = 1e-6) -> float:
    if features_a.shape[0] < 2 or features_b.shape[0] < 2:
        return float('nan')

    mu_a = features_a.mean(axis=0)
    mu_b = features_b.mean(axis=0)
    cov_a = np.cov(features_a, rowvar=False) + np.eye(features_a.shape[1], dtype=np.float64) * eps
    cov_b = np.cov(features_b, rowvar=False) + np.eye(features_b.shape[1], dtype=np.float64) * eps

    cov_mean = sqrtm(cov_a @ cov_b)
    if np.iscomplexobj(cov_mean):
        cov_mean = cov_mean.real

    diff = mu_a - mu_b
    distance = diff.dot(diff) + np.trace(cov_a + cov_b - 2.0 * cov_mean)
    return float(max(distance, 0.0))


def compute_cross_domain_1nn_rate(features: np.ndarray, domain_labels: np.ndarray) -> float:
    if features.shape[0] < 3:
        return float('nan')

    sq = np.sum(features * features, axis=1, keepdims=True)
    distances = sq + sq.T - 2.0 * np.matmul(features, features.T)
    distances = np.maximum(distances, 0.0)
    np.fill_diagonal(distances, np.inf)
    nearest_idx = np.argmin(distances, axis=1)
    return float(np.mean(domain_labels[nearest_idx] != domain_labels))


def compute_linear_domain_accuracy(
    features: np.ndarray,
    domain_labels: np.ndarray,
    seed: int,
    n_splits: int = 5,
) -> float:
    unique, counts = np.unique(domain_labels, return_counts=True)
    if unique.size < 2 or int(np.min(counts)) < 2:
        return float('nan')

    effective_splits = min(n_splits, int(np.min(counts)))
    splitter = StratifiedKFold(n_splits=effective_splits, shuffle=True, random_state=seed)
    scores: List[float] = []

    for train_idx, test_idx in splitter.split(features, domain_labels):
        clf = LogisticRegression(
            max_iter=2000,
            solver='lbfgs',
            class_weight='balanced',
            random_state=seed,
        )
        clf.fit(features[train_idx], domain_labels[train_idx])
        scores.append(float(clf.score(features[test_idx], domain_labels[test_idx])))

    return float(np.mean(scores))


def compute_pair_metrics(features: np.ndarray, domain_labels: np.ndarray, seed: int) -> Dict[str, float]:
    standardized = standardize_subset(features)
    left_features = standardized[domain_labels == 0]
    right_features = standardized[domain_labels == 1]

    left_center = left_features.mean(axis=0)
    right_center = right_features.mean(axis=0)
    center_distance = float(np.linalg.norm(left_center - right_center))
    left_scatter = float(np.mean(np.linalg.norm(left_features - left_center, axis=1)))
    right_scatter = float(np.mean(np.linalg.norm(right_features - right_center, axis=1)))
    normalized_center_distance = center_distance / max(left_scatter + right_scatter, 1e-8)

    return {
        'mmd_rbf': compute_mmd_rbf(left_features, right_features),
        'coral_distance': compute_coral_distance(left_features, right_features),
        'frechet_distance': compute_frechet_distance(left_features, right_features),
        'center_distance': center_distance,
        'normalized_center_distance': float(normalized_center_distance),
        'cross_domain_1nn_rate': compute_cross_domain_1nn_rate(standardized, domain_labels),
        'linear_domain_accuracy': compute_linear_domain_accuracy(standardized, domain_labels, seed=seed),
    }


def summarize_metric_samples(values: Sequence[float]) -> Dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {
            'mean': float('nan'),
            'std': float('nan'),
            'ci_low': float('nan'),
            'ci_high': float('nan'),
        }

    return {
        'mean': float(np.mean(arr)),
        'std': float(np.std(arr)),
        'ci_low': float(np.quantile(arr, 0.025)),
        'ci_high': float(np.quantile(arr, 0.975)),
    }


def repeated_balanced_pair_metrics(
    features: np.ndarray,
    domains: np.ndarray,
    left_domain: str,
    right_domain: str,
    repeats: int,
    seed: int,
) -> Tuple[List[Dict[str, float]], int]:
    rng = np.random.default_rng(seed)

    left_idx = np.flatnonzero(domains == left_domain)
    right_idx = np.flatnonzero(domains == right_domain)
    n_per_domain = int(min(left_idx.size, right_idx.size))
    if n_per_domain < 2:
        return [], n_per_domain

    records: List[Dict[str, float]] = []
    for repeat_idx in range(int(repeats)):
        chosen_left = left_idx if left_idx.size == n_per_domain else rng.choice(left_idx, size=n_per_domain, replace=False)
        chosen_right = right_idx if right_idx.size == n_per_domain else rng.choice(right_idx, size=n_per_domain, replace=False)
        subset_idx = np.concatenate([chosen_left, chosen_right])
        subset_features = features[subset_idx]
        subset_domains = np.concatenate([
            np.zeros(n_per_domain, dtype=np.int64),
            np.ones(n_per_domain, dtype=np.int64),
        ])
        metrics = compute_pair_metrics(subset_features, subset_domains, seed=seed + repeat_idx)
        metrics['repeat_idx'] = int(repeat_idx)
        records.append(metrics)

    return records, n_per_domain


def build_metric_summary_rows(
    metric_records: Sequence[Dict[str, float]],
    space_name: str,
    class_name: str,
    pair_name: str,
    n_per_domain: int,
) -> List[Dict[str, float | int | str]]:
    rows: List[Dict[str, float | int | str]] = []
    if not metric_records:
        return rows

    metric_names = [name for name in GAP_METRIC_DIRECTIONS.keys() if name in metric_records[0]]
    for metric_name in metric_names:
        stats = summarize_metric_samples([row[metric_name] for row in metric_records])
        rows.append({
            'space_name': space_name,
            'class_name': class_name,
            'pair_name': pair_name,
            'metric_name': metric_name,
            'n_repeats': int(len(metric_records)),
            'sample_size_per_domain': int(n_per_domain),
            **stats,
        })
    return rows


def build_class_gap_ranking(metrics_frame: pd.DataFrame, class_names: Sequence[str]) -> pd.DataFrame:
    target = metrics_frame[metrics_frame['pair_name'] == 'simulate_vs_real_test'].copy()
    if target.empty:
        return pd.DataFrame()

    ranking_rows: List[Dict[str, float | int | str]] = []
    combined_scores = {class_name: [] for class_name in class_names}

    for space_name, space_frame in target.groupby('space_name'):
        metric_pivot = space_frame.pivot_table(
            index='class_name',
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
        n_classes = max(int(rank_table.shape[0]), 1)
        hardness_score = 1.0 - (mean_rank - 1.0) / max(n_classes - 1, 1)
        for class_name in rank_table.index.tolist():
            combined_scores.setdefault(class_name, []).append(float(hardness_score.loc[class_name]))
            ranking_rows.append({
                'class_name': class_name,
                'space_name': space_name,
                'mean_rank': float(mean_rank.loc[class_name]),
                'hardness_score': float(hardness_score.loc[class_name]),
            })

    ranking_frame = pd.DataFrame(ranking_rows)
    if ranking_frame.empty:
        return ranking_frame

    combined_rows: List[Dict[str, float | str]] = []
    for class_name in class_names:
        values = combined_scores.get(class_name, [])
        if not values:
            continue
        combined_rows.append({
            'class_name': class_name,
            'space_name': 'combined',
            'mean_rank': float('nan'),
            'hardness_score': float(np.mean(values)),
        })

    combined_frame = pd.DataFrame(combined_rows)
    ranking_frame = pd.concat([ranking_frame, combined_frame], ignore_index=True)

    for space_name in ranking_frame['space_name'].unique().tolist():
        mask = ranking_frame['space_name'] == space_name
        ranking_frame.loc[mask, 'hardness_rank'] = ranking_frame.loc[mask, 'hardness_score'].rank(
            ascending=False,
            method='average',
        )

    return ranking_frame.sort_values(['space_name', 'hardness_rank', 'class_name']).reset_index(drop=True)


def sample_balanced_projection_mask(
    metadata: pd.DataFrame,
    class_name: str,
    seed: int,
) -> np.ndarray:
    class_frame = metadata[metadata['class_name'] == class_name].copy()
    if class_frame.empty:
        return np.zeros(metadata.shape[0], dtype=bool)

    counts = class_frame.groupby('domain_name').size()
    if counts.empty or int(counts.min()) == 0:
        return np.zeros(metadata.shape[0], dtype=bool)

    n_per_domain = int(counts.min())
    rng = np.random.default_rng(seed)
    chosen_indices: List[int] = []
    for domain_name, group in class_frame.groupby('domain_name'):
        group_indices = group.index.to_numpy(dtype=np.int64)
        if group_indices.size == n_per_domain:
            chosen = group_indices
        else:
            chosen = rng.choice(group_indices, size=n_per_domain, replace=False)
        chosen_indices.extend(chosen.tolist())

    mask = np.zeros(metadata.shape[0], dtype=bool)
    mask[np.asarray(sorted(chosen_indices), dtype=np.int64)] = True
    return mask


def reduce_to_2d(features: np.ndarray, seed: int) -> np.ndarray:
    if features.shape[0] < 2:
        return np.zeros((features.shape[0], 2), dtype=np.float32)

    standardized = standardize_subset(features)
    n_components = min(2, standardized.shape[0], standardized.shape[1])
    reduced = PCA(n_components=n_components, random_state=seed).fit_transform(standardized)
    if reduced.shape[1] == 1:
        reduced = np.concatenate([reduced, np.zeros((reduced.shape[0], 1), dtype=reduced.dtype)], axis=1)
    return reduced.astype(np.float32)


def save_projection_figure(
    output_path: str | Path,
    coords: np.ndarray,
    domains: Sequence[str],
    title: str,
) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    colors = {
        'simulate': '#1f77b4',
        'real_label': '#ff7f0e',
        'real_test': '#2ca02c',
    }

    fig, ax = plt.subplots(figsize=(6, 5))
    domains_arr = np.asarray(domains)
    for domain_name in ['simulate', 'real_label', 'real_test']:
        mask = domains_arr == domain_name
        if int(mask.sum()) == 0:
            continue
        ax.scatter(
            coords[mask, 0],
            coords[mask, 1],
            s=26,
            alpha=0.80,
            label=domain_name,
            c=colors[domain_name],
        )

    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches='tight')
    plt.close(fig)


def save_overlap_heatmap(
    metrics_frame: pd.DataFrame,
    output_path: str | Path,
    class_names: Sequence[str],
) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    subset = metrics_frame[metrics_frame['metric_name'] == 'cross_domain_1nn_rate'].copy()
    if subset.empty:
        return

    spaces = ['raw_aligned', 'image_pca']
    pairs = ['simulate_vs_real_label', 'simulate_vs_real_test', 'real_label_vs_real_test']

    fig, axes = plt.subplots(len(spaces), 1, figsize=(9, 6), squeeze=False, constrained_layout=True)
    for row_idx, space_name in enumerate(spaces):
        axis = axes[row_idx, 0]
        space_frame = subset[subset['space_name'] == space_name]
        heat = np.full((len(class_names), len(pairs)), np.nan, dtype=np.float64)
        for i, class_name in enumerate(class_names):
            for j, pair_name in enumerate(pairs):
                matched = space_frame[
                    (space_frame['class_name'] == class_name) &
                    (space_frame['pair_name'] == pair_name)
                ]
                if not matched.empty:
                    heat[i, j] = float(matched['mean'].iloc[0])

        image = axis.imshow(heat, cmap='viridis', vmin=0.0, vmax=1.0, aspect='auto')
        axis.set_title(f"{SPACE_DISPLAY_NAMES.get(space_name, space_name)} Cross-Domain 1NN Overlap")
        axis.set_xticks(np.arange(len(pairs)))
        axis.set_xticklabels([PAIR_DISPLAY_NAMES.get(name, name) for name in pairs], rotation=15)
        axis.set_yticks(np.arange(len(class_names)))
        axis.set_yticklabels(list(class_names))
        for i in range(len(class_names)):
            for j in range(len(pairs)):
                if np.isfinite(heat[i, j]):
                    axis.text(j, i, f'{heat[i, j]:.2f}', ha='center', va='center', color='white', fontsize=9)

    fig.colorbar(image, ax=axes.ravel().tolist(), shrink=0.92)
    fig.savefig(output_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
