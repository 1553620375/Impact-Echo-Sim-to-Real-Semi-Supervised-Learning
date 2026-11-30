#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
域投影与域距离分析工具。

提供：
    1. 原始/深度特征标准化
    2. MMD / CORAL / 域分类准确率
    3. 类别中心跨域距离
    4. PCA / t-SNE 二维投影
    5. 可视化输出
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler


DOMAIN_NAMES = {0: 'source', 1: 'real'}
DOMAIN_COLORS = {0: '#1f77b4', 1: '#ff7f0e'}
BOUNDARY_COLORS = {0: '#4c78a8', 1: '#f58518', 2: '#54a24b'}
CLASS_COLORS = ['#4c78a8', '#f58518', '#54a24b', '#e45756']


def standardize_features(features: np.ndarray) -> np.ndarray:
    scaler = StandardScaler()
    return scaler.fit_transform(features.astype(np.float32))


def reduce_raw_features(flat_images: np.ndarray, n_components: int, seed: int) -> tuple[np.ndarray, Dict[str, float]]:
    max_components = min(n_components, flat_images.shape[0] - 1, flat_images.shape[1])
    if max_components < 2:
        raise ValueError('样本数过少，无法对原始图像做 PCA 降维')

    scaled = standardize_features(flat_images)
    pca = PCA(n_components=max_components, random_state=seed)
    reduced = pca.fit_transform(scaled)
    stats = {
        'raw_pca_components': int(max_components),
        'raw_pca_explained_variance_ratio': float(np.sum(pca.explained_variance_ratio_)),
    }
    return reduced.astype(np.float32), stats


def _squared_euclidean(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a2 = np.sum(a * a, axis=1, keepdims=True)
    b2 = np.sum(b * b, axis=1, keepdims=True).T
    distances = a2 + b2 - 2.0 * np.matmul(a, b.T)
    return np.maximum(distances, 0.0)


def compute_mmd_rbf(source_features: np.ndarray, target_features: np.ndarray) -> float:
    combined = np.concatenate([source_features, target_features], axis=0)
    sq_dists = _squared_euclidean(combined, combined)
    positive = sq_dists[sq_dists > 0]
    median_sq = float(np.median(positive)) if positive.size > 0 else 1.0
    gamma = 1.0 / max(2.0 * median_sq, 1e-8)

    k_xx = np.exp(-gamma * _squared_euclidean(source_features, source_features))
    k_yy = np.exp(-gamma * _squared_euclidean(target_features, target_features))
    k_xy = np.exp(-gamma * _squared_euclidean(source_features, target_features))
    mmd = float(k_xx.mean() + k_yy.mean() - 2.0 * k_xy.mean())
    return mmd


def compute_coral_distance(source_features: np.ndarray, target_features: np.ndarray) -> float:
    source_centered = source_features - source_features.mean(axis=0, keepdims=True)
    target_centered = target_features - target_features.mean(axis=0, keepdims=True)

    cov_source = np.cov(source_centered, rowvar=False)
    cov_target = np.cov(target_centered, rowvar=False)
    d = cov_source.shape[0]
    diff = cov_source - cov_target
    return float(np.sum(diff * diff) / (4.0 * d * d))


def compute_domain_classifier_accuracy(
    features: np.ndarray,
    domain_labels: np.ndarray,
    seed: int,
    n_splits: int = 5,
) -> Dict[str, float]:
    unique, counts = np.unique(domain_labels, return_counts=True)
    if unique.size < 2:
        raise ValueError('域分类器需要至少两个域的样本')

    effective_splits = min(n_splits, int(np.min(counts)))
    if effective_splits < 2:
        raise ValueError('每个域至少需要 2 个样本才能计算交叉验证域分类准确率')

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

    return {
        'mean': float(np.mean(scores)),
        'std': float(np.std(scores)),
        'chance_level': 0.5,
        'excess_over_chance': float(np.mean(scores) - 0.5),
    }


def compute_class_alignment_metrics(
    features: np.ndarray,
    class_labels: np.ndarray,
    domain_labels: np.ndarray,
    class_names: Sequence[str],
) -> Dict[str, Dict[str, float]]:
    result: Dict[str, Dict[str, float]] = {}
    normalized_distances: List[float] = []
    center_distances: List[float] = []

    for class_idx, class_name in enumerate(class_names):
        source_mask = (domain_labels == 0) & (class_labels == class_idx)
        target_mask = (domain_labels == 1) & (class_labels == class_idx)
        if source_mask.sum() == 0 or target_mask.sum() == 0:
            continue

        source_feat = features[source_mask]
        target_feat = features[target_mask]
        source_center = source_feat.mean(axis=0)
        target_center = target_feat.mean(axis=0)
        center_distance = float(np.linalg.norm(source_center - target_center))

        source_scatter = float(np.mean(np.linalg.norm(source_feat - source_center, axis=1)))
        target_scatter = float(np.mean(np.linalg.norm(target_feat - target_center, axis=1)))
        normalized = center_distance / max(source_scatter + target_scatter, 1e-8)

        result[class_name] = {
            'source_count': int(source_mask.sum()),
            'target_count': int(target_mask.sum()),
            'center_distance': center_distance,
            'source_scatter': source_scatter,
            'target_scatter': target_scatter,
            'normalized_center_distance': float(normalized),
        }
        center_distances.append(center_distance)
        normalized_distances.append(float(normalized))

    result['summary'] = {
        'mean_center_distance': float(np.mean(center_distances)) if center_distances else 0.0,
        'mean_normalized_center_distance': float(np.mean(normalized_distances)) if normalized_distances else 0.0,
    }
    return result


def compute_real_boundary_stats(
    features: np.ndarray,
    domain_labels: np.ndarray,
    boundary_conditions: np.ndarray,
) -> Dict[str, float]:
    real_mask = domain_labels == 1
    real_features = features[real_mask]
    real_boundaries = boundary_conditions[real_mask]

    centers: Dict[int, np.ndarray] = {}
    for boundary in sorted(set(real_boundaries.tolist())):
        mask = real_boundaries == boundary
        if int(mask.sum()) == 0:
            continue
        centers[int(boundary)] = real_features[mask].mean(axis=0)

    pairwise = {}
    distances = []
    keys = sorted(centers.keys())
    for i, left in enumerate(keys):
        for right in keys[i + 1:]:
            distance = float(np.linalg.norm(centers[left] - centers[right]))
            pairwise[f'{left}_vs_{right}'] = distance
            distances.append(distance)

    return {
        'pairwise_center_distance': pairwise,
        'mean_pairwise_center_distance': float(np.mean(distances)) if distances else 0.0,
    }


def compute_projection_embeddings(
    features: np.ndarray,
    seed: int,
    perplexity: float | None = None,
) -> Dict[str, np.ndarray]:
    embeddings: Dict[str, np.ndarray] = {}

    pca = PCA(n_components=2, random_state=seed)
    embeddings['pca'] = pca.fit_transform(features).astype(np.float32)

    n_samples = features.shape[0]
    if perplexity is None:
        perplexity = max(5.0, min(30.0, float((n_samples - 1) // 3)))
    perplexity = min(perplexity, float(max(5, n_samples - 1)))
    perplexity = max(5.0, perplexity)

    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        init='pca',
        learning_rate='auto',
        random_state=seed,
    )
    embeddings['tsne'] = tsne.fit_transform(features).astype(np.float32)
    return embeddings


def save_embeddings_csv(
    output_path: str | Path,
    embeddings: np.ndarray,
    sample_ids: Sequence[str],
    class_labels: np.ndarray,
    domain_labels: np.ndarray,
    boundary_conditions: np.ndarray,
    class_names: Sequence[str],
) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    header = 'sample_id,x,y,class_idx,class_name,domain_idx,domain_name,boundary_condition'
    rows = [header]
    for idx, sample_id in enumerate(sample_ids):
        class_idx = int(class_labels[idx])
        domain_idx = int(domain_labels[idx])
        rows.append(
            ','.join([
                sample_id,
                f'{float(embeddings[idx, 0]):.8f}',
                f'{float(embeddings[idx, 1]):.8f}',
                str(class_idx),
                class_names[class_idx],
                str(domain_idx),
                DOMAIN_NAMES[domain_idx],
                str(int(boundary_conditions[idx])),
            ])
        )

    output_path.write_text('\n'.join(rows), encoding='utf-8')


def save_projection_figure(
    output_path: str | Path,
    coords: np.ndarray,
    class_labels: np.ndarray,
    domain_labels: np.ndarray,
    boundary_conditions: np.ndarray,
    class_names: Sequence[str],
    title: str,
) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    for domain_idx, domain_name in DOMAIN_NAMES.items():
        mask = domain_labels == domain_idx
        axes[0].scatter(
            coords[mask, 0],
            coords[mask, 1],
            s=24,
            alpha=0.75,
            c=DOMAIN_COLORS[domain_idx],
            label=domain_name,
        )
    axes[0].set_title('By Domain')
    axes[0].legend()

    markers = {0: 'o', 1: '^'}
    for class_idx, class_name in enumerate(class_names):
        for domain_idx in DOMAIN_NAMES:
            mask = (class_labels == class_idx) & (domain_labels == domain_idx)
            if int(mask.sum()) == 0:
                continue
            axes[1].scatter(
                coords[mask, 0],
                coords[mask, 1],
                s=24,
                alpha=0.75,
                c=CLASS_COLORS[class_idx],
                marker=markers[domain_idx],
                label=f'{class_name}-{DOMAIN_NAMES[domain_idx]}',
            )
    axes[1].set_title('By Class and Domain')
    axes[1].legend(fontsize=8, ncol=2)

    real_mask = domain_labels == 1
    for boundary in sorted(set(boundary_conditions[real_mask].tolist())):
        mask = real_mask & (boundary_conditions == boundary)
        axes[2].scatter(
            coords[mask, 0],
            coords[mask, 1],
            s=26,
            alpha=0.8,
            c=BOUNDARY_COLORS.get(int(boundary), '#999999'),
            label=f'EI={int(boundary)}',
        )
    axes[2].set_title('Real Domain By Boundary')
    axes[2].legend()

    for axis in axes:
        axis.set_xticks([])
        axis.set_yticks([])
        axis.set_xlabel('')
        axis.set_ylabel('')

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches='tight')
    plt.close(fig)


def build_domain_metrics(
    features: np.ndarray,
    class_labels: np.ndarray,
    domain_labels: np.ndarray,
    boundary_conditions: np.ndarray,
    class_names: Sequence[str],
    seed: int,
) -> Dict:
    standardized = standardize_features(features)
    source_features = standardized[domain_labels == 0]
    target_features = standardized[domain_labels == 1]

    metrics = {
        'sample_counts': {
            'source': int(source_features.shape[0]),
            'real': int(target_features.shape[0]),
        },
        'global': {
            'mmd_rbf': compute_mmd_rbf(source_features, target_features),
            'coral_distance': compute_coral_distance(source_features, target_features),
            'domain_classifier_accuracy': compute_domain_classifier_accuracy(
                standardized,
                domain_labels,
                seed=seed,
            ),
        },
        'class_alignment': compute_class_alignment_metrics(
            standardized,
            class_labels,
            domain_labels,
            class_names=class_names,
        ),
        'real_boundary_shift': compute_real_boundary_stats(
            standardized,
            domain_labels,
            boundary_conditions,
        ),
    }
    return metrics


def save_json(data: Dict, output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding='utf-8')
