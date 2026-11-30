#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""跨域置信度与校准分析工具。"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, f1_score


def _safe_mean(values: np.ndarray) -> float:
    if values.size == 0:
        return 0.0
    return float(np.mean(values))


def _present_labels(y_true: np.ndarray) -> List[int]:
    return sorted(np.unique(np.asarray(y_true, dtype=np.int64)).tolist())


def _balanced_accuracy_present(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    labels = _present_labels(y_true)
    if not labels:
        return 0.0
    recalls = []
    for label in labels:
        mask = y_true == label
        recalls.append(float(np.mean(y_pred[mask] == label)) if int(mask.sum()) > 0 else 0.0)
    return float(np.mean(recalls))


def _macro_f1_present(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    labels = _present_labels(y_true)
    if not labels:
        return 0.0
    return float(f1_score(y_true, y_pred, average='macro', labels=labels, zero_division=0))


def extract_prediction_statistics(probabilities: np.ndarray) -> Dict[str, np.ndarray]:
    if probabilities.ndim != 2:
        raise ValueError('probabilities 必须是二维数组')

    predictions = np.argmax(probabilities, axis=1)
    confidences = np.max(probabilities, axis=1)
    sorted_probs = np.sort(probabilities, axis=1)
    margins = sorted_probs[:, -1] - sorted_probs[:, -2] if probabilities.shape[1] >= 2 else sorted_probs[:, -1]
    entropy = -np.sum(probabilities * np.log(np.clip(probabilities, 1e-12, 1.0)), axis=1)
    return {
        'predictions': predictions.astype(np.int64),
        'confidences': confidences.astype(np.float32),
        'margins': margins.astype(np.float32),
        'entropy': entropy.astype(np.float32),
    }


def compute_reliability_table(
    confidences: np.ndarray,
    correctness: np.ndarray,
    n_bins: int = 15,
) -> List[Dict]:
    confidences = np.asarray(confidences, dtype=np.float32)
    correctness = np.asarray(correctness, dtype=np.float32)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)

    rows: List[Dict] = []
    for idx in range(n_bins):
        left = float(bin_edges[idx])
        right = float(bin_edges[idx + 1])
        if idx == n_bins - 1:
            mask = (confidences >= left) & (confidences <= right)
        else:
            mask = (confidences >= left) & (confidences < right)

        support = int(mask.sum())
        if support > 0:
            accuracy = float(np.mean(correctness[mask]))
            confidence = float(np.mean(confidences[mask]))
            gap = abs(accuracy - confidence)
        else:
            accuracy = 0.0
            confidence = 0.0
            gap = 0.0

        rows.append({
            'bin_idx': idx,
            'left': left,
            'right': right,
            'mid': float((left + right) / 2.0),
            'support': support,
            'fraction': float(support / max(len(confidences), 1)),
            'accuracy': accuracy,
            'confidence': confidence,
            'gap': gap,
        })
    return rows


def compute_ece_from_table(table: Sequence[Dict]) -> float:
    return float(sum(row['fraction'] * row['gap'] for row in table))


def compute_mce_from_table(table: Sequence[Dict]) -> float:
    if not table:
        return 0.0
    return float(max(row['gap'] for row in table))


def compute_multiclass_brier(y_true: np.ndarray, probabilities: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float32)
    one_hot = np.eye(probabilities.shape[1], dtype=np.float32)[y_true]
    return float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1)))


def compute_multiclass_nll(y_true: np.ndarray, probabilities: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float32)
    selected = probabilities[np.arange(len(y_true)), y_true]
    return float(np.mean(-np.log(np.clip(selected, 1e-12, 1.0))))


def compute_calibration_metrics(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    n_bins: int = 15,
) -> Dict:
    y_true = np.asarray(y_true, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float32)
    stats = extract_prediction_statistics(probabilities)
    y_pred = stats['predictions']
    confidences = stats['confidences']
    margins = stats['margins']
    entropy = stats['entropy']
    correctness = (y_pred == y_true).astype(np.float32)
    reliability_table = compute_reliability_table(confidences, correctness, n_bins=n_bins)

    return {
        'support': int(len(y_true)),
        'accuracy': float(accuracy_score(y_true, y_pred)),
        'balanced_accuracy': _balanced_accuracy_present(y_true, y_pred),
        'macro_f1': _macro_f1_present(y_true, y_pred),
        'mean_confidence': float(np.mean(confidences)),
        'mean_margin': float(np.mean(margins)),
        'mean_entropy': float(np.mean(entropy)),
        'confidence_accuracy_gap': float(np.mean(confidences) - np.mean(correctness)),
        'high_conf_error_rate_080': float(np.mean((confidences >= 0.80) & (correctness == 0.0))),
        'high_conf_error_rate_090': float(np.mean((confidences >= 0.90) & (correctness == 0.0))),
        'high_conf_error_rate_095': float(np.mean((confidences >= 0.95) & (correctness == 0.0))),
        'ece': compute_ece_from_table(reliability_table),
        'mce': compute_mce_from_table(reliability_table),
        'brier_score': compute_multiclass_brier(y_true, probabilities),
        'nll': compute_multiclass_nll(y_true, probabilities),
        'reliability_table': reliability_table,
    }


def balanced_subset_indices(y_true: np.ndarray, seed: int) -> np.ndarray:
    y_true = np.asarray(y_true, dtype=np.int64)
    unique_classes = sorted(np.unique(y_true).tolist())
    if not unique_classes:
        return np.array([], dtype=np.int64)

    counts = [int(np.sum(y_true == class_idx)) for class_idx in unique_classes]
    min_count = min(counts)
    if min_count <= 0:
        return np.array([], dtype=np.int64)

    rng = np.random.default_rng(seed)
    indices: List[int] = []
    for class_idx in unique_classes:
        class_indices = np.where(y_true == class_idx)[0]
        chosen = rng.choice(class_indices, size=min_count, replace=False)
        indices.extend(chosen.tolist())
    return np.array(sorted(indices), dtype=np.int64)


def compute_groupwise_calibration_metrics(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    groups: np.ndarray,
    n_bins: int = 15,
) -> List[Dict]:
    y_true = np.asarray(y_true, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float32)
    groups = np.asarray(groups)

    rows: List[Dict] = []
    for group in sorted(np.unique(groups).tolist()):
        mask = groups == group
        if int(mask.sum()) == 0:
            continue
        metrics = compute_calibration_metrics(y_true[mask], probabilities[mask], n_bins=n_bins)
        metrics['group'] = group
        rows.append(metrics)
    return rows


def compute_threshold_sweep(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    thresholds: Sequence[float],
) -> List[Dict]:
    y_true = np.asarray(y_true, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float32)
    stats = extract_prediction_statistics(probabilities)
    y_pred = stats['predictions']
    confidences = stats['confidences']

    rows: List[Dict] = []
    for tau in thresholds:
        mask = confidences >= float(tau)
        selected = int(mask.sum())
        record = {
            'threshold': float(tau),
            'selected_samples': selected,
            'coverage': float(selected / max(len(y_true), 1)),
            'mean_confidence_selected': float(np.mean(confidences[mask])) if selected > 0 else 0.0,
        }
        if selected > 0:
            record.update({
                'accuracy': float(accuracy_score(y_true[mask], y_pred[mask])),
                'balanced_accuracy': _balanced_accuracy_present(y_true[mask], y_pred[mask]),
                'macro_f1': _macro_f1_present(y_true[mask], y_pred[mask]),
            })
        else:
            record.update({
                'accuracy': 0.0,
                'balanced_accuracy': 0.0,
                'macro_f1': 0.0,
            })
        record['risk'] = float(1.0 - record['accuracy'])
        rows.append(record)
    return rows


def compute_aurc(threshold_rows: Sequence[Dict]) -> float:
    if len(threshold_rows) < 2:
        return 0.0
    sorted_rows = sorted(threshold_rows, key=lambda row: row['coverage'])
    coverage = np.array([row['coverage'] for row in sorted_rows], dtype=np.float32)
    risk = np.array([row['risk'] for row in sorted_rows], dtype=np.float32)
    return float(np.trapz(risk, coverage))


def summarize_correct_wrong_confidence(
    confidences: np.ndarray,
    correctness: np.ndarray,
) -> List[Dict]:
    confidences = np.asarray(confidences, dtype=np.float32)
    correctness = np.asarray(correctness, dtype=np.int64)
    rows: List[Dict] = []
    for group_name, mask in [('correct', correctness == 1), ('wrong', correctness == 0)]:
        group_values = confidences[mask]
        rows.append({
            'group': group_name,
            'support': int(group_values.size),
            'mean_confidence': _safe_mean(group_values),
            'std_confidence': float(np.std(group_values)) if group_values.size > 0 else 0.0,
            'median_confidence': float(np.median(group_values)) if group_values.size > 0 else 0.0,
            'p25_confidence': float(np.percentile(group_values, 25)) if group_values.size > 0 else 0.0,
            'p75_confidence': float(np.percentile(group_values, 75)) if group_values.size > 0 else 0.0,
            'fraction_of_dataset': float(group_values.size / max(confidences.size, 1)),
            'high_conf_fraction_080': float(np.mean(group_values >= 0.80)) if group_values.size > 0 else 0.0,
            'high_conf_fraction_090': float(np.mean(group_values >= 0.90)) if group_values.size > 0 else 0.0,
            'high_conf_fraction_095': float(np.mean(group_values >= 0.95)) if group_values.size > 0 else 0.0,
        })
    return rows


def compute_fixmatch_consistency_calibration(
    weak_confidences: np.ndarray,
    weak_correctness: np.ndarray,
    strong_correctness: np.ndarray,
    agreement: np.ndarray,
    n_bins: int = 15,
) -> List[Dict]:
    weak_confidences = np.asarray(weak_confidences, dtype=np.float32)
    weak_correctness = np.asarray(weak_correctness, dtype=np.float32)
    strong_correctness = np.asarray(strong_correctness, dtype=np.float32)
    agreement = np.asarray(agreement, dtype=np.int64)

    table = compute_reliability_table(weak_confidences, weak_correctness, n_bins=n_bins)
    rows: List[Dict] = []
    for bin_row in table:
        left = bin_row['left']
        right = bin_row['right']
        if bin_row['bin_idx'] == n_bins - 1:
            mask = (weak_confidences >= left) & (weak_confidences <= right)
        else:
            mask = (weak_confidences >= left) & (weak_confidences < right)

        support = int(mask.sum())
        agree_mask = mask & (agreement == 1)
        disagree_mask = mask & (agreement == 0)
        rows.append({
            'bin_idx': int(bin_row['bin_idx']),
            'left': float(left),
            'right': float(right),
            'mid': float(bin_row['mid']),
            'support': support,
            'mean_weak_confidence': float(np.mean(weak_confidences[mask])) if support > 0 else 0.0,
            'weak_accuracy': float(np.mean(weak_correctness[mask])) if support > 0 else 0.0,
            'strong_accuracy': float(np.mean(strong_correctness[mask])) if support > 0 else 0.0,
            'agreement_rate': float(np.mean(agreement[mask])) if support > 0 else 0.0,
            'agree_support': int(agree_mask.sum()),
            'agree_accuracy': float(np.mean(weak_correctness[agree_mask])) if int(agree_mask.sum()) > 0 else 0.0,
            'disagree_support': int(disagree_mask.sum()),
            'disagree_accuracy': float(np.mean(weak_correctness[disagree_mask])) if int(disagree_mask.sum()) > 0 else 0.0,
        })
    return rows


def plot_reliability_diagram(
    table: Sequence[Dict],
    output_path: str | Path,
    title: str,
) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    mids = [row['mid'] for row in table]
    accuracy = [row['accuracy'] for row in table]
    confidence = [row['confidence'] for row in table]
    width = 1.0 / max(len(table), 1)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(mids, accuracy, width=width * 0.9, color='#4c78a8', alpha=0.75, label='Accuracy')
    ax.plot(mids, confidence, color='#e45756', marker='o', label='Confidence')
    ax.plot([0, 1], [0, 1], '--', color='black', linewidth=1.0, label='Perfect calibration')
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel('Confidence bin')
    ax.set_ylabel('Accuracy / Confidence')
    ax.set_title(title)
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches='tight')
    plt.close(fig)


def plot_group_reliability_diagrams(
    group_tables: Sequence[tuple[str, Sequence[Dict]]],
    output_path: str | Path,
    title: str,
    n_cols: int = 2,
) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    group_tables = list(group_tables)
    if not group_tables:
        return

    n_rows = int(np.ceil(len(group_tables) / max(n_cols, 1)))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6 * n_cols, 4 * n_rows), squeeze=False)
    axes_flat = axes.flatten()

    for ax, (group_name, table) in zip(axes_flat, group_tables):
        mids = [row['mid'] for row in table]
        accuracy = [row['accuracy'] for row in table]
        confidence = [row['confidence'] for row in table]
        width = 1.0 / max(len(table), 1)

        ax.bar(mids, accuracy, width=width * 0.9, color='#4c78a8', alpha=0.75)
        ax.plot(mids, confidence, color='#e45756', marker='o')
        ax.plot([0, 1], [0, 1], '--', color='black', linewidth=1.0)
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.set_title(str(group_name))
        ax.grid(True, alpha=0.25)

    for ax in axes_flat[len(group_tables):]:
        ax.axis('off')

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches='tight')
    plt.close(fig)


def plot_risk_coverage_curves(
    sweep_rows_by_view: Dict[str, Sequence[Dict]],
    output_path: str | Path,
    title: str,
) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 5))
    for view_name, rows in sweep_rows_by_view.items():
        sorted_rows = sorted(rows, key=lambda row: row['coverage'])
        coverage = [row['coverage'] for row in sorted_rows]
        risk = [row['risk'] for row in sorted_rows]
        ax.plot(coverage, risk, marker='o', label=view_name)

    ax.set_xlabel('Coverage')
    ax.set_ylabel('Risk = 1 - Accuracy')
    ax.set_title(title)
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches='tight')
    plt.close(fig)


def plot_correct_wrong_confidence_hist(
    confidences: np.ndarray,
    correctness: np.ndarray,
    output_path: str | Path,
    title: str,
) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    confidences = np.asarray(confidences, dtype=np.float32)
    correctness = np.asarray(correctness, dtype=np.int64)
    correct_values = confidences[correctness == 1]
    wrong_values = confidences[correctness == 0]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(correct_values, bins=15, alpha=0.65, label='Correct', color='#54a24b', edgecolor='black')
    ax.hist(wrong_values, bins=15, alpha=0.65, label='Wrong', color='#e45756', edgecolor='black')
    ax.set_xlabel('Confidence')
    ax.set_ylabel('Count')
    ax.set_title(title)
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches='tight')
    plt.close(fig)


def plot_confidence_boxplot(
    confidences: np.ndarray,
    groups: np.ndarray,
    group_order: Sequence,
    output_path: str | Path,
    title: str,
    x_label: str,
    tick_labels: Sequence[str] | None = None,
) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    confidences = np.asarray(confidences, dtype=np.float32)
    groups = np.asarray(groups)
    box_data = [confidences[groups == group] for group in group_order]

    fig, ax = plt.subplots(figsize=(8, 5))
    labels = list(tick_labels) if tick_labels is not None else [str(group) for group in group_order]
    ax.boxplot(box_data, labels=labels, patch_artist=True)
    ax.set_xlabel(x_label)
    ax.set_ylabel('Confidence')
    ax.set_title(title)
    ax.grid(True, axis='y', alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches='tight')
    plt.close(fig)


def plot_fixmatch_consistency_calibration(
    rows: Sequence[Dict],
    output_path: str | Path,
    title: str,
) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return

    mids = [row['mid'] for row in rows]
    weak_acc = [row['weak_accuracy'] for row in rows]
    strong_acc = [row['strong_accuracy'] for row in rows]
    agreement_rate = [row['agreement_rate'] for row in rows]
    agree_acc = [row['agree_accuracy'] for row in rows]
    disagree_acc = [row['disagree_accuracy'] for row in rows]

    fig, axes = plt.subplots(2, 1, figsize=(8, 8), sharex=True)

    axes[0].plot(mids, weak_acc, marker='o', label='weak_accuracy')
    axes[0].plot(mids, strong_acc, marker='s', label='strong_accuracy')
    axes[0].plot(mids, agreement_rate, marker='^', label='agreement_rate')
    axes[0].set_ylabel('Metric')
    axes[0].set_title(title)
    axes[0].grid(True, alpha=0.25)
    axes[0].legend()

    axes[1].plot(mids, agree_acc, marker='o', label='agree_accuracy')
    axes[1].plot(mids, disagree_acc, marker='s', label='disagree_accuracy')
    axes[1].set_xlabel('Weak-view confidence bin')
    axes[1].set_ylabel('Accuracy')
    axes[1].grid(True, alpha=0.25)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches='tight')
    plt.close(fig)


def write_rows_csv(rows: Sequence[Dict], output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        output_path.write_text('', encoding='utf-8')
        return

    import csv

    fieldnames: List[str] = []
    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)

    with open(output_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_json(data: Dict, output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    import json

    output_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding='utf-8')
