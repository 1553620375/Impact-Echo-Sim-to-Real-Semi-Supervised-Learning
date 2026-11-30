#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
指标计算与可视化模块

功能:
    1. 计算分类指标（Accuracy, Precision, Recall, F1, AUC）
    2. 绘制混淆矩阵热力图
    3. 绘制多类 ROC 曲线
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

CLASS_NAMES = ['Delamination', 'Void', 'Honeycomb', 'Dense']


def compute_metrics(y_true: np.ndarray,
                   y_pred: np.ndarray,
                   y_prob: Optional[np.ndarray] = None,
                   class_names: List[str] = CLASS_NAMES) -> Dict:
    """
    计算分类指标

    Args:
        y_true: 真实标签 (N,)
        y_pred: 预测标签 (N,)
        y_prob: 预测概率 (N, num_classes)，可选，用于计算 AUC
        class_names: 类别名称列表

    Returns:
        metrics: 包含所有指标的字典
    """
    num_classes = len(class_names)

    metrics = {
        'accuracy': float(accuracy_score(y_true, y_pred)),
        'macro_precision': float(precision_score(y_true, y_pred, average='macro', zero_division=0)),
        'macro_recall': float(recall_score(y_true, y_pred, average='macro', zero_division=0)),
        'macro_f1': float(f1_score(y_true, y_pred, average='macro', zero_division=0)),
        'weighted_f1': float(f1_score(y_true, y_pred, average='weighted', zero_division=0)),
    }

    # per-class 指标
    per_class_prec = precision_score(y_true, y_pred, average=None, zero_division=0)
    per_class_rec = recall_score(y_true, y_pred, average=None, zero_division=0)
    per_class_f1 = f1_score(y_true, y_pred, average=None, zero_division=0)

    for i, name in enumerate(class_names):
        if i < len(per_class_prec):
            metrics[f'{name}_precision'] = float(per_class_prec[i])
            metrics[f'{name}_recall'] = float(per_class_rec[i])
            metrics[f'{name}_f1'] = float(per_class_f1[i])

    # AUC（需要概率输出）
    if y_prob is not None and y_prob.ndim == 2 and len(np.unique(y_true)) == num_classes:
        try:
            metrics['macro_auc'] = float(
                roc_auc_score(y_true, y_prob, multi_class='ovr', average='macro')
            )
            metrics['weighted_auc'] = float(
                roc_auc_score(y_true, y_prob, multi_class='ovr', average='weighted')
            )
        except Exception as e:
            logger.warning(f"AUC 计算失败: {e}")
            metrics['macro_auc'] = None
            metrics['weighted_auc'] = None
    else:
        metrics['macro_auc'] = None
        metrics['weighted_auc'] = None

    return metrics


def compute_grouped_metrics(y_true: np.ndarray,
                            y_pred: np.ndarray,
                            groups: np.ndarray,
                            y_prob: Optional[np.ndarray] = None,
                            class_names: List[str] = CLASS_NAMES,
                            group_name: str = 'group') -> Dict[str, Dict]:
    """
    计算分组指标，例如边界条件分桶。
    """
    grouped = {}
    unique_groups = sorted(set(groups.tolist()))

    for group in unique_groups:
        mask = groups == group
        if mask.sum() == 0:
            continue

        group_metrics = compute_metrics(
            y_true[mask],
            y_pred[mask],
            y_prob[mask] if y_prob is not None else None,
            class_names=class_names,
        )
        group_metrics['support'] = int(mask.sum())
        grouped[str(group)] = group_metrics

    return {
        'group_name': group_name,
        'groups': grouped,
    }


def summarize_metric_dicts(metric_dicts: List[Dict],
                           metric_keys: Optional[List[str]] = None) -> Dict[str, Dict[str, float]]:
    """
    对多个 fold 的指标做均值和标准差汇总。
    """
    if not metric_dicts:
        return {}

    if metric_keys is None:
        metric_keys = [
            'accuracy',
            'macro_precision',
            'macro_recall',
            'macro_f1',
            'weighted_f1',
        ]

    summary = {}
    for key in metric_keys:
        values = [m[key] for m in metric_dicts if m.get(key) is not None]
        if not values:
            continue
        summary[key] = {
            'mean': float(np.mean(values)),
            'std': float(np.std(values)),
        }
    return summary


def plot_confusion_matrix(y_true: np.ndarray,
                         y_pred: np.ndarray,
                         save_path: str,
                         class_names: List[str] = CLASS_NAMES,
                         title: str = 'Confusion Matrix'):
    """
    绘制归一化混淆矩阵热力图

    Args:
        y_true: 真实标签
        y_pred: 预测标签
        save_path: 保存路径
        class_names: 类别名称
        title: 图表标题
    """
    cm = confusion_matrix(y_true, y_pred)
    # 按行归一化（每行除以该类真实样本数）
    row_sums = cm.sum(axis=1, keepdims=True).astype(float)
    cm_norm = np.divide(
        cm.astype(float),
        row_sums,
        out=np.zeros_like(cm, dtype=float),
        where=row_sums != 0,
    )

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax, data, fmt, subtitle in [
        (axes[0], cm, 'd', 'Count'),
        (axes[1], cm_norm, '.2f', 'Normalized'),
    ]:
        im = ax.imshow(data, interpolation='nearest', cmap='Blues')
        plt.colorbar(im, ax=ax)
        ax.set_xticks(range(len(class_names)))
        ax.set_yticks(range(len(class_names)))
        ax.set_xticklabels(class_names, rotation=45, ha='right')
        ax.set_yticklabels(class_names)
        ax.set_xlabel('Predicted Label')
        ax.set_ylabel('True Label')
        ax.set_title(f'{title} - {subtitle}')

        thresh = data.max() / 2.0
        for i in range(data.shape[0]):
            for j in range(data.shape[1]):
                ax.text(j, i, format(data[i, j], fmt),
                       ha='center', va='center',
                       color='white' if data[i, j] > thresh else 'black',
                       fontsize=9)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    logger.info(f"混淆矩阵已保存: {save_path}")


def plot_roc_curves(y_true: np.ndarray,
                   y_prob: np.ndarray,
                   save_path: str,
                   class_names: List[str] = CLASS_NAMES,
                   title: str = 'ROC Curves'):
    """
    绘制多类 ROC 曲线（One-vs-Rest）

    Args:
        y_true: 真实标签 (N,)
        y_prob: 预测概率 (N, num_classes)
        save_path: 保存路径
        class_names: 类别名称
        title: 图表标题
    """
    num_classes = len(class_names)
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']

    fig, ax = plt.subplots(figsize=(8, 6))

    for i in range(num_classes):
        y_bin = (y_true == i).astype(int)
        if y_bin.sum() == 0:
            continue
        fpr, tpr, _ = roc_curve(y_bin, y_prob[:, i])
        try:
            auc = roc_auc_score(y_bin, y_prob[:, i])
            label = f'{class_names[i]} (AUC={auc:.3f})'
        except Exception:
            label = class_names[i]
        ax.plot(fpr, tpr, color=colors[i % len(colors)], lw=1.5, label=label)

    ax.plot([0, 1], [0, 1], 'k--', lw=1, label='Random')
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title(title)
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    logger.info(f"ROC 曲线已保存: {save_path}")


def save_metrics_json(metrics: Dict, save_path: str):
    """保存指标为 JSON"""
    with open(save_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    logger.info(f"指标已保存: {save_path}")


def save_classification_report(y_true: np.ndarray,
                               y_pred: np.ndarray,
                               save_path: str,
                               class_names: List[str] = CLASS_NAMES):
    """保存分类报告文本"""
    report = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        digits=4,
        zero_division=0,
    )
    with open(save_path, 'w') as f:
        f.write(report)
    logger.info(f"分类报告已保存: {save_path}")


def test_metrics():
    """测试指标计算和可视化"""
    import tempfile, shutil

    print("=" * 50)
    print("Metrics 模块测试")
    print("=" * 50)

    np.random.seed(42)
    n = 200
    y_true = np.random.randint(0, 4, n)
    y_pred = y_true.copy()
    # 引入约 15% 错误
    mask = np.random.rand(n) < 0.15
    y_pred[mask] = np.random.randint(0, 4, mask.sum())
    y_prob = np.random.dirichlet(np.ones(4), n)

    metrics = compute_metrics(y_true, y_pred, y_prob)
    print("\n计算指标:")
    for k, v in metrics.items():
        if v is not None:
            print(f"  {k}: {v:.4f}")

    tmp_dir = tempfile.mkdtemp()
    try:
        plot_confusion_matrix(y_true, y_pred, f"{tmp_dir}/cm.png")
        plot_roc_curves(y_true, y_prob, f"{tmp_dir}/roc.png")
        save_metrics_json(metrics, f"{tmp_dir}/metrics.json")
        save_classification_report(y_true, y_pred, f"{tmp_dir}/report.txt")

        assert Path(f"{tmp_dir}/cm.png").exists()
        assert Path(f"{tmp_dir}/roc.png").exists()
        print("\n[OK] Metrics 模块测试通过")
    finally:
        shutil.rmtree(tmp_dir)


if __name__ == '__main__':
    test_metrics()
