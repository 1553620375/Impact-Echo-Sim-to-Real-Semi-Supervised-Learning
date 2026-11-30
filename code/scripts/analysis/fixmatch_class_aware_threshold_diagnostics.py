#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""FixMatch + Class-aware Threshold 后验诊断脚本。"""

from __future__ import annotations

import argparse
import csv
import logging
import sys
from copy import deepcopy
from pathlib import Path
from typing import Dict, List, Sequence

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CODE_ROOT = PROJECT_ROOT / 'code'
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from core.h5_reader import H5Reader
from scripts.analysis.fixmatch_pseudo_label_diagnostics import (
    FixMatchLabeledProbeDataset,
    FixMatchUnlabeledProbeDataset,
    build_loader,
    build_processor_kwargs,
    load_config,
    load_model,
    parse_thresholds,
    plot_class_distribution,
    plot_confidence_hist,
    save_json,
    select_balanced_subset,
    select_random_subset,
    write_csv,
)
from utils.augmentation import (
    build_fixmatch_strong_signal_augmentation,
    build_fixmatch_weak_signal_augmentation,
)
from utils.metrics import CLASS_NAMES, compute_metrics

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description='FixMatch Class-aware Threshold diagnostics')
    parser.add_argument(
        '--config',
        type=str,
        default=str(PROJECT_ROOT / 'configs' / 'fixmatch_class_aware_threshold.yaml'),
    )
    parser.add_argument('--data_root', type=str, default=str(PROJECT_ROOT))
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--run_dir', type=str, required=True)
    parser.add_argument(
        '--exp_root',
        type=str,
        default=str(PROJECT_ROOT / 'experiments' / '10_fixmatch_class_aware_threshold_diagnostics'),
    )
    parser.add_argument('--run_name', type=str, required=True)
    parser.add_argument('--backbone', type=str, default='resnet50')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--thresholds', type=str, default='0.5,0.7,0.8,0.9,0.95,0.975,0.99')
    parser.add_argument('--max_proxy_samples_per_class', type=int, default=None)
    parser.add_argument('--max_unlabeled_samples', type=int, default=None)
    return parser.parse_args()


def load_last_epoch_stats(run_dir: Path) -> Dict:
    csv_path = run_dir / 'logs' / 'fixmatch_epoch_stats.csv'
    if not csv_path.exists():
        raise FileNotFoundError(f'缺少日志文件: {csv_path}')
    with open(csv_path, 'r', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f'日志文件为空: {csv_path}')
    return rows[-1]


def load_classwise_thresholds(last_epoch_row: Dict) -> np.ndarray:
    thresholds = []
    for class_name in CLASS_NAMES:
        key = f"cat_tau_{class_name.strip().lower()}"
        if key not in last_epoch_row:
            raise KeyError(f'日志中缺少类别阈值字段: {key}')
        thresholds.append(float(last_epoch_row[key]))
    return np.asarray(thresholds, dtype=np.float32)


def load_class_shares(last_epoch_row: Dict) -> np.ndarray:
    shares = []
    for class_name in CLASS_NAMES:
        key = f"cat_share_{class_name.strip().lower()}"
        if key not in last_epoch_row:
            raise KeyError(f'日志中缺少类别占比字段: {key}')
        shares.append(float(last_epoch_row[key]))
    return np.asarray(shares, dtype=np.float32)


def gather_labeled_rows(model, loader, device: str) -> List[Dict]:
    rows: List[Dict] = []
    with torch.no_grad():
        for batch in loader:
            weak = batch['weak'].to(device)
            strong = batch['strong'].to(device)
            labels = batch['label'].cpu().numpy()
            boundaries = batch['boundary_condition'].cpu().numpy()

            weak_logits = model(weak)
            strong_logits = model(strong)
            weak_probs = torch.softmax(weak_logits, dim=-1).cpu().numpy()
            strong_probs = torch.softmax(strong_logits, dim=-1).cpu().numpy()

            weak_pred = weak_probs.argmax(axis=1)
            strong_pred = strong_probs.argmax(axis=1)
            weak_conf = weak_probs.max(axis=1)
            strong_conf = strong_probs.max(axis=1)

            file_paths = batch['file_path']
            file_names = batch['file_name']
            for idx in range(len(file_paths)):
                row = {
                    'file_path': str(file_paths[idx]),
                    'file_name': str(file_names[idx]),
                    'true_label': int(labels[idx]),
                    'true_class_name': CLASS_NAMES[int(labels[idx])],
                    'boundary_condition': int(boundaries[idx]),
                    'weak_pred': int(weak_pred[idx]),
                    'weak_class_name': CLASS_NAMES[int(weak_pred[idx])],
                    'weak_confidence': float(weak_conf[idx]),
                    'strong_pred': int(strong_pred[idx]),
                    'strong_class_name': CLASS_NAMES[int(strong_pred[idx])],
                    'strong_confidence': float(strong_conf[idx]),
                    'weak_strong_agree': int(weak_pred[idx] == strong_pred[idx]),
                }
                rows.append(row)
    return rows


def gather_unlabeled_rows(model, loader, device: str) -> List[Dict]:
    rows: List[Dict] = []
    with torch.no_grad():
        for batch in loader:
            weak = batch['weak'].to(device)
            strong = batch['strong'].to(device)
            weak_logits = model(weak)
            strong_logits = model(strong)
            weak_probs = torch.softmax(weak_logits, dim=-1).cpu().numpy()
            strong_probs = torch.softmax(strong_logits, dim=-1).cpu().numpy()

            weak_pred = weak_probs.argmax(axis=1)
            strong_pred = strong_probs.argmax(axis=1)
            weak_conf = weak_probs.max(axis=1)
            strong_conf = strong_probs.max(axis=1)

            file_paths = batch['file_path']
            file_names = batch['file_name']
            for idx in range(len(file_paths)):
                row = {
                    'file_path': str(file_paths[idx]),
                    'file_name': str(file_names[idx]),
                    'weak_pred': int(weak_pred[idx]),
                    'weak_class_name': CLASS_NAMES[int(weak_pred[idx])],
                    'weak_confidence': float(weak_conf[idx]),
                    'strong_pred': int(strong_pred[idx]),
                    'strong_class_name': CLASS_NAMES[int(strong_pred[idx])],
                    'strong_confidence': float(strong_conf[idx]),
                    'weak_strong_agree': int(weak_pred[idx] == strong_pred[idx]),
                }
                rows.append(row)
    return rows


def summarize_counts(labels: np.ndarray) -> Dict[str, int]:
    return {class_name: int(np.sum(labels == class_idx)) for class_idx, class_name in enumerate(CLASS_NAMES)}


def fixed_mask(pred: np.ndarray, conf: np.ndarray, tau: float) -> np.ndarray:
    _ = pred
    return conf >= tau


def class_aware_mask(pred: np.ndarray, conf: np.ndarray, classwise_tau: np.ndarray) -> np.ndarray:
    return conf >= classwise_tau[pred]


def metrics_for_selection(true_labels: np.ndarray, preds: np.ndarray, mask: np.ndarray) -> Dict:
    if int(mask.sum()) == 0:
        return {}
    return compute_metrics(true_labels[mask], preds[mask], class_names=CLASS_NAMES)


def labeled_threshold_summary(rows: Sequence[Dict], tau: float, classwise_tau: np.ndarray) -> Dict:
    true_labels = np.array([row['true_label'] for row in rows], dtype=np.int64)
    preds = np.array([row['weak_pred'] for row in rows], dtype=np.int64)
    strong_preds = np.array([row['strong_pred'] for row in rows], dtype=np.int64)
    conf = np.array([row['weak_confidence'] for row in rows], dtype=np.float32)

    fixed = fixed_mask(preds, conf, tau)
    cat = class_aware_mask(preds, conf, classwise_tau)
    entered = (~fixed) & cat
    dropped = fixed & (~cat)
    both = fixed & cat

    return {
        'threshold': float(tau),
        'classwise_thresholds': {CLASS_NAMES[idx]: float(classwise_tau[idx]) for idx in range(len(CLASS_NAMES))},
        'fixed_selected': int(fixed.sum()),
        'class_aware_selected': int(cat.sum()),
        'entered_selected': int(entered.sum()),
        'dropped_selected': int(dropped.sum()),
        'both_selected': int(both.sum()),
        'fixed_selected_distribution': summarize_counts(preds[fixed]) if int(fixed.sum()) > 0 else summarize_counts(np.array([], dtype=np.int64)),
        'class_aware_selected_distribution': summarize_counts(preds[cat]) if int(cat.sum()) > 0 else summarize_counts(np.array([], dtype=np.int64)),
        'entered_selected_distribution': summarize_counts(preds[entered]) if int(entered.sum()) > 0 else summarize_counts(np.array([], dtype=np.int64)),
        'dropped_selected_distribution': summarize_counts(preds[dropped]) if int(dropped.sum()) > 0 else summarize_counts(np.array([], dtype=np.int64)),
        'fixed_metrics_selected': metrics_for_selection(true_labels, preds, fixed),
        'class_aware_metrics_selected': metrics_for_selection(true_labels, preds, cat),
        'fixed_strong_agreement': float(np.mean(preds[fixed] == strong_preds[fixed])) if int(fixed.sum()) > 0 else 0.0,
        'class_aware_strong_agreement': float(np.mean(preds[cat] == strong_preds[cat])) if int(cat.sum()) > 0 else 0.0,
    }


def unlabeled_threshold_summary(rows: Sequence[Dict], tau: float, classwise_tau: np.ndarray) -> Dict:
    preds = np.array([row['weak_pred'] for row in rows], dtype=np.int64)
    strong_preds = np.array([row['strong_pred'] for row in rows], dtype=np.int64)
    conf = np.array([row['weak_confidence'] for row in rows], dtype=np.float32)

    fixed = fixed_mask(preds, conf, tau)
    cat = class_aware_mask(preds, conf, classwise_tau)
    entered = (~fixed) & cat
    dropped = fixed & (~cat)
    both = fixed & cat

    return {
        'threshold': float(tau),
        'classwise_thresholds': {CLASS_NAMES[idx]: float(classwise_tau[idx]) for idx in range(len(CLASS_NAMES))},
        'fixed_selected': int(fixed.sum()),
        'class_aware_selected': int(cat.sum()),
        'entered_selected': int(entered.sum()),
        'dropped_selected': int(dropped.sum()),
        'both_selected': int(both.sum()),
        'all_distribution': summarize_counts(preds),
        'fixed_selected_distribution': summarize_counts(preds[fixed]) if int(fixed.sum()) > 0 else summarize_counts(np.array([], dtype=np.int64)),
        'class_aware_selected_distribution': summarize_counts(preds[cat]) if int(cat.sum()) > 0 else summarize_counts(np.array([], dtype=np.int64)),
        'entered_selected_distribution': summarize_counts(preds[entered]) if int(entered.sum()) > 0 else summarize_counts(np.array([], dtype=np.int64)),
        'dropped_selected_distribution': summarize_counts(preds[dropped]) if int(dropped.sum()) > 0 else summarize_counts(np.array([], dtype=np.int64)),
        'fixed_strong_agreement': float(np.mean(preds[fixed] == strong_preds[fixed])) if int(fixed.sum()) > 0 else 0.0,
        'class_aware_strong_agreement': float(np.mean(preds[cat] == strong_preds[cat])) if int(cat.sum()) > 0 else 0.0,
    }


def plot_dual_class_distribution(a_counts: Dict[str, int], b_counts: Dict[str, int], output_path: Path, title: str, label_a: str, label_b: str) -> None:
    labels = list(a_counts.keys())
    x = np.arange(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - width / 2, [a_counts[k] for k in labels], width, label=label_a)
    ax.bar(x + width / 2, [b_counts[k] for k in labels], width, label=label_b)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel('Count')
    ax.set_title(title)
    ax.legend()
    ax.grid(True, axis='y', alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches='tight')
    plt.close(fig)


def run_diagnostics(args) -> Dict:
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    config = deepcopy(load_config(args.config))
    processor_kwargs = build_processor_kwargs(config)
    weak_aug = build_fixmatch_weak_signal_augmentation(config.get('augmentation', {}).get('fixmatch', {}).get('weak', {}))
    strong_aug = build_fixmatch_strong_signal_augmentation(config.get('augmentation', {}).get('fixmatch', {}).get('strong', {}))
    tau_default = float(config.get('semi_supervised', {}).get('confidence_threshold', 0.95))
    thresholds = parse_thresholds(args.thresholds)
    if tau_default not in thresholds:
        thresholds = sorted(thresholds + [tau_default])

    exp_dir = Path(args.exp_root) / args.run_name
    exp_dir.mkdir(parents=True, exist_ok=True)
    run_dir = Path(args.run_dir).expanduser().resolve()

    model = load_model(
        backbone=args.backbone,
        checkpoint_path=str(Path(args.checkpoint).expanduser().resolve()),
        num_classes=len(CLASS_NAMES),
        device=args.device,
    )

    last_epoch_row = load_last_epoch_stats(run_dir)
    classwise_tau = load_classwise_thresholds(last_epoch_row)
    class_shares = load_class_shares(last_epoch_row)

    reader = H5Reader(args.data_root)
    proxy_files = reader.collect_files(subset='test', source='real', labeled=True)
    proxy_files = select_balanced_subset(proxy_files, reader, args.max_proxy_samples_per_class, args.seed)
    unlabeled_files = reader.collect_files(subset='train', source='real', labeled=False)
    unlabeled_files = select_random_subset(unlabeled_files, args.max_unlabeled_samples, args.seed)

    proxy_dataset = FixMatchLabeledProbeDataset(
        data_root=args.data_root,
        file_paths=proxy_files,
        weak_transform=weak_aug,
        strong_transform=strong_aug,
        processor_kwargs=processor_kwargs,
        to_rgb=config.get('signal', {}).get('to_rgb', True),
    )
    unlabeled_dataset = FixMatchUnlabeledProbeDataset(
        data_root=args.data_root,
        file_paths=unlabeled_files,
        weak_transform=weak_aug,
        strong_transform=strong_aug,
        processor_kwargs=processor_kwargs,
        to_rgb=config.get('signal', {}).get('to_rgb', True),
    )

    proxy_rows = gather_labeled_rows(model, build_loader(proxy_dataset, args.batch_size, args.num_workers), args.device)
    unlabeled_rows = gather_unlabeled_rows(model, build_loader(unlabeled_dataset, args.batch_size, args.num_workers), args.device)

    write_csv(proxy_rows, exp_dir / 'proxy_predictions.csv')
    write_csv(unlabeled_rows, exp_dir / 'unlabeled_predictions.csv')

    proxy_default = labeled_threshold_summary(proxy_rows, tau_default, classwise_tau)
    unlabeled_default = unlabeled_threshold_summary(unlabeled_rows, tau_default, classwise_tau)

    summary = {
        'setup': {
            'checkpoint': str(Path(args.checkpoint).expanduser().resolve()),
            'run_dir': str(run_dir),
            'backbone': args.backbone,
            'default_threshold': tau_default,
            'proxy_samples': int(len(proxy_rows)),
            'unlabeled_samples': int(len(unlabeled_rows)),
        },
        'class_aware_threshold': {
            'classwise_thresholds_final': {CLASS_NAMES[idx]: float(classwise_tau[idx]) for idx in range(len(CLASS_NAMES))},
            'class_shares_final': {CLASS_NAMES[idx]: float(class_shares[idx]) for idx in range(len(CLASS_NAMES))},
        },
        'proxy_threshold_default': proxy_default,
        'unlabeled_threshold_default': unlabeled_default,
    }
    save_json(summary, exp_dir / 'summary.json')
    save_json(proxy_default, exp_dir / 'proxy_threshold_default_summary.json')
    save_json(unlabeled_default, exp_dir / 'unlabeled_threshold_default_summary.json')

    plot_dual_class_distribution(
        proxy_default['fixed_selected_distribution'],
        proxy_default['class_aware_selected_distribution'],
        exp_dir / 'proxy_selected_distribution_fixed_vs_classaware.png',
        f'Proxy Selected Predictions @ tau={tau_default}',
        label_a='fixed',
        label_b='class-aware',
    )
    plot_dual_class_distribution(
        unlabeled_default['fixed_selected_distribution'],
        unlabeled_default['class_aware_selected_distribution'],
        exp_dir / 'unlabeled_selected_distribution_fixed_vs_classaware.png',
        f'Unlabeled Selected Predictions @ tau={tau_default}',
        label_a='fixed',
        label_b='class-aware',
    )
    plot_class_distribution(
        unlabeled_default['entered_selected_distribution'],
        exp_dir / 'unlabeled_entered_selected_distribution.png',
        title=f'Unlabeled Newly Selected By Class-aware Threshold @ tau={tau_default}',
    )
    plot_confidence_hist(
        np.array([row['weak_confidence'] for row in proxy_rows], dtype=np.float32),
        exp_dir / 'proxy_confidence_hist.png',
        title='Proxy Weak-view Confidence',
    )
    plot_confidence_hist(
        np.array([row['weak_confidence'] for row in unlabeled_rows], dtype=np.float32),
        exp_dir / 'unlabeled_confidence_hist.png',
        title='Unlabeled Weak-view Confidence',
    )

    logger.info('FixMatch Class-aware Threshold 诊断输出: %s', exp_dir)
    return summary


def main():
    args = parse_args()
    run_diagnostics(args)


if __name__ == '__main__':
    main()
