#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""FixMatch + Distribution Alignment 后验诊断脚本。"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from copy import deepcopy
from pathlib import Path
from typing import Dict, List, Optional, Sequence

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
from utils.distribution_alignment import DistributionAlignment
from utils.metrics import CLASS_NAMES, compute_metrics

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description='FixMatch Distribution Alignment diagnostics')
    parser.add_argument(
        '--config',
        type=str,
        default=str(PROJECT_ROOT / 'configs' / 'fixmatch_distribution_alignment.yaml'),
    )
    parser.add_argument('--data_root', type=str, default=str(PROJECT_ROOT))
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--run_dir', type=str, required=True)
    parser.add_argument(
        '--exp_root',
        type=str,
        default=str(PROJECT_ROOT / 'experiments' / '11_fixmatch_distribution_alignment_diagnostics'),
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


def build_da_from_run(config: Dict, last_epoch_row: Dict) -> DistributionAlignment:
    da_cfg = config.get('semi_supervised', {}).get('distribution_alignment', {})
    if not da_cfg.get('enabled', False):
        raise ValueError('当前配置未启用 Distribution Alignment')

    da = DistributionAlignment(
        num_classes=len(CLASS_NAMES),
        target_distribution=da_cfg.get('target_distribution'),
        ema_momentum=float(da_cfg.get('ema_momentum', 0.999)),
        eps=float(da_cfg.get('eps', 1e-6)),
    )
    running = []
    for class_name in CLASS_NAMES:
        key = f"da_running_{class_name.strip().lower()}"
        if key not in last_epoch_row:
            raise KeyError(f'日志中缺少 DA 运行分布字段: {key}')
        running.append(float(last_epoch_row[key]))
    da.running_model_distribution = torch.tensor(running, dtype=torch.float32)
    da.running_model_distribution = da.running_model_distribution / da.running_model_distribution.sum().clamp_min(da.eps)
    da.initialized = True
    return da


def gather_labeled_rows(model, loader, device: str, da: DistributionAlignment) -> List[Dict]:
    rows: List[Dict] = []
    with torch.no_grad():
        for batch in loader:
            weak = batch['weak'].to(device)
            strong = batch['strong'].to(device)
            labels = batch['label'].cpu().numpy()
            boundaries = batch['boundary_condition'].cpu().numpy()

            weak_logits = model(weak)
            strong_logits = model(strong)
            raw_probs = torch.softmax(weak_logits, dim=-1)
            aligned_probs = da.align(raw_probs)
            strong_probs = torch.softmax(strong_logits, dim=-1)

            raw_probs_np = raw_probs.cpu().numpy()
            aligned_probs_np = aligned_probs.cpu().numpy()
            strong_probs_np = strong_probs.cpu().numpy()

            raw_pred = raw_probs_np.argmax(axis=1)
            aligned_pred = aligned_probs_np.argmax(axis=1)
            strong_pred = strong_probs_np.argmax(axis=1)
            raw_conf = raw_probs_np.max(axis=1)
            aligned_conf = aligned_probs_np.max(axis=1)
            strong_conf = strong_probs_np.max(axis=1)

            file_paths = batch['file_path']
            file_names = batch['file_name']
            for idx in range(len(file_paths)):
                row = {
                    'file_path': str(file_paths[idx]),
                    'file_name': str(file_names[idx]),
                    'true_label': int(labels[idx]),
                    'true_class_name': CLASS_NAMES[int(labels[idx])],
                    'boundary_condition': int(boundaries[idx]),
                    'raw_pred': int(raw_pred[idx]),
                    'raw_class_name': CLASS_NAMES[int(raw_pred[idx])],
                    'raw_confidence': float(raw_conf[idx]),
                    'aligned_pred': int(aligned_pred[idx]),
                    'aligned_class_name': CLASS_NAMES[int(aligned_pred[idx])],
                    'aligned_confidence': float(aligned_conf[idx]),
                    'strong_pred': int(strong_pred[idx]),
                    'strong_class_name': CLASS_NAMES[int(strong_pred[idx])],
                    'strong_confidence': float(strong_conf[idx]),
                    'raw_aligned_changed': int(raw_pred[idx] != aligned_pred[idx]),
                    'aligned_strong_agree': int(aligned_pred[idx] == strong_pred[idx]),
                }
                for class_idx, class_name in enumerate(CLASS_NAMES):
                    key = class_name.strip().lower()
                    row[f'raw_prob_{key}'] = float(raw_probs_np[idx, class_idx])
                    row[f'aligned_prob_{key}'] = float(aligned_probs_np[idx, class_idx])
                rows.append(row)
    return rows


def gather_unlabeled_rows(model, loader, device: str, da: DistributionAlignment) -> List[Dict]:
    rows: List[Dict] = []
    with torch.no_grad():
        for batch in loader:
            weak = batch['weak'].to(device)
            strong = batch['strong'].to(device)

            weak_logits = model(weak)
            strong_logits = model(strong)
            raw_probs = torch.softmax(weak_logits, dim=-1)
            aligned_probs = da.align(raw_probs)
            strong_probs = torch.softmax(strong_logits, dim=-1)

            raw_probs_np = raw_probs.cpu().numpy()
            aligned_probs_np = aligned_probs.cpu().numpy()
            strong_probs_np = strong_probs.cpu().numpy()

            raw_pred = raw_probs_np.argmax(axis=1)
            aligned_pred = aligned_probs_np.argmax(axis=1)
            strong_pred = strong_probs_np.argmax(axis=1)
            raw_conf = raw_probs_np.max(axis=1)
            aligned_conf = aligned_probs_np.max(axis=1)
            strong_conf = strong_probs_np.max(axis=1)

            file_paths = batch['file_path']
            file_names = batch['file_name']
            for idx in range(len(file_paths)):
                row = {
                    'file_path': str(file_paths[idx]),
                    'file_name': str(file_names[idx]),
                    'raw_pred': int(raw_pred[idx]),
                    'raw_class_name': CLASS_NAMES[int(raw_pred[idx])],
                    'raw_confidence': float(raw_conf[idx]),
                    'aligned_pred': int(aligned_pred[idx]),
                    'aligned_class_name': CLASS_NAMES[int(aligned_pred[idx])],
                    'aligned_confidence': float(aligned_conf[idx]),
                    'strong_pred': int(strong_pred[idx]),
                    'strong_class_name': CLASS_NAMES[int(strong_pred[idx])],
                    'strong_confidence': float(strong_conf[idx]),
                    'raw_aligned_changed': int(raw_pred[idx] != aligned_pred[idx]),
                    'aligned_strong_agree': int(aligned_pred[idx] == strong_pred[idx]),
                }
                for class_idx, class_name in enumerate(CLASS_NAMES):
                    key = class_name.strip().lower()
                    row[f'raw_prob_{key}'] = float(raw_probs_np[idx, class_idx])
                    row[f'aligned_prob_{key}'] = float(aligned_probs_np[idx, class_idx])
                rows.append(row)
    return rows


def summarize_counts(labels: np.ndarray) -> Dict[str, int]:
    return {class_name: int(np.sum(labels == class_idx)) for class_idx, class_name in enumerate(CLASS_NAMES)}


def transition_counts(source_labels: np.ndarray, target_labels: np.ndarray) -> Dict[str, Dict[str, int]]:
    result: Dict[str, Dict[str, int]] = {}
    for src_idx, src_name in enumerate(CLASS_NAMES):
        row: Dict[str, int] = {}
        src_mask = source_labels == src_idx
        for tgt_idx, tgt_name in enumerate(CLASS_NAMES):
            row[tgt_name] = int(np.sum(src_mask & (target_labels == tgt_idx)))
        result[src_name] = row
    return result


def threshold_summary_labeled(rows: Sequence[Dict], tau: float) -> Dict:
    true_labels = np.array([row['true_label'] for row in rows], dtype=np.int64)
    raw_pred = np.array([row['raw_pred'] for row in rows], dtype=np.int64)
    aligned_pred = np.array([row['aligned_pred'] for row in rows], dtype=np.int64)
    raw_conf = np.array([row['raw_confidence'] for row in rows], dtype=np.float32)
    aligned_conf = np.array([row['aligned_confidence'] for row in rows], dtype=np.float32)

    raw_mask = raw_conf >= tau
    aligned_mask = aligned_conf >= tau
    entered_mask = (~raw_mask) & aligned_mask
    dropped_mask = raw_mask & (~aligned_mask)
    both_mask = raw_mask & aligned_mask

    def metrics_for(mask: np.ndarray, preds: np.ndarray) -> Dict:
        if int(mask.sum()) == 0:
            return {}
        return compute_metrics(true_labels[mask], preds[mask], class_names=CLASS_NAMES)

    return {
        'threshold': float(tau),
        'raw_selected': int(raw_mask.sum()),
        'aligned_selected': int(aligned_mask.sum()),
        'entered_selected': int(entered_mask.sum()),
        'dropped_selected': int(dropped_mask.sum()),
        'both_selected': int(both_mask.sum()),
        'raw_selected_distribution': summarize_counts(raw_pred[raw_mask]) if int(raw_mask.sum()) > 0 else summarize_counts(np.array([], dtype=np.int64)),
        'aligned_selected_distribution': summarize_counts(aligned_pred[aligned_mask]) if int(aligned_mask.sum()) > 0 else summarize_counts(np.array([], dtype=np.int64)),
        'entered_selected_distribution': summarize_counts(aligned_pred[entered_mask]) if int(entered_mask.sum()) > 0 else summarize_counts(np.array([], dtype=np.int64)),
        'dropped_selected_distribution': summarize_counts(raw_pred[dropped_mask]) if int(dropped_mask.sum()) > 0 else summarize_counts(np.array([], dtype=np.int64)),
        'raw_metrics_selected': metrics_for(raw_mask, raw_pred),
        'aligned_metrics_selected': metrics_for(aligned_mask, aligned_pred),
    }


def threshold_summary_unlabeled(rows: Sequence[Dict], tau: float) -> Dict:
    raw_pred = np.array([row['raw_pred'] for row in rows], dtype=np.int64)
    aligned_pred = np.array([row['aligned_pred'] for row in rows], dtype=np.int64)
    raw_conf = np.array([row['raw_confidence'] for row in rows], dtype=np.float32)
    aligned_conf = np.array([row['aligned_confidence'] for row in rows], dtype=np.float32)
    raw_mask = raw_conf >= tau
    aligned_mask = aligned_conf >= tau
    entered_mask = (~raw_mask) & aligned_mask
    dropped_mask = raw_mask & (~aligned_mask)
    both_mask = raw_mask & aligned_mask

    return {
        'threshold': float(tau),
        'raw_selected': int(raw_mask.sum()),
        'aligned_selected': int(aligned_mask.sum()),
        'entered_selected': int(entered_mask.sum()),
        'dropped_selected': int(dropped_mask.sum()),
        'both_selected': int(both_mask.sum()),
        'raw_all_distribution': summarize_counts(raw_pred),
        'aligned_all_distribution': summarize_counts(aligned_pred),
        'raw_selected_distribution': summarize_counts(raw_pred[raw_mask]) if int(raw_mask.sum()) > 0 else summarize_counts(np.array([], dtype=np.int64)),
        'aligned_selected_distribution': summarize_counts(aligned_pred[aligned_mask]) if int(aligned_mask.sum()) > 0 else summarize_counts(np.array([], dtype=np.int64)),
        'entered_selected_distribution': summarize_counts(aligned_pred[entered_mask]) if int(entered_mask.sum()) > 0 else summarize_counts(np.array([], dtype=np.int64)),
        'dropped_selected_distribution': summarize_counts(raw_pred[dropped_mask]) if int(dropped_mask.sum()) > 0 else summarize_counts(np.array([], dtype=np.int64)),
        'selected_transition_raw_to_aligned': transition_counts(raw_pred[aligned_mask], aligned_pred[aligned_mask]) if int(aligned_mask.sum()) > 0 else {},
    }


def full_distribution_summary_labeled(rows: Sequence[Dict]) -> Dict:
    true_labels = np.array([row['true_label'] for row in rows], dtype=np.int64)
    raw_pred = np.array([row['raw_pred'] for row in rows], dtype=np.int64)
    aligned_pred = np.array([row['aligned_pred'] for row in rows], dtype=np.int64)
    raw_conf = np.array([row['raw_confidence'] for row in rows], dtype=np.float32)
    aligned_conf = np.array([row['aligned_confidence'] for row in rows], dtype=np.float32)

    return {
        'samples': int(len(rows)),
        'changed_predictions': int(np.sum(raw_pred != aligned_pred)),
        'changed_rate': float(np.mean(raw_pred != aligned_pred)),
        'raw_all_distribution': summarize_counts(raw_pred),
        'aligned_all_distribution': summarize_counts(aligned_pred),
        'raw_metrics_all': compute_metrics(true_labels, raw_pred, class_names=CLASS_NAMES),
        'aligned_metrics_all': compute_metrics(true_labels, aligned_pred, class_names=CLASS_NAMES),
        'raw_to_aligned_transition': transition_counts(raw_pred, aligned_pred),
        'mean_raw_confidence': float(np.mean(raw_conf)),
        'mean_aligned_confidence': float(np.mean(aligned_conf)),
    }


def full_distribution_summary_unlabeled(rows: Sequence[Dict]) -> Dict:
    raw_pred = np.array([row['raw_pred'] for row in rows], dtype=np.int64)
    aligned_pred = np.array([row['aligned_pred'] for row in rows], dtype=np.int64)
    raw_conf = np.array([row['raw_confidence'] for row in rows], dtype=np.float32)
    aligned_conf = np.array([row['aligned_confidence'] for row in rows], dtype=np.float32)
    return {
        'samples': int(len(rows)),
        'changed_predictions': int(np.sum(raw_pred != aligned_pred)),
        'changed_rate': float(np.mean(raw_pred != aligned_pred)),
        'raw_all_distribution': summarize_counts(raw_pred),
        'aligned_all_distribution': summarize_counts(aligned_pred),
        'raw_to_aligned_transition': transition_counts(raw_pred, aligned_pred),
        'mean_raw_confidence': float(np.mean(raw_conf)),
        'mean_aligned_confidence': float(np.mean(aligned_conf)),
    }


def plot_dual_class_distribution(raw_counts: Dict[str, int], aligned_counts: Dict[str, int], output_path: Path, title: str) -> None:
    labels = list(raw_counts.keys())
    x = np.arange(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - width / 2, [raw_counts[k] for k in labels], width, label='raw')
    ax.bar(x + width / 2, [aligned_counts[k] for k in labels], width, label='aligned')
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
    da = build_da_from_run(config, last_epoch_row)
    scale = (
        da.target_distribution / da.running_model_distribution.clamp_min(da.eps)
    ).detach().cpu().numpy()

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

    proxy_rows = gather_labeled_rows(model, build_loader(proxy_dataset, args.batch_size, args.num_workers), args.device, da)
    unlabeled_rows = gather_unlabeled_rows(model, build_loader(unlabeled_dataset, args.batch_size, args.num_workers), args.device, da)

    write_csv(proxy_rows, exp_dir / 'proxy_raw_vs_aligned_predictions.csv')
    write_csv(unlabeled_rows, exp_dir / 'unlabeled_raw_vs_aligned_predictions.csv')

    proxy_full = full_distribution_summary_labeled(proxy_rows)
    unlabeled_full = full_distribution_summary_unlabeled(unlabeled_rows)
    proxy_threshold = threshold_summary_labeled(proxy_rows, tau_default)
    unlabeled_threshold = threshold_summary_unlabeled(unlabeled_rows, tau_default)

    summary = {
        'setup': {
            'checkpoint': str(Path(args.checkpoint).expanduser().resolve()),
            'run_dir': str(run_dir),
            'backbone': args.backbone,
            'default_threshold': tau_default,
            'thresholds': thresholds,
            'proxy_samples': int(len(proxy_rows)),
            'unlabeled_samples': int(len(unlabeled_rows)),
        },
        'distribution_alignment': {
            'target_distribution': da.target_distribution.detach().cpu().tolist(),
            'running_distribution_final': da.running_model_distribution.detach().cpu().tolist(),
            'classwise_scale': {CLASS_NAMES[idx]: float(scale[idx]) for idx in range(len(CLASS_NAMES))},
        },
        'proxy_full': proxy_full,
        'proxy_threshold_default': proxy_threshold,
        'unlabeled_full': unlabeled_full,
        'unlabeled_threshold_default': unlabeled_threshold,
    }
    save_json(summary, exp_dir / 'summary.json')
    save_json(proxy_full, exp_dir / 'proxy_full_summary.json')
    save_json(proxy_threshold, exp_dir / 'proxy_threshold_default_summary.json')
    save_json(unlabeled_full, exp_dir / 'unlabeled_full_summary.json')
    save_json(unlabeled_threshold, exp_dir / 'unlabeled_threshold_default_summary.json')

    plot_dual_class_distribution(
        proxy_full['raw_all_distribution'],
        proxy_full['aligned_all_distribution'],
        exp_dir / 'proxy_all_distribution_raw_vs_aligned.png',
        'Proxy All Predictions: Raw vs Aligned',
    )
    plot_dual_class_distribution(
        proxy_threshold['raw_selected_distribution'],
        proxy_threshold['aligned_selected_distribution'],
        exp_dir / 'proxy_selected_distribution_raw_vs_aligned.png',
        f'Proxy Selected Predictions @ tau={tau_default}',
    )
    plot_dual_class_distribution(
        unlabeled_full['raw_all_distribution'],
        unlabeled_full['aligned_all_distribution'],
        exp_dir / 'unlabeled_all_distribution_raw_vs_aligned.png',
        'Unlabeled All Predictions: Raw vs Aligned',
    )
    plot_dual_class_distribution(
        unlabeled_threshold['raw_selected_distribution'],
        unlabeled_threshold['aligned_selected_distribution'],
        exp_dir / 'unlabeled_selected_distribution_raw_vs_aligned.png',
        f'Unlabeled Selected Predictions @ tau={tau_default}',
    )
    plot_class_distribution(
        unlabeled_threshold['entered_selected_distribution'],
        exp_dir / 'unlabeled_entered_selected_distribution.png',
        title=f'Unlabeled Newly Selected By DA @ tau={tau_default}',
    )
    plot_confidence_hist(
        np.array([row['raw_confidence'] for row in proxy_rows], dtype=np.float32),
        exp_dir / 'proxy_raw_confidence_hist.png',
        title='Proxy Raw Weak-view Confidence',
    )
    plot_confidence_hist(
        np.array([row['aligned_confidence'] for row in proxy_rows], dtype=np.float32),
        exp_dir / 'proxy_aligned_confidence_hist.png',
        title='Proxy Aligned Weak-view Confidence',
    )
    plot_confidence_hist(
        np.array([row['raw_confidence'] for row in unlabeled_rows], dtype=np.float32),
        exp_dir / 'unlabeled_raw_confidence_hist.png',
        title='Unlabeled Raw Weak-view Confidence',
    )
    plot_confidence_hist(
        np.array([row['aligned_confidence'] for row in unlabeled_rows], dtype=np.float32),
        exp_dir / 'unlabeled_aligned_confidence_hist.png',
        title='Unlabeled Aligned Weak-view Confidence',
    )

    logger.info('FixMatch Distribution Alignment 诊断输出: %s', exp_dir)
    return summary


def main():
    args = parse_args()
    run_diagnostics(args)


if __name__ == '__main__':
    main()
