#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Mean Teacher 伪标签质量后验分析脚本。"""

from __future__ import annotations

import argparse
import csv
import json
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
import yaml
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CODE_ROOT = PROJECT_ROOT / 'code'
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from models.backbones import MeanTeacherModel
from scripts.analysis.fixmatch_pseudo_label_diagnostics import (
    FixMatchLabeledProbeDataset,
    FixMatchUnlabeledProbeDataset,
    build_loader,
    build_processor_kwargs,
    parse_thresholds,
    plot_class_distribution,
    plot_confidence_hist,
    save_json,
    select_balanced_subset,
    select_random_subset,
    write_csv,
)
from core.h5_reader import H5Reader
from utils.augmentation import (
    build_fixmatch_strong_signal_augmentation,
    build_fixmatch_weak_signal_augmentation,
)
from utils.metrics import CLASS_NAMES, compute_metrics, plot_confusion_matrix

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger(__name__)


DEFAULT_RUN_DIR = PROJECT_ROOT / 'experiments' / '04_mean_teacher' / 'resnet50_meanteacher_k5_seed42_long100'
DEFAULT_CHECKPOINT = DEFAULT_RUN_DIR / 'checkpoints' / 'best_f1.pth'


def parse_args():
    parser = argparse.ArgumentParser(description='Mean Teacher pseudo-label diagnostics')
    parser.add_argument('--config', type=str, default=str(PROJECT_ROOT / 'configs' / 'mean_teacher.yaml'))
    parser.add_argument('--data_root', type=str, default=str(PROJECT_ROOT))
    parser.add_argument('--checkpoint', type=str, default=str(DEFAULT_CHECKPOINT))
    parser.add_argument('--run_dir', type=str, default=str(DEFAULT_RUN_DIR))
    parser.add_argument('--exp_root', type=str, default=str(PROJECT_ROOT / 'experiments' / '08_mean_teacher_diagnostics'))
    parser.add_argument('--run_name', type=str, default='resnet50_meanteacher_k5_seed42_long100')
    parser.add_argument('--backbone', type=str, default='resnet50')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--thresholds', type=str, default='0.5,0.7,0.8,0.9,0.95,0.975,0.99')
    parser.add_argument('--proxy_subset', type=str, default='test', choices=['test'])
    parser.add_argument('--max_proxy_samples_per_class', type=int, default=None)
    parser.add_argument('--max_unlabeled_samples', type=int, default=None)
    return parser.parse_args()


def load_config(config_path: str) -> Dict:
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def load_mean_teacher_model(backbone: str, checkpoint_path: str, num_classes: int, device: str) -> MeanTeacherModel:
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    model = MeanTeacherModel(backbone_name=backbone, num_classes=num_classes, pretrained=False)

    if isinstance(checkpoint, dict):
        teacher_state = checkpoint.get('teacher_state_dict', checkpoint.get('model_state_dict'))
        student_state = checkpoint.get('student_state_dict')
    else:
        teacher_state = checkpoint
        student_state = None

    if teacher_state is None:
        raise KeyError('checkpoint 中未找到 teacher_state_dict 或 model_state_dict')

    model.teacher.load_state_dict(teacher_state)
    if student_state is not None:
        model.student.load_state_dict(student_state)
    else:
        model.student.load_state_dict(teacher_state)

    model = model.to(device)
    model.teacher.eval()
    model.student.eval()
    return model


def gather_proxy_predictions(model: MeanTeacherModel, loader: DataLoader, device: str) -> List[Dict]:
    rows: List[Dict] = []
    with torch.no_grad():
        for batch in loader:
            weak = batch['weak'].to(device)
            strong = batch['strong'].to(device)
            labels = batch['label'].cpu().numpy()
            boundaries = batch['boundary_condition'].cpu().numpy()

            teacher_logits = model.teacher(weak)
            student_logits = model.student(strong)
            teacher_probs = torch.softmax(teacher_logits, dim=-1).cpu().numpy()
            student_probs = torch.softmax(student_logits, dim=-1).cpu().numpy()

            teacher_pred = teacher_probs.argmax(axis=1)
            student_pred = student_probs.argmax(axis=1)
            teacher_conf = teacher_probs.max(axis=1)
            student_conf = student_probs.max(axis=1)

            file_paths = batch['file_path']
            file_names = batch['file_name']
            for idx in range(len(file_paths)):
                rows.append({
                    'file_path': str(file_paths[idx]),
                    'file_name': str(file_names[idx]),
                    'true_label': int(labels[idx]),
                    'true_class_name': CLASS_NAMES[int(labels[idx])],
                    'boundary_condition': int(boundaries[idx]),
                    'teacher_pred': int(teacher_pred[idx]),
                    'teacher_class_name': CLASS_NAMES[int(teacher_pred[idx])],
                    'teacher_confidence': float(teacher_conf[idx]),
                    'student_pred': int(student_pred[idx]),
                    'student_class_name': CLASS_NAMES[int(student_pred[idx])],
                    'student_confidence': float(student_conf[idx]),
                    'teacher_student_agree': int(teacher_pred[idx] == student_pred[idx]),
                })
    return rows


def gather_unlabeled_predictions(model: MeanTeacherModel, loader: DataLoader, device: str) -> List[Dict]:
    rows: List[Dict] = []
    with torch.no_grad():
        for batch in loader:
            weak = batch['weak'].to(device)
            strong = batch['strong'].to(device)

            teacher_logits = model.teacher(weak)
            student_logits = model.student(strong)
            teacher_probs = torch.softmax(teacher_logits, dim=-1).cpu().numpy()
            student_probs = torch.softmax(student_logits, dim=-1).cpu().numpy()

            teacher_pred = teacher_probs.argmax(axis=1)
            student_pred = student_probs.argmax(axis=1)
            teacher_conf = teacher_probs.max(axis=1)
            student_conf = student_probs.max(axis=1)

            file_paths = batch['file_path']
            file_names = batch['file_name']
            for idx in range(len(file_paths)):
                rows.append({
                    'file_path': str(file_paths[idx]),
                    'file_name': str(file_names[idx]),
                    'teacher_pred': int(teacher_pred[idx]),
                    'teacher_class_name': CLASS_NAMES[int(teacher_pred[idx])],
                    'teacher_confidence': float(teacher_conf[idx]),
                    'student_pred': int(student_pred[idx]),
                    'student_class_name': CLASS_NAMES[int(student_pred[idx])],
                    'student_confidence': float(student_conf[idx]),
                    'teacher_student_agree': int(teacher_pred[idx] == student_pred[idx]),
                })
    return rows


def summarize_counts(labels: np.ndarray, class_names: Sequence[str]) -> Dict[str, int]:
    return {class_name: int(np.sum(labels == class_idx)) for class_idx, class_name in enumerate(class_names)}


def proxy_threshold_metrics(rows: Sequence[Dict], thresholds: Sequence[float]) -> List[Dict]:
    true_labels = np.array([row['true_label'] for row in rows], dtype=np.int64)
    teacher_preds = np.array([row['teacher_pred'] for row in rows], dtype=np.int64)
    student_preds = np.array([row['student_pred'] for row in rows], dtype=np.int64)
    teacher_conf = np.array([row['teacher_confidence'] for row in rows], dtype=np.float32)

    results: List[Dict] = []
    for tau in thresholds:
        mask = teacher_conf >= tau
        selected = int(mask.sum())
        record = {
            'threshold': float(tau),
            'selected_samples': selected,
            'coverage': float(selected / max(len(rows), 1)),
            'teacher_student_agreement_selected': float(np.mean(teacher_preds[mask] == student_preds[mask])) if selected > 0 else 0.0,
            'mean_teacher_confidence_selected': float(np.mean(teacher_conf[mask])) if selected > 0 else 0.0,
        }
        if selected > 0:
            teacher_metrics = compute_metrics(true_labels[mask], teacher_preds[mask], class_names=CLASS_NAMES)
            student_metrics = compute_metrics(true_labels[mask], student_preds[mask], class_names=CLASS_NAMES)
            record.update({
                'teacher_accuracy': float(teacher_metrics['accuracy']),
                'teacher_macro_f1': float(teacher_metrics['macro_f1']),
                'student_accuracy': float(student_metrics['accuracy']),
                'student_macro_f1': float(student_metrics['macro_f1']),
            })
        else:
            record.update({
                'teacher_accuracy': 0.0,
                'teacher_macro_f1': 0.0,
                'student_accuracy': 0.0,
                'student_macro_f1': 0.0,
            })
        results.append(record)
    return results


def proxy_default_threshold_summary(rows: Sequence[Dict], tau: float) -> Dict:
    true_labels = np.array([row['true_label'] for row in rows], dtype=np.int64)
    teacher_preds = np.array([row['teacher_pred'] for row in rows], dtype=np.int64)
    student_preds = np.array([row['student_pred'] for row in rows], dtype=np.int64)
    teacher_conf = np.array([row['teacher_confidence'] for row in rows], dtype=np.float32)
    boundaries = np.array([row['boundary_condition'] for row in rows], dtype=np.int64)

    mask = teacher_conf >= tau
    selected = int(mask.sum())
    summary = {
        'threshold': float(tau),
        'selected_samples': selected,
        'coverage': float(selected / max(len(rows), 1)),
        'teacher_student_agreement_selected': float(np.mean(teacher_preds[mask] == student_preds[mask])) if selected > 0 else 0.0,
        'class_distribution_selected': summarize_counts(teacher_preds[mask], CLASS_NAMES) if selected > 0 else summarize_counts(np.array([], dtype=np.int64), CLASS_NAMES),
    }

    if selected > 0:
        summary['teacher_metrics_selected'] = compute_metrics(true_labels[mask], teacher_preds[mask], class_names=CLASS_NAMES)
        summary['student_metrics_selected'] = compute_metrics(true_labels[mask], student_preds[mask], class_names=CLASS_NAMES)
        summary['boundary_distribution_selected'] = {str(boundary): int(np.sum(boundaries[mask] == boundary)) for boundary in sorted(set(boundaries.tolist()))}

        per_true_class = {}
        for class_idx, class_name in enumerate(CLASS_NAMES):
            class_mask = mask & (true_labels == class_idx)
            count = int(class_mask.sum())
            per_true_class[class_name] = {
                'selected_support': count,
                'selected_rate_within_true_class': float(count / max(np.sum(true_labels == class_idx), 1)),
                'teacher_accuracy': float(np.mean(teacher_preds[class_mask] == true_labels[class_mask])) if count > 0 else 0.0,
                'student_accuracy': float(np.mean(student_preds[class_mask] == true_labels[class_mask])) if count > 0 else 0.0,
            }
        summary['per_true_class'] = per_true_class
    else:
        summary['teacher_metrics_selected'] = {}
        summary['student_metrics_selected'] = {}
        summary['boundary_distribution_selected'] = {}
        summary['per_true_class'] = {}

    return summary


def unlabeled_threshold_summary(rows: Sequence[Dict], tau: float) -> Dict:
    teacher_preds = np.array([row['teacher_pred'] for row in rows], dtype=np.int64)
    student_preds = np.array([row['student_pred'] for row in rows], dtype=np.int64)
    teacher_conf = np.array([row['teacher_confidence'] for row in rows], dtype=np.float32)

    mask = teacher_conf >= tau
    selected = int(mask.sum())
    return {
        'threshold': float(tau),
        'selected_samples': selected,
        'coverage': float(selected / max(len(rows), 1)),
        'mean_teacher_confidence_selected': float(np.mean(teacher_conf[mask])) if selected > 0 else 0.0,
        'teacher_student_agreement_selected': float(np.mean(teacher_preds[mask] == student_preds[mask])) if selected > 0 else 0.0,
        'class_distribution_selected': summarize_counts(teacher_preds[mask], CLASS_NAMES) if selected > 0 else summarize_counts(np.array([], dtype=np.int64), CLASS_NAMES),
        'class_distribution_all': summarize_counts(teacher_preds, CLASS_NAMES),
    }


def load_epoch_dynamics(run_dir: Path) -> List[Dict]:
    epoch_stats_path = run_dir / 'logs' / 'mean_teacher_epoch_stats.csv'
    training_log_path = run_dir / 'logs' / 'training_log.csv'
    if not epoch_stats_path.exists() or not training_log_path.exists():
        return []

    with open(epoch_stats_path, 'r', encoding='utf-8') as f:
        epoch_rows = list(csv.DictReader(f))
    with open(training_log_path, 'r', encoding='utf-8') as f:
        train_rows = {int(row['epoch']): row for row in csv.DictReader(f)}

    merged = []
    for row in epoch_rows:
        epoch = int(row['epoch'])
        train_row = train_rows.get(epoch, {})
        merged.append({
            'epoch': epoch,
            'lambda_c': float(row['lambda_c']),
            'lambda_p': float(row['lambda_p']),
            'pseudo_keep_rate': float(row['pseudo_keep_rate']),
            'pseudo_selected': float(row['pseudo_selected']),
            'pseudo_total': float(row['pseudo_total']),
            'pseudo_loss': float(row['pseudo_loss']),
            'consistency_loss': float(row['consistency_loss']),
            'train_loss': float(row['train_loss']),
            'val_f1': float(train_row.get('val_f1', 0.0)),
            'val_acc': float(train_row.get('val_acc', 0.0)),
        })
    return merged


def summarize_epoch_dynamics(rows: Sequence[Dict]) -> Dict:
    if not rows:
        return {}
    keep_rates = np.array([row['pseudo_keep_rate'] for row in rows], dtype=np.float32)
    selected = np.array([row['pseudo_selected'] for row in rows], dtype=np.float32)
    pseudo_loss = np.array([row['pseudo_loss'] for row in rows], dtype=np.float32)
    consistency_loss = np.array([row['consistency_loss'] for row in rows], dtype=np.float32)
    val_f1 = np.array([row['val_f1'] for row in rows], dtype=np.float32)
    first_active_epoch = next((int(row['epoch']) for row in rows if row['pseudo_selected'] > 0), None)
    first_effective_epoch = next(
        (
            int(row['epoch'])
            for row in rows
            if row['lambda_p'] > 0.0 and (row['pseudo_selected'] > 0 or row['pseudo_loss'] > 0.0)
        ),
        None,
    )
    best_epoch = int(rows[int(np.argmax(val_f1))]['epoch'])
    return {
        'epochs': int(len(rows)),
        'first_active_pseudo_epoch': first_active_epoch,
        'first_effective_pseudo_epoch': first_effective_epoch,
        'zero_selected_epochs': int(np.sum(selected == 0.0)),
        'epochs_with_nonzero_pseudo_loss': int(np.sum(pseudo_loss > 0.0)),
        'mean_keep_rate': float(np.mean(keep_rates)),
        'max_keep_rate': float(np.max(keep_rates)),
        'final_keep_rate': float(rows[-1]['pseudo_keep_rate']),
        'mean_consistency_loss': float(np.mean(consistency_loss)),
        'final_consistency_loss': float(rows[-1]['consistency_loss']),
        'best_val_f1_epoch': best_epoch,
        'best_val_f1': float(np.max(val_f1)),
    }


def plot_epoch_dynamics(rows: Sequence[Dict], output_path: Path) -> None:
    if not rows:
        return
    epochs = [row['epoch'] for row in rows]
    keep_rates = [row['pseudo_keep_rate'] for row in rows]
    selected = [row['pseudo_selected'] for row in rows]
    lambda_c = [row['lambda_c'] for row in rows]
    lambda_p = [row['lambda_p'] for row in rows]
    val_f1 = [row['val_f1'] for row in rows]

    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    axes[0].plot(epochs, keep_rates, marker='o', label='pseudo_keep_rate')
    axes[0].plot(epochs, lambda_c, marker='s', label='lambda_c')
    axes[0].plot(epochs, lambda_p, marker='^', label='lambda_p')
    axes[0].set_ylabel('Rate / Weight')
    axes[0].set_title('Mean Teacher Pseudo-label Activation')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, selected, marker='o', label='pseudo_selected_per_step')
    axes[1].plot(epochs, val_f1, marker='s', label='val_f1')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Count / Score')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches='tight')
    plt.close(fig)


def plot_threshold_sweep(rows: Sequence[Dict], output_path: Path) -> None:
    thresholds = [row['threshold'] for row in rows]
    coverage = [row['coverage'] for row in rows]
    teacher_acc = [row['teacher_accuracy'] for row in rows]
    teacher_f1 = [row['teacher_macro_f1'] for row in rows]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(thresholds, coverage, marker='o', label='coverage')
    ax.plot(thresholds, teacher_acc, marker='s', label='teacher_accuracy')
    ax.plot(thresholds, teacher_f1, marker='^', label='teacher_macro_f1')
    ax.set_xlabel('Threshold')
    ax.set_ylabel('Metric')
    ax.set_title('Mean Teacher Proxy Threshold Sweep')
    ax.grid(True, alpha=0.3)
    ax.legend()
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

    model = load_mean_teacher_model(
        backbone=args.backbone,
        checkpoint_path=str(Path(args.checkpoint).expanduser().resolve()),
        num_classes=len(CLASS_NAMES),
        device=args.device,
    )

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

    proxy_loader = build_loader(proxy_dataset, args.batch_size, args.num_workers)
    unlabeled_loader = build_loader(unlabeled_dataset, args.batch_size, args.num_workers)

    proxy_rows = gather_proxy_predictions(model, proxy_loader, args.device)
    unlabeled_rows = gather_unlabeled_predictions(model, unlabeled_loader, args.device)

    write_csv(proxy_rows, exp_dir / 'proxy_test_predictions.csv')
    write_csv(unlabeled_rows, exp_dir / 'unlabeled_predictions.csv')

    proxy_sweep = proxy_threshold_metrics(proxy_rows, thresholds)
    proxy_default = proxy_default_threshold_summary(proxy_rows, tau_default)
    unlabeled_default = unlabeled_threshold_summary(unlabeled_rows, tau_default)
    epoch_rows = load_epoch_dynamics(Path(args.run_dir))
    epoch_summary = summarize_epoch_dynamics(epoch_rows)

    save_json({'rows': proxy_sweep}, exp_dir / 'proxy_threshold_sweep.json')
    write_csv(proxy_sweep, exp_dir / 'proxy_threshold_sweep.csv')
    save_json(proxy_default, exp_dir / 'proxy_default_threshold_summary.json')
    save_json(unlabeled_default, exp_dir / 'unlabeled_default_threshold_summary.json')
    save_json({'rows': epoch_rows, 'summary': epoch_summary}, exp_dir / 'training_dynamics.json')

    plot_threshold_sweep(proxy_sweep, exp_dir / 'proxy_threshold_sweep.png')
    plot_confidence_hist(
        np.array([row['teacher_confidence'] for row in proxy_rows], dtype=np.float32),
        exp_dir / 'proxy_confidence_hist.png',
        title='Mean Teacher Proxy Teacher-confidence',
    )
    plot_confidence_hist(
        np.array([row['teacher_confidence'] for row in unlabeled_rows], dtype=np.float32),
        exp_dir / 'unlabeled_confidence_hist.png',
        title='Mean Teacher Unlabeled Teacher-confidence',
    )
    plot_class_distribution(
        proxy_default['class_distribution_selected'],
        exp_dir / 'proxy_selected_class_distribution.png',
        title=f'Mean Teacher Proxy Selected Distribution @ tau={tau_default}',
    )
    plot_class_distribution(
        unlabeled_default['class_distribution_selected'],
        exp_dir / 'unlabeled_selected_class_distribution.png',
        title=f'Mean Teacher Unlabeled Selected Distribution @ tau={tau_default}',
    )
    plot_epoch_dynamics(epoch_rows, exp_dir / 'training_dynamics.png')

    proxy_mask = np.array([row['teacher_confidence'] >= tau_default for row in proxy_rows], dtype=bool)
    if int(proxy_mask.sum()) > 0:
        y_true = np.array([row['true_label'] for row in proxy_rows], dtype=np.int64)[proxy_mask]
        y_pred = np.array([row['teacher_pred'] for row in proxy_rows], dtype=np.int64)[proxy_mask]
        plot_confusion_matrix(
            y_true=y_true,
            y_pred=y_pred,
            save_path=str(exp_dir / 'proxy_confusion_matrix_tau_default.png'),
            class_names=CLASS_NAMES,
            title=f'Mean Teacher Proxy Confusion @ tau={tau_default}',
        )

    summary = {
        'setup': {
            'checkpoint': str(Path(args.checkpoint).expanduser().resolve()),
            'run_dir': str(Path(args.run_dir).expanduser().resolve()),
            'backbone': args.backbone,
            'default_threshold': tau_default,
            'thresholds': thresholds,
            'proxy_samples': int(len(proxy_rows)),
            'unlabeled_samples': int(len(unlabeled_rows)),
            'proxy_subset': args.proxy_subset,
            'teacher_student_roles': {
                'pseudo_source': 'teacher_weak',
                'supervised_target': 'student_strong',
            },
        },
        'training_dynamics': epoch_summary,
        'proxy_default_threshold': proxy_default,
        'unlabeled_default_threshold': unlabeled_default,
        'proxy_threshold_sweep': proxy_sweep,
    }
    save_json(summary, exp_dir / 'summary.json')
    logger.info('Mean Teacher 伪标签诊断输出: %s', exp_dir)
    return summary


def main():
    args = parse_args()
    run_diagnostics(args)


if __name__ == '__main__':
    main()
