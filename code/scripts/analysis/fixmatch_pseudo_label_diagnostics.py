#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""FixMatch 伪标签质量后验分析脚本。"""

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
import yaml
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CODE_ROOT = PROJECT_ROOT / 'code'
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from core.h5_reader import H5Reader
from core.image_resize import SignalToImageProcessor
from models.backbones import Classifier
from utils.augmentation import (
    build_fixmatch_strong_signal_augmentation,
    build_fixmatch_weak_signal_augmentation,
)
from utils.metrics import CLASS_NAMES, compute_metrics, plot_confusion_matrix

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger(__name__)


DEFAULT_CHECKPOINT = PROJECT_ROOT / 'experiments' / '03_fixmatch' / 'resnet50_fixmatch_k5_seed42_main' / 'checkpoints' / 'best_f1.pth'


class FixMatchLabeledProbeDataset(Dataset):
    """带标签的 weak/strong 代理诊断数据集。"""

    def __init__(
        self,
        data_root: str,
        file_paths: Sequence[Path],
        weak_transform,
        strong_transform,
        processor_kwargs: Dict,
        to_rgb: bool = True,
    ):
        self.data_root = Path(data_root)
        self.file_paths = [Path(p) for p in file_paths]
        self.h5_reader = H5Reader(data_root)
        self.weak_transform = weak_transform
        self.strong_transform = strong_transform
        self.processor = SignalToImageProcessor(**processor_kwargs)
        self.to_rgb = to_rgb

    def __len__(self) -> int:
        return len(self.file_paths)

    def _to_tensor(self, image: np.ndarray) -> torch.Tensor:
        if self.to_rgb:
            image = np.stack([image, image, image], axis=0)
        else:
            image = image[np.newaxis, ...]
        return torch.from_numpy(image.astype(np.float32))

    def __getitem__(self, idx: int):
        data = self.h5_reader.read_single(self.file_paths[idx])
        raw_signal = data['signal'].astype(np.float32).copy()

        weak_signal = raw_signal.copy()
        if self.weak_transform is not None:
            weak_signal = self.weak_transform(weak_signal)

        strong_signal = raw_signal.copy()
        if self.strong_transform is not None:
            strong_signal = self.strong_transform(strong_signal)

        weak_image = self.processor.process(weak_signal, data['sample_rate'])
        strong_image = self.processor.process(strong_signal, data['sample_rate'])

        return {
            'weak': self._to_tensor(weak_image),
            'strong': self._to_tensor(strong_image),
            'label': int(data['class_idx']),
            'boundary_condition': int(data['boundary_condition']),
            'file_path': str(self.file_paths[idx]),
            'file_name': self.file_paths[idx].name,
        }


class FixMatchUnlabeledProbeDataset(Dataset):
    """无标签 weak/strong 诊断数据集，返回文件路径便于后验分析。"""

    def __init__(
        self,
        data_root: str,
        file_paths: Sequence[Path],
        weak_transform,
        strong_transform,
        processor_kwargs: Dict,
        to_rgb: bool = True,
    ):
        self.data_root = Path(data_root)
        self.file_paths = [Path(p) for p in file_paths]
        self.weak_transform = weak_transform
        self.strong_transform = strong_transform
        self.processor = SignalToImageProcessor(**processor_kwargs)
        self.to_rgb = to_rgb

    def __len__(self) -> int:
        return len(self.file_paths)

    def _to_tensor(self, image: np.ndarray) -> torch.Tensor:
        if self.to_rgb:
            image = np.stack([image, image, image], axis=0)
        else:
            image = image[np.newaxis, ...]
        return torch.from_numpy(image.astype(np.float32))

    def __getitem__(self, idx: int):
        file_path = self.file_paths[idx]
        import h5py
        with h5py.File(file_path, 'r') as f:
            signal = f['signal']['acc_y'][:].astype(np.float32)
            sample_rate = int(f['metadata'].attrs.get('sampling_rate_Hz', 0))

        weak_signal = signal.copy()
        if self.weak_transform is not None:
            weak_signal = self.weak_transform(weak_signal)

        strong_signal = signal.copy()
        if self.strong_transform is not None:
            strong_signal = self.strong_transform(strong_signal)

        weak_image = self.processor.process(weak_signal, sample_rate)
        strong_image = self.processor.process(strong_signal, sample_rate)
        return {
            'weak': self._to_tensor(weak_image),
            'strong': self._to_tensor(strong_image),
            'file_path': str(file_path),
            'file_name': file_path.name,
        }


def parse_args():
    parser = argparse.ArgumentParser(description='FixMatch pseudo-label diagnostics')
    parser.add_argument('--config', type=str, default=str(PROJECT_ROOT / 'configs' / 'fixmatch.yaml'))
    parser.add_argument('--data_root', type=str, default=str(PROJECT_ROOT))
    parser.add_argument('--checkpoint', type=str, default=str(DEFAULT_CHECKPOINT))
    parser.add_argument('--run_dir', type=str, default=str(DEFAULT_CHECKPOINT.parent.parent))
    parser.add_argument('--exp_root', type=str, default=str(PROJECT_ROOT / 'experiments' / '07_fixmatch_diagnostics'))
    parser.add_argument('--run_name', type=str, default='resnet50_fixmatch_k5_seed42_main')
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


def build_processor_kwargs(config: Dict) -> Dict:
    signal_cfg = config.get('signal', {})
    return {
        'resize_method': signal_cfg.get('resize_method', 'block_max'),
        'normalize_method': signal_cfg.get('normalize_method', 'zscore'),
        'spectrum_type': signal_cfg.get('spectrum_type', 'amplitude'),
    }


def select_balanced_subset(files: Sequence[Path], reader: H5Reader, max_per_class: Optional[int], seed: int) -> List[Path]:
    if max_per_class is None:
        return list(files)

    rng = np.random.default_rng(seed)
    buckets: Dict[int, List[Path]] = {0: [], 1: [], 2: [], 3: []}
    for file_path in files:
        class_idx = int(reader.read_single(file_path)['class_idx'])
        buckets[class_idx].append(file_path)

    selected: List[Path] = []
    for class_idx in sorted(buckets.keys()):
        candidates = buckets[class_idx]
        n_select = min(max_per_class, len(candidates))
        indices = rng.choice(len(candidates), size=n_select, replace=False)
        for index in sorted(indices.tolist()):
            selected.append(candidates[index])
    return selected


def select_random_subset(files: Sequence[Path], max_samples: Optional[int], seed: int) -> List[Path]:
    if max_samples is None or max_samples >= len(files):
        return list(files)
    rng = np.random.default_rng(seed)
    indices = sorted(rng.choice(len(files), size=max_samples, replace=False).tolist())
    return [files[idx] for idx in indices]


def build_loader(dataset: Dataset, batch_size: int, num_workers: int) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
    )


def load_model(backbone: str, checkpoint_path: str, num_classes: int, device: str) -> Classifier:
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    state_dict = checkpoint['model_state_dict'] if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint else checkpoint
    model = Classifier(backbone_name=backbone, num_classes=num_classes, pretrained=False)
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()
    return model


def gather_proxy_predictions(model: Classifier, loader: DataLoader, device: str) -> List[Dict]:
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
                rows.append({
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
                })
    return rows


def gather_unlabeled_predictions(model: Classifier, loader: DataLoader, device: str) -> List[Dict]:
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
                rows.append({
                    'file_path': str(file_paths[idx]),
                    'file_name': str(file_names[idx]),
                    'weak_pred': int(weak_pred[idx]),
                    'weak_class_name': CLASS_NAMES[int(weak_pred[idx])],
                    'weak_confidence': float(weak_conf[idx]),
                    'strong_pred': int(strong_pred[idx]),
                    'strong_class_name': CLASS_NAMES[int(strong_pred[idx])],
                    'strong_confidence': float(strong_conf[idx]),
                    'weak_strong_agree': int(weak_pred[idx] == strong_pred[idx]),
                })
    return rows


def write_csv(rows: Sequence[Dict], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        output_path.write_text('', encoding='utf-8')
        return
    fieldnames = list(rows[0].keys())
    with open(output_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_json(data: Dict, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding='utf-8')


def parse_thresholds(text: str) -> List[float]:
    values = []
    for item in text.split(','):
        item = item.strip()
        if item:
            values.append(float(item))
    return values


def summarize_counts(labels: np.ndarray, class_names: Sequence[str]) -> Dict[str, int]:
    return {class_name: int(np.sum(labels == class_idx)) for class_idx, class_name in enumerate(class_names)}


def proxy_threshold_metrics(rows: Sequence[Dict], thresholds: Sequence[float]) -> List[Dict]:
    true_labels = np.array([row['true_label'] for row in rows], dtype=np.int64)
    weak_preds = np.array([row['weak_pred'] for row in rows], dtype=np.int64)
    strong_preds = np.array([row['strong_pred'] for row in rows], dtype=np.int64)
    weak_conf = np.array([row['weak_confidence'] for row in rows], dtype=np.float32)
    boundaries = np.array([row['boundary_condition'] for row in rows], dtype=np.int64)

    results: List[Dict] = []
    for tau in thresholds:
        mask = weak_conf >= tau
        selected = int(mask.sum())
        coverage = float(selected / max(len(rows), 1))
        record = {
            'threshold': float(tau),
            'selected_samples': selected,
            'coverage': coverage,
            'agreement_selected': float(np.mean(weak_preds[mask] == strong_preds[mask])) if selected > 0 else 0.0,
            'mean_confidence_selected': float(np.mean(weak_conf[mask])) if selected > 0 else 0.0,
        }
        if selected > 0:
            weak_metrics = compute_metrics(true_labels[mask], weak_preds[mask], class_names=CLASS_NAMES)
            strong_metrics = compute_metrics(true_labels[mask], strong_preds[mask], class_names=CLASS_NAMES)
            record.update({
                'weak_accuracy': float(weak_metrics['accuracy']),
                'weak_macro_f1': float(weak_metrics['macro_f1']),
                'strong_accuracy': float(strong_metrics['accuracy']),
                'strong_macro_f1': float(strong_metrics['macro_f1']),
            })
        else:
            record.update({
                'weak_accuracy': 0.0,
                'weak_macro_f1': 0.0,
                'strong_accuracy': 0.0,
                'strong_macro_f1': 0.0,
            })
        results.append(record)

    # 给默认阈值分析留一份分边界统计接口
    _ = boundaries
    return results


def proxy_default_threshold_summary(rows: Sequence[Dict], tau: float) -> Dict:
    true_labels = np.array([row['true_label'] for row in rows], dtype=np.int64)
    weak_preds = np.array([row['weak_pred'] for row in rows], dtype=np.int64)
    strong_preds = np.array([row['strong_pred'] for row in rows], dtype=np.int64)
    weak_conf = np.array([row['weak_confidence'] for row in rows], dtype=np.float32)
    boundaries = np.array([row['boundary_condition'] for row in rows], dtype=np.int64)

    mask = weak_conf >= tau
    selected = int(mask.sum())
    summary = {
        'threshold': float(tau),
        'selected_samples': selected,
        'coverage': float(selected / max(len(rows), 1)),
        'weak_strong_agreement_selected': float(np.mean(weak_preds[mask] == strong_preds[mask])) if selected > 0 else 0.0,
        'class_distribution_selected': summarize_counts(weak_preds[mask], CLASS_NAMES) if selected > 0 else summarize_counts(np.array([], dtype=np.int64), CLASS_NAMES),
    }

    if selected > 0:
        summary['weak_metrics_selected'] = compute_metrics(true_labels[mask], weak_preds[mask], class_names=CLASS_NAMES)
        summary['strong_metrics_selected'] = compute_metrics(true_labels[mask], strong_preds[mask], class_names=CLASS_NAMES)
        summary['boundary_distribution_selected'] = {str(boundary): int(np.sum(boundaries[mask] == boundary)) for boundary in sorted(set(boundaries.tolist()))}

        per_true_class = {}
        for class_idx, class_name in enumerate(CLASS_NAMES):
            class_mask = mask & (true_labels == class_idx)
            count = int(class_mask.sum())
            per_true_class[class_name] = {
                'selected_support': count,
                'selected_rate_within_true_class': float(count / max(np.sum(true_labels == class_idx), 1)),
                'weak_accuracy': float(np.mean(weak_preds[class_mask] == true_labels[class_mask])) if count > 0 else 0.0,
                'strong_accuracy': float(np.mean(strong_preds[class_mask] == true_labels[class_mask])) if count > 0 else 0.0,
            }
        summary['per_true_class'] = per_true_class
    else:
        summary['weak_metrics_selected'] = {}
        summary['strong_metrics_selected'] = {}
        summary['boundary_distribution_selected'] = {}
        summary['per_true_class'] = {}

    return summary


def unlabeled_threshold_summary(rows: Sequence[Dict], tau: float) -> Dict:
    weak_preds = np.array([row['weak_pred'] for row in rows], dtype=np.int64)
    strong_preds = np.array([row['strong_pred'] for row in rows], dtype=np.int64)
    weak_conf = np.array([row['weak_confidence'] for row in rows], dtype=np.float32)

    mask = weak_conf >= tau
    selected = int(mask.sum())
    return {
        'threshold': float(tau),
        'selected_samples': selected,
        'coverage': float(selected / max(len(rows), 1)),
        'mean_confidence_selected': float(np.mean(weak_conf[mask])) if selected > 0 else 0.0,
        'weak_strong_agreement_selected': float(np.mean(weak_preds[mask] == strong_preds[mask])) if selected > 0 else 0.0,
        'class_distribution_selected': summarize_counts(weak_preds[mask], CLASS_NAMES) if selected > 0 else summarize_counts(np.array([], dtype=np.int64), CLASS_NAMES),
        'class_distribution_all': summarize_counts(weak_preds, CLASS_NAMES),
    }


def load_epoch_dynamics(run_dir: Path) -> List[Dict]:
    epoch_stats_path = run_dir / 'logs' / 'fixmatch_epoch_stats.csv'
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
            'lambda_u': float(row['lambda_u']),
            'pseudo_keep_rate': float(row['pseudo_keep_rate']),
            'pseudo_selected': float(row['pseudo_selected']),
            'pseudo_total': float(row['pseudo_total']),
            'unlabeled_loss': float(row['unlabeled_loss']),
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
    val_f1 = np.array([row['val_f1'] for row in rows], dtype=np.float32)
    first_active_epoch = next((int(row['epoch']) for row in rows if row['pseudo_selected'] > 0), None)
    first_effective_epoch = next(
        (
            int(row['epoch'])
            for row in rows
            if row['lambda_u'] > 0.0 and (row['pseudo_selected'] > 0 or row['unlabeled_loss'] > 0.0)
        ),
        None,
    )
    best_epoch = int(rows[int(np.argmax(val_f1))]['epoch'])
    return {
        'epochs': int(len(rows)),
        'first_active_pseudo_epoch': first_active_epoch,
        'first_effective_pseudo_epoch': first_effective_epoch,
        'zero_selected_epochs': int(np.sum(selected == 0.0)),
        'epochs_with_nonzero_unlabeled_loss': int(np.sum(np.array([row['unlabeled_loss'] for row in rows], dtype=np.float32) > 0.0)),
        'mean_keep_rate': float(np.mean(keep_rates)),
        'max_keep_rate': float(np.max(keep_rates)),
        'final_keep_rate': float(rows[-1]['pseudo_keep_rate']),
        'best_val_f1_epoch': best_epoch,
        'best_val_f1': float(np.max(val_f1)),
    }


def plot_epoch_dynamics(rows: Sequence[Dict], output_path: Path) -> None:
    if not rows:
        return
    epochs = [row['epoch'] for row in rows]
    keep_rates = [row['pseudo_keep_rate'] for row in rows]
    selected = [row['pseudo_selected'] for row in rows]
    lambda_u = [row['lambda_u'] for row in rows]
    val_f1 = [row['val_f1'] for row in rows]

    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    axes[0].plot(epochs, keep_rates, marker='o', label='pseudo_keep_rate')
    axes[0].plot(epochs, lambda_u, marker='s', label='lambda_u')
    axes[0].set_ylabel('Rate / Weight')
    axes[0].set_title('FixMatch Pseudo-label Activation')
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
    weak_acc = [row['weak_accuracy'] for row in rows]
    weak_f1 = [row['weak_macro_f1'] for row in rows]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(thresholds, coverage, marker='o', label='coverage')
    ax.plot(thresholds, weak_acc, marker='s', label='weak_accuracy')
    ax.plot(thresholds, weak_f1, marker='^', label='weak_macro_f1')
    ax.set_xlabel('Threshold')
    ax.set_ylabel('Metric')
    ax.set_title('Proxy Pseudo-label Threshold Sweep')
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches='tight')
    plt.close(fig)


def plot_confidence_hist(confidences: np.ndarray, output_path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(confidences, bins=20, color='#4c78a8', alpha=0.85, edgecolor='black')
    ax.set_xlabel('Max weak-view confidence')
    ax.set_ylabel('Count')
    ax.set_title(title)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches='tight')
    plt.close(fig)


def plot_class_distribution(counts: Dict[str, int], output_path: Path, title: str) -> None:
    labels = list(counts.keys())
    values = [counts[label] for label in labels]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(labels, values, color=['#4c78a8', '#f58518', '#54a24b', '#e45756'])
    ax.set_ylabel('Count')
    ax.set_title(title)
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

    model = load_model(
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
        np.array([row['weak_confidence'] for row in proxy_rows], dtype=np.float32),
        exp_dir / 'proxy_confidence_hist.png',
        title='Proxy Test Weak-view Confidence',
    )
    plot_confidence_hist(
        np.array([row['weak_confidence'] for row in unlabeled_rows], dtype=np.float32),
        exp_dir / 'unlabeled_confidence_hist.png',
        title='Unlabeled Weak-view Confidence',
    )
    plot_class_distribution(
        proxy_default['class_distribution_selected'],
        exp_dir / 'proxy_selected_class_distribution.png',
        title=f'Proxy Selected Pseudo-label Distribution @ tau={tau_default}',
    )
    plot_class_distribution(
        unlabeled_default['class_distribution_selected'],
        exp_dir / 'unlabeled_selected_class_distribution.png',
        title=f'Unlabeled Selected Pseudo-label Distribution @ tau={tau_default}',
    )
    plot_epoch_dynamics(epoch_rows, exp_dir / 'training_dynamics.png')

    proxy_mask = np.array([row['weak_confidence'] >= tau_default for row in proxy_rows], dtype=bool)
    if int(proxy_mask.sum()) > 0:
        y_true = np.array([row['true_label'] for row in proxy_rows], dtype=np.int64)[proxy_mask]
        y_pred = np.array([row['weak_pred'] for row in proxy_rows], dtype=np.int64)[proxy_mask]
        plot_confusion_matrix(
            y_true=y_true,
            y_pred=y_pred,
            save_path=str(exp_dir / 'proxy_confusion_matrix_tau_default.png'),
            class_names=CLASS_NAMES,
            title=f'Proxy Pseudo-label Confusion @ tau={tau_default}',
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
        },
        'training_dynamics': epoch_summary,
        'proxy_default_threshold': proxy_default,
        'unlabeled_default_threshold': unlabeled_default,
        'proxy_threshold_sweep': proxy_sweep,
    }
    save_json(summary, exp_dir / 'summary.json')
    logger.info('FixMatch 伪标签诊断输出: %s', exp_dir)
    return summary


def main():
    args = parse_args()
    run_diagnostics(args)


if __name__ == '__main__':
    main()
