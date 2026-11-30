#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""域投影与域距离分析脚本。"""

from __future__ import annotations

import argparse
import logging
import sys
from copy import deepcopy
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CODE_ROOT = PROJECT_ROOT / 'code'
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from core.dataset import IEDefectDataset
from models.backbones import Classifier
from utils.domain_analysis import (
    build_domain_metrics,
    compute_projection_embeddings,
    reduce_raw_features,
    save_embeddings_csv,
    save_json,
    save_projection_figure,
)

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger(__name__)


DEFAULT_CHECKPOINTS = {
    'source_init': PROJECT_ROOT / 'experiments' / '01_source_only' / 'source_pretrain_resnet50_full' / 'checkpoints' / 'best_f1.pth',
    'finetune_k5_seed42': PROJECT_ROOT / 'experiments' / '02_finetune' / 'resnet50_k5_seed42_main' / 'checkpoints' / 'best_f1.pth',
    'fixmatch_k5_seed42': PROJECT_ROOT / 'experiments' / '03_fixmatch' / 'resnet50_fixmatch_k5_seed42_main' / 'checkpoints' / 'best_f1.pth',
}


def parse_args():
    parser = argparse.ArgumentParser(description='Domain projection and domain distance analysis')
    parser.add_argument('--config', type=str, default=str(PROJECT_ROOT / 'configs' / 'fixmatch.yaml'))
    parser.add_argument('--data_root', type=str, default=str(PROJECT_ROOT))
    parser.add_argument('--exp_root', type=str, default=str(PROJECT_ROOT / 'experiments' / '06_domain_projection'))
    parser.add_argument('--run_name', type=str, default='resnet50_seed42_mainline_k5')
    parser.add_argument('--backbone', type=str, default='resnet50')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--samples_per_class', type=int, default=None)
    parser.add_argument('--raw_pca_dim', type=int, default=64)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--source_checkpoint', type=str, default=str(DEFAULT_CHECKPOINTS['source_init']))
    parser.add_argument('--finetune_checkpoint', type=str, default=str(DEFAULT_CHECKPOINTS['finetune_k5_seed42']))
    parser.add_argument('--fixmatch_checkpoint', type=str, default=str(DEFAULT_CHECKPOINTS['fixmatch_k5_seed42']))
    parser.add_argument('--skip_raw', action='store_true')
    return parser.parse_args()


def load_config(config_path: str) -> Dict:
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def build_processor_kwargs(config: Dict) -> Dict:
    signal_cfg = config.get('signal', {})
    cache_cfg = config.get('cache', {})
    kwargs = {
        'resize_method': signal_cfg.get('resize_method', 'block_max'),
        'normalize_method': signal_cfg.get('normalize_method', 'zscore'),
        'spectrum_type': signal_cfg.get('spectrum_type', 'amplitude'),
    }
    if cache_cfg.get('enabled', True):
        kwargs['cache_root'] = cache_cfg.get('root_dir', 'dataset_cache')
        kwargs['cache_namespace'] = 'domain_projection'
    return kwargs


def build_dataset(data_root: str, config: Dict, subset: str, source: str) -> IEDefectDataset:
    return IEDefectDataset(
        data_root=data_root,
        subset=subset,
        source=source,
        labeled=True,
        transform=None,
        to_rgb=config.get('signal', {}).get('to_rgb', True),
        return_metadata=True,
        processor_kwargs=build_processor_kwargs(config),
        cache_limit=2048,
    )


def collect_labels(dataset: IEDefectDataset) -> np.ndarray:
    labels: List[int] = []
    for file_path in dataset.files:
        labels.append(int(dataset.h5_reader.read_single(file_path)['class_idx']))
    return np.array(labels, dtype=np.int64)


def sample_balanced_indices(labels: np.ndarray, n_per_class: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    indices: List[int] = []
    for class_idx in sorted(set(labels.tolist())):
        class_indices = np.where(labels == class_idx)[0]
        chosen = rng.choice(class_indices, size=n_per_class, replace=False)
        indices.extend(chosen.tolist())
    return np.array(sorted(indices), dtype=np.int64)


def determine_samples_per_class(
    source_labels: np.ndarray,
    real_labels: np.ndarray,
    requested: Optional[int],
) -> int:
    source_counts = [int(np.sum(source_labels == class_idx)) for class_idx in sorted(set(source_labels.tolist()))]
    real_counts = [int(np.sum(real_labels == class_idx)) for class_idx in sorted(set(real_labels.tolist()))]
    limit = min(min(source_counts), min(real_counts))
    if requested is None:
        return limit
    return min(requested, limit)


def collect_samples(
    dataset: IEDefectDataset,
    indices: np.ndarray,
    domain_idx: int,
) -> List[Dict]:
    samples: List[Dict] = []
    for idx in indices.tolist():
        image, label, metadata = dataset[idx]
        samples.append({
            'image': image,
            'label': int(label),
            'domain_idx': domain_idx,
            'boundary_condition': int(metadata['boundary_condition']),
            'sample_id': f"{metadata['source_type']}::{metadata['file_name']}::{idx}",
        })
    return samples


def stack_samples(source_samples: Sequence[Dict], real_samples: Sequence[Dict]):
    all_samples = list(source_samples) + list(real_samples)
    images = torch.stack([sample['image'] for sample in all_samples], dim=0)
    class_labels = np.array([sample['label'] for sample in all_samples], dtype=np.int64)
    domain_labels = np.array([sample['domain_idx'] for sample in all_samples], dtype=np.int64)
    boundary_conditions = np.array([sample['boundary_condition'] for sample in all_samples], dtype=np.int64)
    sample_ids = [sample['sample_id'] for sample in all_samples]
    return images, class_labels, domain_labels, boundary_conditions, sample_ids


def load_model_from_checkpoint(backbone: str, checkpoint_path: str, num_classes: int, device: str) -> Classifier:
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    state_dict = checkpoint['model_state_dict'] if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint else checkpoint

    model = Classifier(backbone_name=backbone, num_classes=num_classes, pretrained=False)
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()
    return model


def extract_features(
    model: Classifier,
    images: torch.Tensor,
    batch_size: int,
    num_workers: int,
    device: str,
) -> np.ndarray:
    loader = DataLoader(
        TensorDataset(images),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.startswith('cuda'),
    )

    outputs: List[np.ndarray] = []
    with torch.no_grad():
        for (batch_images,) in loader:
            batch_images = batch_images.to(device, non_blocking=True)
            features = model.get_features(batch_images)
            outputs.append(features.detach().float().cpu().numpy())

    return np.concatenate(outputs, axis=0).astype(np.float32)


def run_single_analysis(
    name: str,
    features: np.ndarray,
    class_labels: np.ndarray,
    domain_labels: np.ndarray,
    boundary_conditions: np.ndarray,
    sample_ids: Sequence[str],
    class_names: Sequence[str],
    seed: int,
    output_dir: Path,
    extra_stats: Optional[Dict] = None,
) -> Dict:
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics = build_domain_metrics(
        features=features,
        class_labels=class_labels,
        domain_labels=domain_labels,
        boundary_conditions=boundary_conditions,
        class_names=class_names,
        seed=seed,
    )
    if extra_stats:
        metrics['feature_stats'] = extra_stats

    embeddings = compute_projection_embeddings(features, seed=seed)
    for method_name, coords in embeddings.items():
        save_embeddings_csv(
            output_dir / f'{method_name}_embeddings.csv',
            coords,
            sample_ids,
            class_labels,
            domain_labels,
            boundary_conditions,
            class_names,
        )
        save_projection_figure(
            output_dir / f'{method_name}_projection.png',
            coords,
            class_labels,
            domain_labels,
            boundary_conditions,
            class_names,
            title=f'{name} - {method_name.upper()}',
        )

    save_json(metrics, output_dir / 'metrics.json')
    logger.info(
        '%s | MMD=%.4f | CORAL=%.4f | DomainAcc=%.4f',
        name,
        metrics['global']['mmd_rbf'],
        metrics['global']['coral_distance'],
        metrics['global']['domain_classifier_accuracy']['mean'],
    )
    return metrics


def build_comparison_table(model_metrics: Dict[str, Dict]) -> List[Dict]:
    rows = []
    for model_name, metrics in model_metrics.items():
        class_summary = metrics['class_alignment']['summary']
        rows.append({
            'model': model_name,
            'mmd_rbf': float(metrics['global']['mmd_rbf']),
            'coral_distance': float(metrics['global']['coral_distance']),
            'domain_classifier_accuracy': float(metrics['global']['domain_classifier_accuracy']['mean']),
            'domain_classifier_std': float(metrics['global']['domain_classifier_accuracy']['std']),
            'mean_center_distance': float(class_summary['mean_center_distance']),
            'mean_normalized_center_distance': float(class_summary['mean_normalized_center_distance']),
            'real_boundary_mean_distance': float(metrics['real_boundary_shift']['mean_pairwise_center_distance']),
        })
    rows.sort(key=lambda item: item['mmd_rbf'])
    return rows


def write_comparison_csv(rows: Sequence[Dict], output_path: Path) -> None:
    header = [
        'model',
        'mmd_rbf',
        'coral_distance',
        'domain_classifier_accuracy',
        'domain_classifier_std',
        'mean_center_distance',
        'mean_normalized_center_distance',
        'real_boundary_mean_distance',
    ]
    lines = [','.join(header)]
    for row in rows:
        lines.append(','.join([str(row[key]) for key in header]))
    output_path.write_text('\n'.join(lines), encoding='utf-8')


def run_domain_projection(args) -> Dict:
    config = deepcopy(load_config(args.config))
    config.setdefault('model', {})['backbone'] = args.backbone

    exp_dir = Path(args.exp_root) / args.run_name
    exp_dir.mkdir(parents=True, exist_ok=True)

    source_dataset = build_dataset(args.data_root, config, subset='train', source='simulate')
    real_dataset = build_dataset(args.data_root, config, subset='test', source='real')

    source_labels = collect_labels(source_dataset)
    real_labels = collect_labels(real_dataset)
    samples_per_class = determine_samples_per_class(source_labels, real_labels, args.samples_per_class)

    source_indices = sample_balanced_indices(source_labels, samples_per_class, seed=args.seed)
    real_indices = sample_balanced_indices(real_labels, samples_per_class, seed=args.seed)

    source_samples = collect_samples(source_dataset, source_indices, domain_idx=0)
    real_samples = collect_samples(real_dataset, real_indices, domain_idx=1)
    images, class_labels, domain_labels, boundary_conditions, sample_ids = stack_samples(source_samples, real_samples)
    class_names = config.get('class_names', ['Delamination', 'Void', 'Honeycomb', 'Dense'])

    logger.info(
        '域分析样本构成 | per_class=%d | source=%d | real=%d | total=%d',
        samples_per_class,
        len(source_samples),
        len(real_samples),
        images.shape[0],
    )

    model_metrics: Dict[str, Dict] = {}

    if not args.skip_raw:
        raw_flat = images[:, 0].reshape(images.shape[0], -1).cpu().numpy()
        raw_features, raw_stats = reduce_raw_features(raw_flat, n_components=args.raw_pca_dim, seed=args.seed)
        model_metrics['raw_input'] = run_single_analysis(
            name='raw_input',
            features=raw_features,
            class_labels=class_labels,
            domain_labels=domain_labels,
            boundary_conditions=boundary_conditions,
            sample_ids=sample_ids,
            class_names=class_names,
            seed=args.seed,
            output_dir=exp_dir / 'raw_input',
            extra_stats=raw_stats,
        )

    checkpoint_map = {
        'source_init': args.source_checkpoint,
        'finetune_k5_seed42': args.finetune_checkpoint,
        'fixmatch_k5_seed42': args.fixmatch_checkpoint,
    }

    for model_name, checkpoint_path in checkpoint_map.items():
        ckpt_path = Path(checkpoint_path).expanduser().resolve()
        if not ckpt_path.exists():
            raise FileNotFoundError(f'Checkpoint 不存在: {ckpt_path}')

        model = load_model_from_checkpoint(
            backbone=args.backbone,
            checkpoint_path=str(ckpt_path),
            num_classes=len(class_names),
            device=args.device,
        )
        features = extract_features(
            model=model,
            images=images,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            device=args.device,
        )
        model_metrics[model_name] = run_single_analysis(
            name=model_name,
            features=features,
            class_labels=class_labels,
            domain_labels=domain_labels,
            boundary_conditions=boundary_conditions,
            sample_ids=sample_ids,
            class_names=class_names,
            seed=args.seed,
            output_dir=exp_dir / model_name,
            extra_stats={'feature_dim': int(features.shape[1])},
        )

    comparison_rows = build_comparison_table(model_metrics)
    write_comparison_csv(comparison_rows, exp_dir / 'comparison.csv')
    summary = {
        'setup': {
            'backbone': args.backbone,
            'samples_per_class': int(samples_per_class),
            'source_samples': int(len(source_samples)),
            'real_samples': int(len(real_samples)),
            'seed': int(args.seed),
            'source_checkpoint': str(Path(args.source_checkpoint).expanduser().resolve()),
            'finetune_checkpoint': str(Path(args.finetune_checkpoint).expanduser().resolve()),
            'fixmatch_checkpoint': str(Path(args.fixmatch_checkpoint).expanduser().resolve()),
        },
        'comparison': comparison_rows,
        'models': model_metrics,
    }
    save_json(summary, exp_dir / 'summary.json')
    logger.info('域投影与距离分析输出: %s', exp_dir)
    return summary


def main():
    args = parse_args()
    run_domain_projection(args)


if __name__ == '__main__':
    main()
