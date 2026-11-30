#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""跨域置信度与校准分析脚本。"""

from __future__ import annotations

import argparse
import logging
import random
import sys
from copy import deepcopy
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
import yaml
import h5py
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CODE_ROOT = PROJECT_ROOT / 'code'
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from core.h5_reader import H5Reader
from core.image_resize import SignalToImageProcessor
from models.backbones import Classifier, MeanTeacherModel
from scripts.analysis.fixmatch_pseudo_label_diagnostics import (
    FixMatchLabeledProbeDataset,
    FixMatchUnlabeledProbeDataset,
)
from utils.augmentation import (
    build_fixmatch_strong_signal_augmentation,
    build_fixmatch_weak_signal_augmentation,
)
from utils.calibration_analysis import (
    balanced_subset_indices,
    compute_aurc,
    compute_calibration_metrics,
    compute_fixmatch_consistency_calibration,
    compute_groupwise_calibration_metrics,
    compute_threshold_sweep,
    extract_prediction_statistics,
    plot_confidence_boxplot,
    plot_correct_wrong_confidence_hist,
    plot_fixmatch_consistency_calibration,
    plot_group_reliability_diagrams,
    plot_reliability_diagram,
    plot_risk_coverage_curves,
    save_json,
    summarize_correct_wrong_confidence,
    write_rows_csv,
)
from utils.metrics import CLASS_NAMES

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger(__name__)


class SingleViewProbeDataset(Dataset):
    """单视图校准分析数据集。"""

    def __init__(
        self,
        data_root: str,
        file_paths: Sequence[Path],
        processor_kwargs: Dict,
        labeled: bool = True,
        signal_transform=None,
        to_rgb: bool = True,
    ):
        self.data_root = Path(data_root)
        self.file_paths = [Path(p) for p in file_paths]
        self.h5_reader = H5Reader(data_root)
        self.processor = SignalToImageProcessor(**processor_kwargs)
        self.labeled = labeled
        self.signal_transform = signal_transform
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
        if self.labeled:
            data = self.h5_reader.read_single(file_path)
            signal = data['signal'].astype(np.float32).copy()
            sample_rate = int(data['sample_rate'])
            boundary_condition = int(data['boundary_condition'])
            class_idx = int(data['class_idx'])
            class_name = data['class_name']
        else:
            with h5py.File(file_path, 'r') as f:
                signal = f['signal']['acc_y'][:].astype(np.float32)
                sample_rate = int(f['metadata'].attrs.get('sampling_rate_Hz', 0))
                boundary_condition = int(f['metadata'].attrs.get('boundary_condition', 0))
            class_idx = None
            class_name = None

        if self.signal_transform is not None:
            signal = self.signal_transform(signal)
        image = self.processor.process(signal, sample_rate)
        record = {
            'image': self._to_tensor(image),
            'boundary_condition': boundary_condition,
            'file_path': str(file_path),
            'file_name': file_path.name,
            'sample_id': str(file_path),
        }
        if self.labeled:
            record['label'] = class_idx
            record['class_name'] = class_name
        return record


def parse_args():
    parser = argparse.ArgumentParser(description='Cross-domain calibration analysis')
    parser.add_argument(
        '--models',
        type=str,
        default='source_only_fair40,fine_tune_k5_fair40,fixmatch_main,mean_teacher_main,fixmatch_cat,fixmatch_da',
    )
    parser.add_argument('--data_root', type=str, default=str(PROJECT_ROOT))
    parser.add_argument('--exp_root', type=str, default=str(PROJECT_ROOT / 'experiments' / '14_cross_domain_calibration'))
    parser.add_argument('--run_name', type=str, default='main')
    parser.add_argument('--backbone', type=str, default='resnet50')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--n_bins', type=int, default=15)
    parser.add_argument('--thresholds', type=str, default='0.50,0.55,0.60,0.65,0.70,0.75,0.80,0.85,0.90,0.95,0.975')
    parser.add_argument('--max_test_samples_per_class', type=int, default=None)
    parser.add_argument('--max_unlabeled_samples', type=int, default=None)
    return parser.parse_args()


def default_model_specs() -> Dict[str, Dict]:
    return {
        'source_only_fair40': {
            'display_name': 'Source-only fair40',
            'model_type': 'classifier',
            'config': str(PROJECT_ROOT / 'configs' / 'source_only.yaml'),
            'checkpoint': str(PROJECT_ROOT / 'experiments' / '01_source_only' / 'resnet50_seed42_fair40_main' / 'fold_0' / 'checkpoints' / 'best_f1.pth'),
            'primary_view': 'standard',
            'dual_views': False,
        },
        'fine_tune_k5_fair40': {
            'display_name': 'Fine-tune K=5 fair40',
            'model_type': 'classifier',
            'config': str(PROJECT_ROOT / 'configs' / 'finetune.yaml'),
            'checkpoint': str(PROJECT_ROOT / 'experiments' / '02_finetune' / 'resnet50_k5_seed42_fair40_main' / 'checkpoints' / 'best_f1.pth'),
            'primary_view': 'standard',
            'dual_views': False,
        },
        'fixmatch_main': {
            'display_name': 'FixMatch K=5 main',
            'model_type': 'classifier',
            'config': str(PROJECT_ROOT / 'configs' / 'fixmatch.yaml'),
            'checkpoint': str(PROJECT_ROOT / 'experiments' / '03_fixmatch' / 'resnet50_fixmatch_k5_seed42_main' / 'checkpoints' / 'best_f1.pth'),
            'primary_view': 'weak',
            'dual_views': True,
        },
        'mean_teacher_main': {
            'display_name': 'Mean Teacher K=5 main',
            'model_type': 'mean_teacher',
            'config': str(PROJECT_ROOT / 'configs' / 'mean_teacher.yaml'),
            'checkpoint': str(PROJECT_ROOT / 'experiments' / '04_mean_teacher' / 'resnet50_meanteacher_k5_seed42_main' / 'checkpoints' / 'best_f1.pth'),
            'primary_view': 'standard',
            'dual_views': False,
        },
        'fixmatch_cat': {
            'display_name': 'FixMatch + Class-aware Threshold',
            'model_type': 'classifier',
            'config': str(PROJECT_ROOT / 'configs' / 'fixmatch_class_aware_threshold.yaml'),
            'checkpoint': str(PROJECT_ROOT / 'experiments' / '10_fixmatch_class_aware_threshold' / 'resnet50_fixmatch_cat_k5_seed42_main' / 'checkpoints' / 'best_f1.pth'),
            'primary_view': 'weak',
            'dual_views': True,
        },
        'fixmatch_da': {
            'display_name': 'FixMatch + Distribution Alignment',
            'model_type': 'classifier',
            'config': str(PROJECT_ROOT / 'configs' / 'fixmatch_distribution_alignment.yaml'),
            'checkpoint': str(PROJECT_ROOT / 'experiments' / '11_fixmatch_distribution_alignment' / 'resnet50_fixmatch_da_k5_seed42_main' / 'checkpoints' / 'best_f1.pth'),
            'primary_view': 'weak',
            'dual_views': True,
        },
    }


def load_config(config_path: str) -> Dict:
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def build_processor_kwargs(config: Dict) -> Dict:
    signal_cfg = config.get('signal', {})
    return {
        'resize_method': signal_cfg.get('resize_method', 'block_max'),
        'normalize_method': signal_cfg.get('normalize_method', 'zscore'),
        'spectrum_type': signal_cfg.get('spectrum_type', 'amplitude'),
    }


def parse_thresholds(text: str) -> List[float]:
    values = []
    for item in text.split(','):
        item = item.strip()
        if item:
            values.append(float(item))
    return values


def set_random_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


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
        if not candidates:
            continue
        n_select = min(max_per_class, len(candidates))
        chosen = rng.choice(len(candidates), size=n_select, replace=False)
        for idx in sorted(chosen.tolist()):
            selected.append(candidates[idx])
    return selected


def select_random_subset(files: Sequence[Path], max_samples: Optional[int], seed: int) -> List[Path]:
    if max_samples is None or max_samples >= len(files):
        return list(files)
    rng = np.random.default_rng(seed)
    chosen = sorted(rng.choice(len(files), size=max_samples, replace=False).tolist())
    return [files[idx] for idx in chosen]


def build_loader(dataset: Dataset, batch_size: int, num_workers: int) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
    )


def load_classifier(backbone: str, checkpoint_path: str, device: str) -> Classifier:
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    state_dict = checkpoint['model_state_dict'] if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint else checkpoint
    model = Classifier(backbone_name=backbone, num_classes=len(CLASS_NAMES), pretrained=False)
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()
    return model


def load_mean_teacher(backbone: str, checkpoint_path: str, device: str) -> MeanTeacherModel:
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    model = MeanTeacherModel(backbone_name=backbone, num_classes=len(CLASS_NAMES), pretrained=False)
    if isinstance(checkpoint, dict):
        teacher_state = checkpoint.get('teacher_state_dict', checkpoint.get('model_state_dict'))
        student_state = checkpoint.get('student_state_dict')
    else:
        teacher_state = checkpoint
        student_state = None
    model.teacher.load_state_dict(teacher_state)
    if student_state is not None:
        model.student.load_state_dict(student_state)
    else:
        model.student.load_state_dict(teacher_state)
    model = model.to(device)
    model.teacher.eval()
    model.student.eval()
    return model


def _probability_columns(prefix: str, probs: np.ndarray) -> Dict[str, float]:
    columns = {}
    for class_idx, class_name in enumerate(CLASS_NAMES):
        columns[f'{prefix}_prob_{class_name}'] = float(probs[class_idx])
    return columns


def gather_single_view_predictions(
    model,
    loader: DataLoader,
    device: str,
    prefix: str,
    logits_fn,
    labeled: bool,
) -> List[Dict]:
    rows: List[Dict] = []
    with torch.no_grad():
        for batch in loader:
            images = batch['image'].to(device)
            logits = logits_fn(model, images)
            probabilities = torch.softmax(logits, dim=-1).cpu().numpy()
            stats = extract_prediction_statistics(probabilities)

            file_paths = batch['file_path']
            file_names = batch['file_name']
            sample_ids = batch['sample_id']
            boundary_conditions = batch['boundary_condition'].cpu().numpy()
            labels = batch['label'].cpu().numpy() if labeled else None

            for idx in range(len(file_paths)):
                pred = int(stats['predictions'][idx])
                row = {
                    'sample_id': str(sample_ids[idx]),
                    'file_path': str(file_paths[idx]),
                    'file_name': str(file_names[idx]),
                    'boundary_condition': int(boundary_conditions[idx]),
                    f'{prefix}_pred': pred,
                    f'{prefix}_class_name': CLASS_NAMES[pred],
                    f'{prefix}_confidence': float(stats['confidences'][idx]),
                    f'{prefix}_margin': float(stats['margins'][idx]),
                    f'{prefix}_entropy': float(stats['entropy'][idx]),
                }
                row.update(_probability_columns(prefix, probabilities[idx]))
                if labeled:
                    true_label = int(labels[idx])
                    row.update({
                        'true_label': true_label,
                        'true_class_name': CLASS_NAMES[true_label],
                        f'{prefix}_correct': int(pred == true_label),
                    })
                rows.append(row)
    return rows


def gather_dual_view_predictions_classifier(
    model: Classifier,
    loader: DataLoader,
    device: str,
    labeled: bool,
) -> List[Dict]:
    rows: List[Dict] = []
    with torch.no_grad():
        for batch in loader:
            weak = batch['weak'].to(device)
            strong = batch['strong'].to(device)
            weak_prob = torch.softmax(model(weak), dim=-1).cpu().numpy()
            strong_prob = torch.softmax(model(strong), dim=-1).cpu().numpy()
            weak_stats = extract_prediction_statistics(weak_prob)
            strong_stats = extract_prediction_statistics(strong_prob)

            file_paths = batch['file_path']
            file_names = batch['file_name']
            boundaries = batch['boundary_condition'].cpu().numpy() if labeled else None
            labels = batch['label'].cpu().numpy() if labeled else None

            for idx in range(len(file_paths)):
                weak_pred = int(weak_stats['predictions'][idx])
                strong_pred = int(strong_stats['predictions'][idx])
                row = {
                    'sample_id': str(file_paths[idx]),
                    'file_path': str(file_paths[idx]),
                    'file_name': str(file_names[idx]),
                    'weak_pred': weak_pred,
                    'weak_class_name': CLASS_NAMES[weak_pred],
                    'weak_confidence': float(weak_stats['confidences'][idx]),
                    'weak_margin': float(weak_stats['margins'][idx]),
                    'weak_entropy': float(weak_stats['entropy'][idx]),
                    'strong_pred': strong_pred,
                    'strong_class_name': CLASS_NAMES[strong_pred],
                    'strong_confidence': float(strong_stats['confidences'][idx]),
                    'strong_margin': float(strong_stats['margins'][idx]),
                    'strong_entropy': float(strong_stats['entropy'][idx]),
                    'weak_strong_agree': int(weak_pred == strong_pred),
                }
                row.update(_probability_columns('weak', weak_prob[idx]))
                row.update(_probability_columns('strong', strong_prob[idx]))
                if labeled:
                    true_label = int(labels[idx])
                    row.update({
                        'boundary_condition': int(boundaries[idx]),
                        'true_label': true_label,
                        'true_class_name': CLASS_NAMES[true_label],
                        'weak_correct': int(weak_pred == true_label),
                        'strong_correct': int(strong_pred == true_label),
                    })
                rows.append(row)
    return rows


def merge_rows_by_key(base_rows: Sequence[Dict], extra_rows: Sequence[Dict], key: str = 'file_path') -> List[Dict]:
    merged = {row[key]: dict(row) for row in base_rows}
    for row in extra_rows:
        if row[key] not in merged:
            merged[row[key]] = dict(row)
        else:
            merged[row[key]].update(row)
    return list(merged.values())


def extract_view_arrays(rows: Sequence[Dict], prefix: str) -> Dict[str, np.ndarray]:
    probabilities = []
    for row in rows:
        probabilities.append([float(row[f'{prefix}_prob_{class_name}']) for class_name in CLASS_NAMES])
    return {
        'y_true': np.array([int(row['true_label']) for row in rows], dtype=np.int64),
        'probabilities': np.array(probabilities, dtype=np.float32),
        'boundary_condition': np.array([int(row['boundary_condition']) for row in rows], dtype=np.int64),
    }


def summarize_unlabeled(rows: Sequence[Dict], prefix: str) -> Dict:
    probabilities = np.array(
        [[float(row[f'{prefix}_prob_{class_name}']) for class_name in CLASS_NAMES] for row in rows],
        dtype=np.float32,
    )
    stats = extract_prediction_statistics(probabilities)
    predictions = stats['predictions']
    boundaries = np.array([int(row['boundary_condition']) for row in rows], dtype=np.int64)
    class_distribution = {class_name: int(np.sum(predictions == idx)) for idx, class_name in enumerate(CLASS_NAMES)}
    return {
        'support': int(len(rows)),
        'mean_confidence': float(np.mean(stats['confidences'])) if len(rows) > 0 else 0.0,
        'mean_margin': float(np.mean(stats['margins'])) if len(rows) > 0 else 0.0,
        'mean_entropy': float(np.mean(stats['entropy'])) if len(rows) > 0 else 0.0,
        'class_distribution': class_distribution,
        'ei_distribution': {str(ei): int(np.sum(boundaries == ei)) for ei in sorted(np.unique(boundaries).tolist())},
    }


def analyze_view(
    rows: Sequence[Dict],
    prefix: str,
    thresholds: Sequence[float],
    n_bins: int,
    seed: int,
) -> Dict:
    arrays = extract_view_arrays(rows, prefix)
    y_true = arrays['y_true']
    probabilities = arrays['probabilities']
    boundary_condition = arrays['boundary_condition']

    overall = compute_calibration_metrics(y_true, probabilities, n_bins=n_bins)
    threshold_rows = compute_threshold_sweep(y_true, probabilities, thresholds)
    overall['aurc'] = compute_aurc(threshold_rows)

    balanced_indices = balanced_subset_indices(y_true, seed=seed)
    if balanced_indices.size > 0:
        balanced_metrics = compute_calibration_metrics(y_true[balanced_indices], probabilities[balanced_indices], n_bins=n_bins)
    else:
        balanced_metrics = {}

    per_class_rows = []
    for item in compute_groupwise_calibration_metrics(y_true, probabilities, y_true, n_bins=n_bins):
        class_idx = int(item.pop('group'))
        item['class_idx'] = class_idx
        item['class_name'] = CLASS_NAMES[class_idx]
        per_class_rows.append(item)

    per_ei_rows = []
    for item in compute_groupwise_calibration_metrics(y_true, probabilities, boundary_condition, n_bins=n_bins):
        ei_value = int(item.pop('group'))
        item['ei'] = ei_value
        per_ei_rows.append(item)

    overall['balanced_subset_support'] = int(balanced_indices.size)
    overall['balanced_subset_accuracy'] = float(balanced_metrics.get('accuracy', 0.0))
    overall['balanced_subset_macro_f1'] = float(balanced_metrics.get('macro_f1', 0.0))
    overall['balanced_subset_ece'] = float(balanced_metrics.get('ece', 0.0))
    overall['balanced_subset_brier_score'] = float(balanced_metrics.get('brier_score', 0.0))
    overall['macro_class_ece_mean'] = float(np.mean([row['ece'] for row in per_class_rows])) if per_class_rows else 0.0
    overall['macro_class_gap_mean'] = float(np.mean([row['confidence_accuracy_gap'] for row in per_class_rows])) if per_class_rows else 0.0
    overall['macro_ei_ece_mean'] = float(np.mean([row['ece'] for row in per_ei_rows])) if per_ei_rows else 0.0
    overall['macro_ei_gap_mean'] = float(np.mean([row['confidence_accuracy_gap'] for row in per_ei_rows])) if per_ei_rows else 0.0

    correctness = np.array([int(row[f'{prefix}_correct']) for row in rows], dtype=np.int64)
    confidences = np.array([float(row[f'{prefix}_confidence']) for row in rows], dtype=np.float32)

    return {
        'overall': overall,
        'threshold_rows': threshold_rows,
        'per_class_rows': per_class_rows,
        'per_ei_rows': per_ei_rows,
        'correct_wrong_rows': summarize_correct_wrong_confidence(confidences, correctness),
        'reliability_table': overall['reliability_table'],
    }


def save_model_outputs(
    model_dir: Path,
    model_key: str,
    display_name: str,
    predictions_test: Sequence[Dict],
    predictions_unlabeled: Sequence[Dict],
    analyses: Dict[str, Dict],
    primary_view: str,
    unlabeled_summaries: Dict[str, Dict],
    consistency_rows: Optional[Sequence[Dict]] = None,
) -> Dict:
    model_dir.mkdir(parents=True, exist_ok=True)

    write_rows_csv(predictions_test, model_dir / 'predictions_real_test.csv')
    write_rows_csv(predictions_unlabeled, model_dir / 'predictions_real_unlabeled.csv')

    overall_rows = []
    threshold_rows = []
    per_class_rows = []
    per_ei_rows = []
    correct_wrong_rows = []
    summary_payload = {
        'model_key': model_key,
        'display_name': display_name,
        'primary_view': primary_view,
        'views': {},
        'unlabeled': unlabeled_summaries,
    }

    for view_name, analysis in analyses.items():
        overall_row = {'view': view_name}
        overall_row.update({k: v for k, v in analysis['overall'].items() if k != 'reliability_table'})
        overall_rows.append(overall_row)

        for row in analysis['threshold_rows']:
            record = {'view': view_name}
            record.update(row)
            threshold_rows.append(record)

        for row in analysis['per_class_rows']:
            record = {'view': view_name}
            record.update({k: v for k, v in row.items() if k != 'reliability_table'})
            per_class_rows.append(record)

        for row in analysis['per_ei_rows']:
            record = {'view': view_name}
            record.update({k: v for k, v in row.items() if k != 'reliability_table'})
            per_ei_rows.append(record)

        for row in analysis['correct_wrong_rows']:
            record = {'view': view_name}
            record.update(row)
            correct_wrong_rows.append(record)

        summary_payload['views'][view_name] = {k: v for k, v in analysis['overall'].items() if k != 'reliability_table'}

    write_rows_csv(overall_rows, model_dir / 'overall_metrics.csv')
    write_rows_csv(threshold_rows, model_dir / 'threshold_sweep.csv')
    write_rows_csv(per_class_rows, model_dir / 'per_class_metrics.csv')
    write_rows_csv(per_ei_rows, model_dir / 'per_ei_metrics.csv')
    write_rows_csv(correct_wrong_rows, model_dir / 'correct_vs_wrong_confidence.csv')

    primary = analyses[primary_view]
    plot_reliability_diagram(
        primary['reliability_table'],
        model_dir / 'reliability_overall.png',
        title=f'{display_name} - {primary_view} reliability',
    )
    plot_group_reliability_diagrams(
        [(row['class_name'], row['reliability_table']) for row in primary['per_class_rows']],
        model_dir / 'reliability_per_class.png',
        title=f'{display_name} - {primary_view} per-class reliability',
    )
    plot_group_reliability_diagrams(
        [(f"EI={row['ei']}", row['reliability_table']) for row in primary['per_ei_rows']],
        model_dir / 'reliability_per_ei.png',
        title=f'{display_name} - {primary_view} per-EI reliability',
    )
    plot_risk_coverage_curves(
        {view_name: analysis['threshold_rows'] for view_name, analysis in analyses.items()},
        model_dir / 'risk_coverage_curve.png',
        title=f'{display_name} - risk coverage',
    )

    correctness = np.array([int(row[f'{primary_view}_correct']) for row in predictions_test], dtype=np.int64)
    confidences = np.array([float(row[f'{primary_view}_confidence']) for row in predictions_test], dtype=np.float32)
    class_labels = np.array([int(row['true_label']) for row in predictions_test], dtype=np.int64)
    ei_values = np.array([int(row['boundary_condition']) for row in predictions_test], dtype=np.int64)
    plot_correct_wrong_confidence_hist(
        confidences,
        correctness,
        model_dir / 'correct_wrong_confidence_hist.png',
        title=f'{display_name} - {primary_view} confidence by correctness',
    )
    plot_confidence_boxplot(
        confidences,
        class_labels,
        list(range(len(CLASS_NAMES))),
        model_dir / 'confidence_boxplot_by_class.png',
        title=f'{display_name} - {primary_view} confidence by class',
        x_label='True class',
        tick_labels=CLASS_NAMES,
    )
    plot_confidence_boxplot(
        confidences,
        ei_values,
        sorted(np.unique(ei_values).tolist()),
        model_dir / 'confidence_boxplot_by_ei.png',
        title=f'{display_name} - {primary_view} confidence by EI',
        x_label='Boundary condition EI',
    )

    if consistency_rows is not None:
        write_rows_csv(consistency_rows, model_dir / 'fixmatch_consistency_calibration.csv')
        plot_fixmatch_consistency_calibration(
            consistency_rows,
            model_dir / 'fixmatch_weak_strong_calibration.png',
            title=f'{display_name} - weak/strong consistency calibration',
        )

    save_json(summary_payload, model_dir / 'summary.json')
    return summary_payload


def build_model_specs(args) -> Dict[str, Dict]:
    if hasattr(args, 'model_specs') and args.model_specs is not None:
        return args.model_specs
    specs = default_model_specs()
    selected = [item.strip() for item in args.models.split(',') if item.strip()]
    return {name: specs[name] for name in selected}


def run_analysis(args) -> Dict:
    set_random_seed(args.seed)
    exp_dir = Path(args.exp_root) / args.run_name
    exp_dir.mkdir(parents=True, exist_ok=True)

    thresholds = parse_thresholds(args.thresholds)
    model_specs = build_model_specs(args)
    reader = H5Reader(args.data_root)
    test_files = select_balanced_subset(
        reader.collect_files(subset='test', source='real', labeled=True),
        reader=reader,
        max_per_class=args.max_test_samples_per_class,
        seed=args.seed,
    )
    unlabeled_files = select_random_subset(
        reader.collect_files(subset='train', source='real', labeled=False),
        max_samples=args.max_unlabeled_samples,
        seed=args.seed,
    )

    aggregate_rows = []
    aggregate_summary = {
        'run_name': args.run_name,
        'test_samples': len(test_files),
        'unlabeled_samples': len(unlabeled_files),
        'models': {},
    }

    for model_key, spec in model_specs.items():
        logger.info('analyze model: %s', model_key)
        config = deepcopy(load_config(spec['config']))
        processor_kwargs = build_processor_kwargs(config)
        backbone = spec.get('backbone', args.backbone)
        primary_view = spec.get('primary_view', 'standard')

        standard_test_dataset = SingleViewProbeDataset(
            data_root=args.data_root,
            file_paths=test_files,
            processor_kwargs=processor_kwargs,
            labeled=True,
            signal_transform=None,
            to_rgb=config.get('signal', {}).get('to_rgb', True),
        )
        standard_unlabeled_dataset = SingleViewProbeDataset(
            data_root=args.data_root,
            file_paths=unlabeled_files,
            processor_kwargs=processor_kwargs,
            labeled=False,
            signal_transform=None,
            to_rgb=config.get('signal', {}).get('to_rgb', True),
        )
        standard_test_loader = build_loader(standard_test_dataset, args.batch_size, args.num_workers)
        standard_unlabeled_loader = build_loader(standard_unlabeled_dataset, args.batch_size, args.num_workers)

        if spec['model_type'] == 'mean_teacher':
            model = load_mean_teacher(backbone, spec['checkpoint'], args.device)
            logits_fn = lambda mdl, x: mdl.teacher(x)
        else:
            model = load_classifier(backbone, spec['checkpoint'], args.device)
            logits_fn = lambda mdl, x: mdl(x)

        standard_test_rows = gather_single_view_predictions(
            model=model,
            loader=standard_test_loader,
            device=args.device,
            prefix='standard',
            logits_fn=logits_fn,
            labeled=True,
        )
        standard_unlabeled_rows = gather_single_view_predictions(
            model=model,
            loader=standard_unlabeled_loader,
            device=args.device,
            prefix='standard',
            logits_fn=logits_fn,
            labeled=False,
        )

        merged_test_rows = list(standard_test_rows)
        merged_unlabeled_rows = list(standard_unlabeled_rows)
        analyses = {
            'standard': analyze_view(standard_test_rows, 'standard', thresholds, args.n_bins, args.seed),
        }
        unlabeled_summaries = {
            'standard': summarize_unlabeled(standard_unlabeled_rows, 'standard'),
        }
        consistency_rows = None

        if spec.get('dual_views', False):
            weak_aug = build_fixmatch_weak_signal_augmentation(config.get('augmentation', {}).get('fixmatch', {}).get('weak', {}))
            strong_aug = build_fixmatch_strong_signal_augmentation(config.get('augmentation', {}).get('fixmatch', {}).get('strong', {}))

            dual_test_dataset = FixMatchLabeledProbeDataset(
                data_root=args.data_root,
                file_paths=test_files,
                weak_transform=weak_aug,
                strong_transform=strong_aug,
                processor_kwargs=processor_kwargs,
                to_rgb=config.get('signal', {}).get('to_rgb', True),
            )
            dual_unlabeled_dataset = FixMatchUnlabeledProbeDataset(
                data_root=args.data_root,
                file_paths=unlabeled_files,
                weak_transform=weak_aug,
                strong_transform=strong_aug,
                processor_kwargs=processor_kwargs,
                to_rgb=config.get('signal', {}).get('to_rgb', True),
            )
            dual_test_loader = build_loader(dual_test_dataset, args.batch_size, args.num_workers)
            dual_unlabeled_loader = build_loader(dual_unlabeled_dataset, args.batch_size, args.num_workers)

            dual_test_rows = gather_dual_view_predictions_classifier(model, dual_test_loader, args.device, labeled=True)
            dual_unlabeled_rows = gather_dual_view_predictions_classifier(model, dual_unlabeled_loader, args.device, labeled=False)

            merged_test_rows = merge_rows_by_key(merged_test_rows, dual_test_rows)
            merged_unlabeled_rows = merge_rows_by_key(merged_unlabeled_rows, dual_unlabeled_rows)

            analyses['weak'] = analyze_view(merged_test_rows, 'weak', thresholds, args.n_bins, args.seed)
            analyses['strong'] = analyze_view(merged_test_rows, 'strong', thresholds, args.n_bins, args.seed)
            unlabeled_summaries['weak'] = summarize_unlabeled(merged_unlabeled_rows, 'weak')
            unlabeled_summaries['strong'] = summarize_unlabeled(merged_unlabeled_rows, 'strong')

            consistency_rows = compute_fixmatch_consistency_calibration(
                weak_confidences=np.array([float(row['weak_confidence']) for row in merged_test_rows], dtype=np.float32),
                weak_correctness=np.array([int(row['weak_correct']) for row in merged_test_rows], dtype=np.int64),
                strong_correctness=np.array([int(row['strong_correct']) for row in merged_test_rows], dtype=np.int64),
                agreement=np.array([int(row['weak_strong_agree']) for row in merged_test_rows], dtype=np.int64),
                n_bins=args.n_bins,
            )

        model_summary = save_model_outputs(
            model_dir=exp_dir / model_key,
            model_key=model_key,
            display_name=spec['display_name'],
            predictions_test=merged_test_rows,
            predictions_unlabeled=merged_unlabeled_rows,
            analyses=analyses,
            primary_view=primary_view,
            unlabeled_summaries=unlabeled_summaries,
            consistency_rows=consistency_rows,
        )
        aggregate_summary['models'][model_key] = model_summary

        for view_name, analysis in analyses.items():
            row = {
                'model': model_key,
                'display_name': spec['display_name'],
                'primary_view': int(view_name == primary_view),
                'view': view_name,
            }
            row.update({k: v for k, v in analysis['overall'].items() if k != 'reliability_table'})
            aggregate_rows.append(row)

    write_rows_csv(aggregate_rows, exp_dir / 'model_view_summary.csv')
    save_json(aggregate_summary, exp_dir / 'summary.json')
    logger.info('cross-domain calibration analysis completed: %s', exp_dir)
    return aggregate_summary


def main():
    args = parse_args()
    run_analysis(args)


if __name__ == '__main__':
    main()
