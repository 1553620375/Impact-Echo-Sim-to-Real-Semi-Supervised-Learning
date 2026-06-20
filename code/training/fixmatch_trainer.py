import csv
import json
import logging
import math
from itertools import cycle
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from core.dataset import IEDefectDataset
from core.fixmatch_dataset import FixMatchUnlabeledDataset, SignalImageDataset
from losses.classification_loss import ClassificationLoss, PseudoLabelLoss
from losses.domain_alignment_loss import PrototypeAlignmentLoss
from models.backbones import BACKBONE_NAMES, Classifier
from training.base_trainer import EarlyStopping
from training.finetune_trainer import FineTuneTrainer
from utils.class_aware_threshold import ClassAwareThresholdController
from utils.distribution_alignment import DistributionAlignment
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class FixMatchTrainer(FineTuneTrainer):

    def _get_checkpoint_selection_cfg(self) -> Dict:
        training_cfg = self.config.get('training', {})
        return training_cfg.get('checkpoint_selection', {})

    def _get_checkpoint_selection_start_epoch(self) -> int:
        cfg = self._get_checkpoint_selection_cfg()
        return max(1, int(cfg.get('start_epoch', 1)))

    def _get_extra_checkpoint_epochs(self) -> List[int]:
        cfg = self._get_checkpoint_selection_cfg()
        raw_epochs = cfg.get('extra_save_epochs', [])
        if raw_epochs is None:
            return []
        return sorted({max(1, int(epoch)) for epoch in raw_epochs})

    def _get_test_eval_epochs(self) -> List[int]:
        raw_epochs = self.config.get('training', {}).get('test_eval_epochs', [])
        if raw_epochs is None:
            return []
        if isinstance(raw_epochs, str):
            raw_epochs = [item.strip() for item in raw_epochs.split(',') if item.strip()]
        return sorted({max(1, int(epoch)) for epoch in raw_epochs})

    def _get_fixmatch_data_cfg(self) -> Dict:
        return self.config.get('data', {}).get('fixmatch', {})

    def _get_cache_limit(self, key: str, default: int) -> int:
        cfg = self._get_fixmatch_data_cfg()
        return int(cfg.get(key, default))

    def _get_preload_raw(self, key: str, default: bool) -> bool:
        cfg = self._get_fixmatch_data_cfg()
        return bool(cfg.get(key, default))

    def build_source_train_dataset(self, data_root: str) -> SignalImageDataset:
        aug_cfg = self.config.get('augmentation', {}).get('fixmatch', {}).get('weak', {})
        return SignalImageDataset(data_root=data_root, subset='train', source='simulate', labeled=True, signal_transform=self._build_weak_signal_aug(aug_cfg), to_rgb=self.config.get('signal', {}).get('to_rgb', True), processor_kwargs=self._get_processor_kwargs(), cache_limit=self._get_cache_limit('source_cache_limit', 1024), preload_raw=self._get_preload_raw('preload_source_raw', False))

    def build_target_labeled_train_dataset(self, data_root: str) -> SignalImageDataset:
        aug_cfg = self.config.get('augmentation', {}).get('fixmatch', {}).get('weak', {})
        return SignalImageDataset(data_root=data_root, subset='train', source='real', labeled=True, signal_transform=self._build_weak_signal_aug(aug_cfg), to_rgb=self.config.get('signal', {}).get('to_rgb', True), processor_kwargs=self._get_processor_kwargs(), cache_limit=self._get_cache_limit('target_labeled_cache_limit', 512), preload_raw=self._get_preload_raw('preload_target_labeled_raw', True))

    def build_unlabeled_train_dataset(self, data_root: str) -> FixMatchUnlabeledDataset:
        weak_cfg = self.config.get('augmentation', {}).get('fixmatch', {}).get('weak', {})
        strong_cfg = self.config.get('augmentation', {}).get('fixmatch', {}).get('strong', {})
        return FixMatchUnlabeledDataset(data_root=data_root, subset='train', weak_signal_transform=self._build_weak_signal_aug(weak_cfg), strong_signal_transform=self._build_strong_signal_aug(strong_cfg), to_rgb=self.config.get('signal', {}).get('to_rgb', True), processor_kwargs=self._get_processor_kwargs(), cache_limit=self._get_cache_limit('unlabeled_cache_limit', 512), preload_raw=self._get_preload_raw('preload_unlabeled_raw', True))

    def _build_weak_signal_aug(self, config: Dict):
        from utils.augmentation import build_fixmatch_weak_signal_augmentation
        return build_fixmatch_weak_signal_augmentation(config)

    def _build_strong_signal_aug(self, config: Dict):
        from utils.augmentation import build_fixmatch_strong_signal_augmentation
        return build_fixmatch_strong_signal_augmentation(config)

    def _get_distribution_alignment_cfg(self) -> Dict:
        semi_cfg = self.config.get('semi_supervised', {})
        return semi_cfg.get('distribution_alignment', {})

    def _distribution_alignment_enabled(self) -> bool:
        return bool(self._get_distribution_alignment_cfg().get('enabled', False))

    def _build_distribution_alignment(self, num_classes: int) -> DistributionAlignment:
        da_cfg = self._get_distribution_alignment_cfg()
        return DistributionAlignment(num_classes=num_classes, target_distribution=da_cfg.get('target_distribution'), ema_momentum=float(da_cfg.get('ema_momentum', 0.999)), eps=float(da_cfg.get('eps', 1e-06)))

    def _sanitize_stat_name(self, value: str) -> str:
        return value.strip().lower().replace(' ', '_').replace('-', '_')

    def _get_class_aware_threshold_cfg(self) -> Dict:
        semi_cfg = self.config.get('semi_supervised', {})
        return semi_cfg.get('class_aware_threshold', {})

    def _class_aware_threshold_enabled(self) -> bool:
        return bool(self._get_class_aware_threshold_cfg().get('enabled', False))

    def _get_calibration_aware_selection_cfg(self) -> Dict:
        semi_cfg = self.config.get('semi_supervised', {})
        return semi_cfg.get('calibration_aware_selection', {})

    def _calibration_aware_selection_enabled(self) -> bool:
        return bool(self._get_calibration_aware_selection_cfg().get('enabled', False))

    def _get_budgeted_selection_cfg(self) -> Dict:
        cal_cfg = self._get_calibration_aware_selection_cfg()
        return cal_cfg.get('budgeted_selection', {})

    def _budgeted_selection_enabled(self) -> bool:
        return bool(self._get_budgeted_selection_cfg().get('enabled', False))

    def _get_dense_capped_selection_cfg(self) -> Dict:
        budget_cfg = self._get_budgeted_selection_cfg()
        return budget_cfg.get('dense_capped_selection', {})

    def _dense_capped_selection_enabled(self) -> bool:
        return bool(self._get_dense_capped_selection_cfg().get('enabled', False))

    def _get_hardest_class_targeted_selection_cfg(self) -> Dict:
        semi_cfg = self.config.get('semi_supervised', {})
        return semi_cfg.get('hardest_class_targeted_selection', {})

    def _hardest_class_targeted_selection_enabled(self) -> bool:
        return bool(self._get_hardest_class_targeted_selection_cfg().get('enabled', False))

    def _get_prototype_alignment_cfg(self) -> Dict:
        semi_cfg = self.config.get('semi_supervised', {})
        return semi_cfg.get('prototype_alignment', {})

    def _prototype_alignment_enabled(self) -> bool:
        return bool(self._get_prototype_alignment_cfg().get('enabled', False))

    def _get_stagewise_class_selection_cfg(self) -> Dict:
        semi_cfg = self.config.get('semi_supervised', {})
        return semi_cfg.get('stagewise_class_selection', {})

    def _stagewise_class_selection_enabled(self) -> bool:
        return bool(self._get_stagewise_class_selection_cfg().get('enabled', False))

    def _resolve_hardest_class_runtime_cfg(self, epoch: int) -> Dict:
        cfg = dict(self._get_hardest_class_targeted_selection_cfg())
        schedule = cfg.get('schedule', [])
        if isinstance(schedule, list):
            for stage in schedule:
                if not isinstance(stage, dict):
                    continue
                start_epoch = int(stage.get('start_epoch', 1))
                end_epoch = int(stage.get('end_epoch', 10 ** 9))
                if start_epoch <= epoch <= end_epoch:
                    merged = dict(cfg)
                    merged.update(stage)
                    merged.pop('schedule', None)
                    return merged
        cfg.pop('schedule', None)
        return cfg

    def _resolve_class_index(self, class_spec, class_names: List[str]) -> int:
        if isinstance(class_spec, int):
            return int(class_spec)
        if isinstance(class_spec, str):
            normalized = self._sanitize_stat_name(class_spec)
            for idx, name in enumerate(class_names):
                if self._sanitize_stat_name(name) == normalized:
                    return idx
        raise ValueError(f'无法解析类别索引: {class_spec}')

    def _resolve_class_name(self, class_spec, class_names: List[str]) -> str:
        return class_names[self._resolve_class_index(class_spec, class_names)]

    def _get_prototype_guided_selection_cfg(self) -> Dict:
        semi_cfg = self.config.get('semi_supervised', {})
        return semi_cfg.get('prototype_guided_selection', {})

    def _prototype_guided_selection_enabled(self) -> bool:
        return bool(self._get_prototype_guided_selection_cfg().get('enabled', False))

    def _resolve_selection_threshold(self) -> float:
        semi_cfg = self.config.get('semi_supervised', {})
        cal_cfg = self._get_calibration_aware_selection_cfg()
        proto_cfg = self._get_prototype_guided_selection_cfg()
        if self._calibration_aware_selection_enabled():
            return float(cal_cfg.get('selection_threshold', semi_cfg.get('confidence_threshold', 0.95)))
        if self._prototype_guided_selection_enabled():
            return float(proto_cfg.get('selection_threshold', semi_cfg.get('confidence_threshold', 0.95)))
        return float(semi_cfg.get('confidence_threshold', 0.95))

    def _normalize_embeddings(self, features: torch.Tensor, eps: float=1e-12) -> torch.Tensor:
        return F.normalize(features.float(), dim=-1, eps=eps)

    def _compute_class_prototypes(self, model: Classifier, prototype_loader: DataLoader, num_classes: int, normalize_features: bool=True, eps: float=1e-12) -> torch.Tensor:
        was_training = model.training
        model.eval()
        feature_sums = None
        feature_counts = torch.zeros(num_classes, device=self.device, dtype=torch.float32)
        with torch.no_grad():
            for images, labels in prototype_loader:
                images = images.to(self.device, non_blocking=True)
                labels = labels.to(self.device, non_blocking=True)
                with torch.amp.autocast('cuda', enabled=self.use_amp):
                    features = model.get_features(images)
                features = features.float()
                if normalize_features:
                    features = self._normalize_embeddings(features, eps=eps)
                if feature_sums is None:
                    feature_sums = torch.zeros(num_classes, features.shape[-1], device=self.device, dtype=torch.float32)
                feature_sums.index_add_(0, labels, features)
                feature_counts.index_add_(0, labels, torch.ones(labels.shape[0], device=self.device, dtype=torch.float32))
        if was_training:
            model.train()
        if feature_sums is None:
            raise ValueError('prototype_loader 为空，无法计算目标域类原型')
        missing_classes = torch.nonzero(feature_counts <= 0.0, as_tuple=False).squeeze(1)
        if missing_classes.numel() > 0:
            raise ValueError(f'存在没有目标域原型的类别: {missing_classes.detach().cpu().tolist()}')
        prototypes = feature_sums / feature_counts.unsqueeze(1).clamp_min(1.0)
        if normalize_features:
            prototypes = self._normalize_embeddings(prototypes, eps=eps)
        return prototypes.detach()

    def _compute_target_class_prototypes(self, model: Classifier, prototype_loader: DataLoader, num_classes: int) -> torch.Tensor:
        proto_cfg = self._get_prototype_guided_selection_cfg()
        normalize_features = bool(proto_cfg.get('normalize_features', True))
        eps = float(proto_cfg.get('eps', 1e-12))
        return self._compute_class_prototypes(model=model, prototype_loader=prototype_loader, num_classes=num_classes, normalize_features=normalize_features, eps=eps)

    def _compute_prototype_guided_outputs(self, weak_features: torch.Tensor, teacher_probs: torch.Tensor, prototypes: torch.Tensor) -> Dict[str, torch.Tensor]:
        proto_cfg = self._get_prototype_guided_selection_cfg()
        normalize_features = bool(proto_cfg.get('normalize_features', True))
        eps = float(proto_cfg.get('eps', 1e-12))
        features = weak_features.float()
        if normalize_features:
            features = self._normalize_embeddings(features, eps=eps)
        similarity_matrix = torch.matmul(features, prototypes.transpose(0, 1))
        classifier_labels = teacher_probs.argmax(dim=-1)
        prototype_similarity, prototype_labels = similarity_matrix.max(dim=-1)
        target_similarity = similarity_matrix.gather(1, classifier_labels.unsqueeze(1)).squeeze(1)
        masked_similarity = similarity_matrix.clone()
        masked_similarity.scatter_(1, classifier_labels.unsqueeze(1), float('-inf'))
        alt_similarity = masked_similarity.max(dim=-1).values
        alt_similarity = torch.where(torch.isfinite(alt_similarity), alt_similarity, target_similarity)
        prototype_margin = target_similarity - alt_similarity
        prototype_agreement_mask = prototype_labels.eq(classifier_labels).to(teacher_probs.dtype)
        return {'prototype_similarity': prototype_similarity.detach(), 'prototype_target_similarity': target_similarity.detach(), 'prototype_alt_similarity': alt_similarity.detach(), 'prototype_margin': prototype_margin.detach(), 'prototype_labels': prototype_labels.detach(), 'prototype_agreement_mask': prototype_agreement_mask.detach()}

    def _build_class_aware_threshold_controller(self, num_classes: int) -> ClassAwareThresholdController:
        cat_cfg = self._get_class_aware_threshold_cfg()
        semi_cfg = self.config.get('semi_supervised', {})
        return ClassAwareThresholdController(num_classes=num_classes, base_threshold=float(semi_cfg.get('confidence_threshold', 0.95)), gamma=float(cat_cfg.get('gamma', 0.5)), tau_min=float(cat_cfg.get('tau_min', 0.8)), tau_max=float(cat_cfg.get('tau_max', 0.99)), ema_momentum=float(cat_cfg.get('ema_momentum', 0.9)), eps=float(cat_cfg.get('eps', 1e-06)), initial_distribution=cat_cfg.get('initial_distribution'))

    def build_generic_loader(self, dataset, batch_size: int, shuffle: bool, indices: Optional[np.ndarray]=None, drop_last: bool=False, seed_offset: int=0) -> DataLoader:
        if not shuffle and (not drop_last):
            batch_size = int(self.config.get('training', {}).get('eval_batch_size', batch_size))
        num_workers = self.config.get('training', {}).get('num_workers', 4)
        pin_memory = self.config.get('training', {}).get('pin_memory', True)
        if self._repro_enabled and bool(self._repro_cfg.get('force_num_workers_zero', False)):
            num_workers = 0
        persistent_workers = bool(num_workers > 0)
        if self._repro_enabled and bool(self._repro_cfg.get('disable_persistent_workers', True)):
            persistent_workers = False
        if indices is not None:
            active_dataset = Subset(dataset, indices.tolist())
        else:
            active_dataset = dataset
        return DataLoader(active_dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers, pin_memory=pin_memory, drop_last=drop_last, persistent_workers=persistent_workers, **self._get_dataloader_worker_kwargs(num_workers), **self._get_dataloader_runtime_kwargs(seed_offset=seed_offset))

    def select_random_indices(self, dataset_size: int, max_samples: Optional[int], seed: int) -> Optional[np.ndarray]:
        if max_samples is None or max_samples >= dataset_size:
            return None
        rng = np.random.default_rng(seed)
        return np.array(sorted(rng.choice(dataset_size, size=max_samples, replace=False).tolist()), dtype=np.int64)

    def _compute_lambda_u(self, epoch: int) -> float:
        semi_cfg = self.config.get('semi_supervised', {})
        lambda_u_max = float(semi_cfg.get('lambda_u', 1.0))
        warmup_epochs = int(semi_cfg.get('warmup_epochs', 10))
        if warmup_epochs <= 1:
            return lambda_u_max
        progress = min(max((epoch - 1) / float(warmup_epochs - 1), 0.0), 1.0)
        return lambda_u_max * progress

    def _compute_steps_per_epoch(self, source_loader: DataLoader, target_labeled_loader: DataLoader, unlabeled_loader: DataLoader) -> int:
        semi_cfg = self.config.get('semi_supervised', {})
        override = semi_cfg.get('steps_per_epoch')
        if override is not None:
            return int(override)
        mode = semi_cfg.get('steps_per_epoch_mode', 'max_target_unlabeled')
        if mode == 'source_dominant':
            return max(len(source_loader), len(target_labeled_loader), len(unlabeled_loader))
        if mode == 'unlabeled_only':
            return len(unlabeled_loader)
        if mode == 'target_only':
            return len(target_labeled_loader)
        return max(len(target_labeled_loader), len(unlabeled_loader))

    def _normalize_stat_values(self, values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=np.float64)
        finite_mask = np.isfinite(values)
        if not finite_mask.any():
            return np.zeros_like(values, dtype=np.float64)
        finite_values = values[finite_mask]
        v_min = float(np.min(finite_values))
        v_max = float(np.max(finite_values))
        if abs(v_max - v_min) < 1e-12:
            return np.zeros_like(values, dtype=np.float64)
        normalized = np.zeros_like(values, dtype=np.float64)
        normalized[finite_mask] = (values[finite_mask] - v_min) / (v_max - v_min)
        return normalized

    @torch.inference_mode()
    def _compute_labeled_stagewise_stats(self, model: Classifier, labeled_loader: DataLoader, num_classes: int) -> Dict:
        was_training = model.training
        model.eval()
        support = np.zeros(num_classes, dtype=np.float64)
        correct = np.zeros(num_classes, dtype=np.float64)
        ce_sum = np.zeros(num_classes, dtype=np.float64)
        margin_sum = np.zeros(num_classes, dtype=np.float64)
        for images, labels in labeled_loader:
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)
            with torch.amp.autocast('cuda', enabled=self.use_amp):
                logits = model(images)
                losses = F.cross_entropy(logits, labels, reduction='none')
            probs = torch.softmax(logits.float(), dim=-1)
            true_probs = probs.gather(1, labels.unsqueeze(1)).squeeze(1)
            other_probs = probs.clone()
            other_probs.scatter_(1, labels.unsqueeze(1), -1.0)
            true_margins = true_probs - other_probs.max(dim=-1).values
            preds = logits.argmax(dim=-1)
            for class_idx in range(num_classes):
                class_mask = labels.eq(class_idx)
                count = int(class_mask.sum().item())
                if count == 0:
                    continue
                support[class_idx] += count
                correct[class_idx] += int((preds[class_mask] == class_idx).sum().item())
                ce_sum[class_idx] += float(losses[class_mask].sum().item())
                margin_sum[class_idx] += float(true_margins[class_mask].sum().item())
        if was_training:
            model.train()
        recall = np.divide(correct, support, out=np.zeros_like(correct), where=support > 0)
        ce_mean = np.divide(ce_sum, support, out=np.zeros_like(ce_sum), where=support > 0)
        true_margin_mean = np.divide(margin_sum, support, out=np.zeros_like(margin_sum), where=support > 0)
        return {'support': support.tolist(), 'recall': recall.tolist(), 'ce_mean': ce_mean.tolist(), 'true_margin_mean': true_margin_mean.tolist()}

    @torch.inference_mode()
    def _compute_unlabeled_stagewise_stats(self, model: Classifier, unlabeled_loader: DataLoader, num_classes: int, max_probe_samples: int) -> Dict:
        was_training = model.training
        model.eval()
        semi_cfg = self.config.get('semi_supervised', {})
        cal_cfg = self._get_calibration_aware_selection_cfg()
        confidence_threshold = float(semi_cfg.get('confidence_threshold', 0.95))
        selection_threshold = float(cal_cfg.get('selection_threshold', confidence_threshold))
        entropy_weight = float(cal_cfg.get('entropy_weight', 1.0))
        margin_weight = float(cal_cfg.get('margin_weight', 1.0))
        normalize_entropy = bool(cal_cfg.get('normalize_entropy', True))
        total = 0
        predicted_count = np.zeros(num_classes, dtype=np.float64)
        accepted_count = np.zeros(num_classes, dtype=np.float64)
        score_sum = np.zeros(num_classes, dtype=np.float64)
        confidence_sum = np.zeros(num_classes, dtype=np.float64)
        entropy_sum = np.zeros(num_classes, dtype=np.float64)
        margin_sum = np.zeros(num_classes, dtype=np.float64)
        for batch in unlabeled_loader:
            weak_images = batch['weak'].to(self.device, non_blocking=True)
            remaining = max_probe_samples - total
            if remaining <= 0:
                break
            if weak_images.shape[0] > remaining:
                weak_images = weak_images[:remaining]
            with torch.amp.autocast('cuda', enabled=self.use_amp):
                logits = model(weak_images)
            probs = torch.softmax(logits.float(), dim=-1)
            max_probs, pseudo_labels = probs.max(dim=-1)
            topk_probs = probs.topk(k=min(2, probs.size(-1)), dim=-1).values
            if probs.size(-1) > 1:
                margins = topk_probs[:, 0] - topk_probs[:, 1]
            else:
                margins = topk_probs[:, 0]
            entropy = -(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=-1)
            if normalize_entropy and probs.size(-1) > 1:
                entropy = entropy / math.log(float(probs.size(-1)))
            scores = max_probs - entropy_weight * entropy + margin_weight * margins
            accepted = max_probs.ge(confidence_threshold) & scores.ge(selection_threshold)
            labels_np = pseudo_labels.detach().cpu().numpy()
            accepted_np = accepted.detach().cpu().numpy()
            score_np = scores.detach().cpu().numpy()
            confidence_np = max_probs.detach().cpu().numpy()
            entropy_np = entropy.detach().cpu().numpy()
            margin_np = margins.detach().cpu().numpy()
            for class_idx in range(num_classes):
                class_mask = labels_np == class_idx
                count = int(np.sum(class_mask))
                if count == 0:
                    continue
                predicted_count[class_idx] += count
                accepted_count[class_idx] += int(np.sum(accepted_np[class_mask]))
                score_sum[class_idx] += float(np.sum(score_np[class_mask]))
                confidence_sum[class_idx] += float(np.sum(confidence_np[class_mask]))
                entropy_sum[class_idx] += float(np.sum(entropy_np[class_mask]))
                margin_sum[class_idx] += float(np.sum(margin_np[class_mask]))
            total += int(weak_images.shape[0])
        if was_training:
            model.train()
        predicted_share = np.divide(predicted_count, max(total, 1))
        accepted_coverage = np.divide(accepted_count, max(total, 1))
        mean_score = np.divide(score_sum, predicted_count, out=np.zeros_like(score_sum), where=predicted_count > 0)
        mean_confidence = np.divide(confidence_sum, predicted_count, out=np.zeros_like(confidence_sum), where=predicted_count > 0)
        mean_entropy = np.divide(entropy_sum, predicted_count, out=np.zeros_like(entropy_sum), where=predicted_count > 0)
        mean_margin = np.divide(margin_sum, predicted_count, out=np.zeros_like(margin_sum), where=predicted_count > 0)
        return {'probe_samples': int(total), 'confidence_threshold': confidence_threshold, 'selection_threshold': selection_threshold, 'entropy_weight': entropy_weight, 'margin_weight': margin_weight, 'predicted_count': predicted_count.tolist(), 'accepted_count': accepted_count.tolist(), 'predicted_share': predicted_share.tolist(), 'accepted_coverage': accepted_coverage.tolist(), 'mean_score': mean_score.tolist(), 'mean_confidence': mean_confidence.tolist(), 'mean_entropy': mean_entropy.tolist(), 'mean_margin': mean_margin.tolist()}

    def _run_stagewise_class_role_diagnosis(self, model: Classifier, target_labeled_loader: DataLoader, unlabeled_loader: DataLoader, class_names: List[str], num_classes: int) -> Dict:
        cfg = self._get_stagewise_class_selection_cfg()
        offline_prior = cfg.get('offline_prior', {})
        hard_prior = offline_prior.get('hard_classes', ['Honeycomb'])
        dominant_prior = offline_prior.get('dominant_classes', ['Dense'])
        cap_prior = offline_prior.get('cap_classes', dominant_prior or ['Dense'])
        supplement_prior = offline_prior.get('supplement_classes', hard_prior or ['Honeycomb'])
        max_probe_samples = int(cfg.get('max_probe_samples', 256))
        dominant_share_trigger = float(cfg.get('dominant_share_trigger', 0.4))
        under_coverage_trigger = float(cfg.get('under_coverage_trigger', 0.05))
        prefer_prior_roles = bool(cfg.get('prefer_offline_prior', True))
        expected_share = np.full(num_classes, 1.0 / max(num_classes, 1), dtype=np.float64)
        labeled_stats = self._compute_labeled_stagewise_stats(model=model, labeled_loader=target_labeled_loader, num_classes=num_classes)
        unlabeled_stats = self._compute_unlabeled_stagewise_stats(model=model, unlabeled_loader=unlabeled_loader, num_classes=num_classes, max_probe_samples=max_probe_samples)
        recall = np.asarray(labeled_stats['recall'], dtype=np.float64)
        ce_mean = np.asarray(labeled_stats['ce_mean'], dtype=np.float64)
        true_margin_mean = np.asarray(labeled_stats['true_margin_mean'], dtype=np.float64)
        accepted_coverage = np.asarray(unlabeled_stats['accepted_coverage'], dtype=np.float64)
        predicted_share = np.asarray(unlabeled_stats['predicted_share'], dtype=np.float64)
        mean_score = np.asarray(unlabeled_stats['mean_score'], dtype=np.float64)
        gap_hardness = np.zeros(num_classes, dtype=np.float64)
        raw_gap_hardness = offline_prior.get('gap_hardness', {})
        for idx, name in enumerate(class_names):
            if isinstance(raw_gap_hardness, dict) and name in raw_gap_hardness:
                gap_hardness[idx] = float(raw_gap_hardness[name])
            elif name in hard_prior:
                gap_hardness[idx] = 1.0
        ce_norm = self._normalize_stat_values(ce_mean)
        margin_norm = self._normalize_stat_values(true_margin_mean)
        supervised_hardness = (1.0 - recall + ce_norm + (1.0 - margin_norm)) / 3.0
        missing_score = np.maximum(0.0, expected_share - accepted_coverage)
        w_gap = float(cfg.get('w_gap', 1.0))
        w_sup = float(cfg.get('w_sup', 1.0))
        w_miss = float(cfg.get('w_miss', 1.0))
        combined_hardness = w_gap * gap_hardness + w_sup * supervised_hardness + w_miss * missing_score
        dominance_score = (self._normalize_stat_values(predicted_share) + self._normalize_stat_values(mean_score)) / 2.0
        data_cap_indices = [idx for idx in range(num_classes) if predicted_share[idx] >= dominant_share_trigger]
        top_hard_idx = int(np.argmax(combined_hardness)) if num_classes > 0 else 0
        data_supplement_indices = [idx for idx in range(num_classes) if accepted_coverage[idx] <= under_coverage_trigger and combined_hardness[idx] >= combined_hardness[top_hard_idx]]
        if top_hard_idx not in data_supplement_indices:
            data_supplement_indices.append(top_hard_idx)
        prior_cap_names = [self._resolve_class_name(name, class_names) for name in cap_prior if name in class_names or isinstance(name, int)]
        prior_supplement_names = [self._resolve_class_name(name, class_names) for name in supplement_prior if name in class_names or isinstance(name, int)]
        data_cap_names = [class_names[idx] for idx in data_cap_indices]
        data_supplement_names = [class_names[idx] for idx in data_supplement_indices]
        if prefer_prior_roles and prior_cap_names:
            applied_cap_name = prior_cap_names[0]
        elif data_cap_names:
            applied_cap_name = max(data_cap_names, key=lambda name: predicted_share[class_names.index(name)])
        else:
            applied_cap_name = prior_cap_names[0] if prior_cap_names else 'Dense'
        if prefer_prior_roles and prior_supplement_names:
            applied_supplement_name = prior_supplement_names[0]
        elif data_supplement_names:
            applied_supplement_name = max(data_supplement_names, key=lambda name: combined_hardness[class_names.index(name)])
        else:
            applied_supplement_name = prior_supplement_names[0] if prior_supplement_names else 'Honeycomb'
        per_class = {}
        for idx, name in enumerate(class_names):
            per_class[name] = {'gap_hardness': float(gap_hardness[idx]), 'supervised_recall': float(recall[idx]), 'supervised_ce': float(ce_mean[idx]), 'supervised_true_margin': float(true_margin_mean[idx]), 'predicted_share': float(predicted_share[idx]), 'accepted_coverage': float(accepted_coverage[idx]), 'mean_score': float(mean_score[idx]), 'missing_score': float(missing_score[idx]), 'combined_hardness': float(combined_hardness[idx]), 'dominance_score': float(dominance_score[idx])}
        report = {'method': 'stagewise_diagnostic_dynamic_class_selection', 'roles_are_frozen_during_ssl': True, 'offline_prior': {'hard_classes': hard_prior, 'dominant_classes': dominant_prior, 'cap_classes': cap_prior, 'supplement_classes': supplement_prior}, 'fast_confirmation': {'max_probe_samples': max_probe_samples, 'dominant_share_trigger': dominant_share_trigger, 'under_coverage_trigger': under_coverage_trigger, 'prefer_offline_prior': prefer_prior_roles, 'labeled_stats': labeled_stats, 'unlabeled_stats': unlabeled_stats}, 'diagnostic_candidates': {'cap_classes': data_cap_names, 'supplement_classes': data_supplement_names}, 'applied_roles': {'cap_class': applied_cap_name, 'supplement_class': applied_supplement_name}, 'per_class': per_class}
        return report

    def _apply_stagewise_class_roles(self, report: Dict) -> None:
        cfg = self._get_stagewise_class_selection_cfg()
        if not bool(cfg.get('apply_to_training', True)):
            return
        roles = report.get('applied_roles', {})
        cap_class = roles.get('cap_class')
        supplement_class = roles.get('supplement_class')
        semi_cfg = self.config.setdefault('semi_supervised', {})
        if cap_class:
            cal_cfg = semi_cfg.setdefault('calibration_aware_selection', {})
            cal_cfg['enabled'] = True
            budget_cfg = cal_cfg.setdefault('budgeted_selection', {})
            budget_cfg['enabled'] = True
            dense_cfg = budget_cfg.setdefault('dense_capped_selection', {})
            dense_cfg['enabled'] = True
            dense_cfg['class_name'] = cap_class
        if supplement_class:
            hard_cfg = semi_cfg.setdefault('hardest_class_targeted_selection', {})
            hard_cfg['enabled'] = True
            hard_cfg['class_name'] = supplement_class

    def _save_stagewise_class_role_report(self, report: Dict) -> None:
        output_path = self.exp_dir / 'stagewise_class_role_report.json'
        with open(output_path, 'w') as f:
            json.dump(report, f, indent=2)
        self.stagewise_class_role_report = report
        self.stagewise_class_role_report_path = str(output_path)

    def _save_fixmatch_epoch_history(self, rows: List[Dict]) -> None:
        if not rows:
            return
        csv_path = self.log_dir / 'fixmatch_epoch_stats.csv'
        json_path = self.log_dir / 'fixmatch_epoch_stats.json'
        fieldnames = list(rows[0].keys())
        with open(csv_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        with open(json_path, 'w') as f:
            json.dump(rows, f, indent=2)

    def _safe_div(self, numerator: float, denominator: float) -> float:
        return 0.0 if denominator == 0 else float(numerator) / float(denominator)

    def _binary_roc_auc(self, scores: List[tuple[float, int]]) -> float:
        positives = sum((label for _, label in scores))
        negatives = len(scores) - positives
        if positives == 0 or negatives == 0:
            return 0.0
        sorted_scores = sorted(scores, key=lambda item: item[0])
        rank_sum_pos = 0.0
        rank = 1
        i = 0
        while i < len(sorted_scores):
            j = i + 1
            while j < len(sorted_scores) and sorted_scores[j][0] == sorted_scores[i][0]:
                j += 1
            avg_rank = (rank + rank + (j - i) - 1) / 2.0
            for k in range(i, j):
                if sorted_scores[k][1] == 1:
                    rank_sum_pos += avg_rank
            rank += j - i
            i = j
        return self._safe_div(rank_sum_pos - positives * (positives + 1) / 2.0, positives * negatives)

    def _binary_average_precision(self, scores: List[tuple[float, int]]) -> float:
        ordered = sorted(scores, key=lambda item: item[0], reverse=True)
        positives = sum((label for _, label in ordered))
        if positives == 0:
            return 0.0
        tp = 0
        precision_sum = 0.0
        for rank, (_, label) in enumerate(ordered, start=1):
            if label == 1:
                tp += 1
                precision_sum += tp / rank
        return precision_sum / positives

    def _compute_binary_defect_metrics(self, y_true: np.ndarray, y_pred: np.ndarray, y_prob: Optional[np.ndarray], class_names: List[str]) -> Dict:
        dense_index = class_names.index('Dense') if 'Dense' in class_names else 3
        defect_indices = [idx for idx in range(len(class_names)) if idx != dense_index]
        true_binary = (y_true != dense_index).astype(np.int64)
        pred_binary = (y_pred != dense_index).astype(np.int64)
        tn = int(np.sum((true_binary == 0) & (pred_binary == 0)))
        fp = int(np.sum((true_binary == 0) & (pred_binary == 1)))
        fn = int(np.sum((true_binary == 1) & (pred_binary == 0)))
        tp = int(np.sum((true_binary == 1) & (pred_binary == 1)))
        total = tn + fp + fn + tp
        defect_precision = self._safe_div(tp, tp + fp)
        defect_recall = self._safe_div(tp, tp + fn)
        defect_f1 = self._safe_div(2.0 * defect_precision * defect_recall, defect_precision + defect_recall)
        nodefect_precision = self._safe_div(tn, tn + fn)
        nodefect_recall = self._safe_div(tn, tn + fp)
        nodefect_f1 = self._safe_div(2.0 * nodefect_precision * nodefect_recall, nodefect_precision + nodefect_recall)
        defect_support = tp + fn
        nodefect_support = tn + fp
        metrics = {'mapping': {'Defect': [class_names[idx] for idx in defect_indices], 'NoDefect': [class_names[dense_index]], 'positive_class': 'Defect'}, 'total_samples': total, 'accuracy': self._safe_div(tp + tn, total), 'balanced_accuracy': (defect_recall + nodefect_recall) / 2.0, 'macro_precision': (defect_precision + nodefect_precision) / 2.0, 'macro_recall': (defect_recall + nodefect_recall) / 2.0, 'macro_f1': (defect_f1 + nodefect_f1) / 2.0, 'weighted_f1': self._safe_div(defect_f1 * defect_support + nodefect_f1 * nodefect_support, total), 'Defect_precision': defect_precision, 'Defect_recall': defect_recall, 'Defect_f1': defect_f1, 'Defect_support': defect_support, 'NoDefect_precision': nodefect_precision, 'NoDefect_recall': nodefect_recall, 'NoDefect_f1': nodefect_f1, 'NoDefect_support': nodefect_support, 'confusion_matrix': {'labels': ['NoDefect', 'Defect'], 'matrix': [[tn, fp], [fn, tp]], 'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp}}
        if y_prob is not None:
            defect_prob = y_prob[:, defect_indices].sum(axis=1)
            scores = [(float(score), int(label)) for score, label in zip(defect_prob, true_binary)]
            metrics['roc_auc'] = self._binary_roc_auc(scores)
            metrics['average_precision'] = self._binary_average_precision(scores)
        return metrics

    def _write_test_predictions(self, output_path: Path, y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray, metadata_rows: List[Dict], class_names: List[str]) -> None:
        meta_columns = ['file_name', 'file_path', 'defect_type', 'boundary_condition', 'grid_row', 'grid_col', 'source_type']
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w', newline='') as f:
            writer = csv.writer(f)
            header = ['true_label', 'pred_label'] + [f'prob_{name}' for name in class_names]
            if metadata_rows:
                header += meta_columns
            writer.writerow(header)
            for i in range(len(y_true)):
                row = [int(y_true[i]), int(y_pred[i])] + [float(value) for value in y_prob[i]]
                if metadata_rows:
                    meta = metadata_rows[i]
                    row += [meta.get(col, '') for col in meta_columns]
                writer.writerow(row)

    def _write_binary_defect_predictions(self, output_path: Path, y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray, metadata_rows: List[Dict], class_names: List[str]) -> None:
        dense_index = class_names.index('Dense') if 'Dense' in class_names else 3
        defect_indices = [idx for idx in range(len(class_names)) if idx != dense_index]
        meta_columns = ['file_name', 'file_path', 'defect_type', 'boundary_condition', 'grid_row', 'grid_col', 'source_type']
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w', newline='') as f:
            writer = csv.writer(f)
            header = ['true_label', 'pred_label', 'true_binary_label', 'pred_binary_label', 'true_binary_name', 'pred_binary_name', 'binary_correct', 'prob_Defect', 'prob_NoDefect']
            if metadata_rows:
                header += meta_columns
            writer.writerow(header)
            for i in range(len(y_true)):
                true_binary = int(y_true[i] != dense_index)
                pred_binary = int(y_pred[i] != dense_index)
                defect_prob = float(y_prob[i, defect_indices].sum())
                row = [int(y_true[i]), int(y_pred[i]), true_binary, pred_binary, 'Defect' if true_binary else 'NoDefect', 'Defect' if pred_binary else 'NoDefect', int(true_binary == pred_binary), defect_prob, float(y_prob[i, dense_index])]
                if metadata_rows:
                    meta = metadata_rows[i]
                    row += [meta.get(col, '') for col in meta_columns]
                writer.writerow(row)

    def _save_test_epoch_summary(self, rows: List[Dict]) -> None:
        if not rows:
            return
        output_root = self.exp_dir / 'test_evaluation_epochs'
        output_root.mkdir(parents=True, exist_ok=True)
        json_path = output_root / 'test_epoch_metrics_summary.json'
        csv_path = output_root / 'test_epoch_metrics_summary.csv'
        with open(json_path, 'w') as f:
            json.dump(rows, f, indent=2)
        fieldnames = list(rows[0].keys())
        with open(csv_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    def _evaluate_test_epoch(self, model: Classifier, test_loader: DataLoader, epoch: int, class_names: List[str]) -> Dict:
        output_dir = self.exp_dir / 'test_evaluation_epochs' / f'epoch_{epoch:03d}'
        output_dir.mkdir(parents=True, exist_ok=True)
        result = self.evaluate(model, test_loader)
        metrics = result['metrics']
        y_true = result['y_true']
        y_pred = result['y_pred']
        y_prob = result['y_prob']
        metadata_rows = result.get('metadata', [])
        with open(output_dir / 'metrics.json', 'w') as f:
            json.dump(metrics, f, indent=2)
        self._write_test_predictions(output_path=output_dir / 'test_predictions.csv', y_true=y_true, y_pred=y_pred, y_prob=y_prob, metadata_rows=metadata_rows, class_names=class_names)
        binary_metrics = self._compute_binary_defect_metrics(y_true=y_true, y_pred=y_pred, y_prob=y_prob, class_names=class_names)
        with open(output_dir / 'binary_defect_metrics.json', 'w') as f:
            json.dump(binary_metrics, f, indent=2)
        self._write_binary_defect_predictions(output_path=output_dir / 'binary_defect_predictions.csv', y_true=y_true, y_pred=y_pred, y_prob=y_prob, metadata_rows=metadata_rows, class_names=class_names)
        row = {'epoch': int(epoch), 'accuracy': float(metrics.get('accuracy', 0.0)), 'macro_precision': float(metrics.get('macro_precision', 0.0)), 'macro_recall': float(metrics.get('macro_recall', 0.0)), 'macro_f1': float(metrics.get('macro_f1', 0.0)), 'weighted_f1': float(metrics.get('weighted_f1', 0.0)), 'binary_accuracy': float(binary_metrics.get('accuracy', 0.0)), 'binary_balanced_accuracy': float(binary_metrics.get('balanced_accuracy', 0.0)), 'binary_macro_precision': float(binary_metrics.get('macro_precision', 0.0)), 'binary_macro_recall': float(binary_metrics.get('macro_recall', 0.0)), 'binary_macro_f1': float(binary_metrics.get('macro_f1', 0.0)), 'binary_weighted_f1': float(binary_metrics.get('weighted_f1', 0.0)), 'defect_precision': float(binary_metrics.get('Defect_precision', 0.0)), 'defect_recall': float(binary_metrics.get('Defect_recall', 0.0)), 'defect_f1': float(binary_metrics.get('Defect_f1', 0.0)), 'nodefect_precision': float(binary_metrics.get('NoDefect_precision', 0.0)), 'nodefect_recall': float(binary_metrics.get('NoDefect_recall', 0.0)), 'nodefect_f1': float(binary_metrics.get('NoDefect_f1', 0.0)), 'binary_tn': int(binary_metrics['confusion_matrix']['tn']), 'binary_fp': int(binary_metrics['confusion_matrix']['fp']), 'binary_fn': int(binary_metrics['confusion_matrix']['fn']), 'binary_tp': int(binary_metrics['confusion_matrix']['tp']), 'metrics_path': str(output_dir / 'metrics.json'), 'binary_metrics_path': str(output_dir / 'binary_defect_metrics.json')}
        logger.info(f"测试集即时评估 epoch={epoch} | Acc={row['accuracy']:.4f} | Macro-F1={row['macro_f1']:.4f} | Binary Macro-F1={row['binary_macro_f1']:.4f} | Defect Recall={row['defect_recall']:.4f}")
        return row

    def fit_fixmatch(self, model: Classifier, source_loader: DataLoader, target_labeled_loader: DataLoader, unlabeled_loader: DataLoader, prototype_loader: Optional[DataLoader], prototype_source_loader: Optional[DataLoader], prototype_target_loader: Optional[DataLoader], val_loader: DataLoader, test_loader: Optional[DataLoader], num_epochs: int) -> None:
        model = model.to(self.device)
        optimizer = self.build_optimizer(model)
        scheduler = self.build_scheduler(optimizer, num_epochs)
        clip_norm = self.config.get('training', {}).get('gradient_clip_norm', 1.0)
        label_smoothing = self.config.get('training', {}).get('label_smoothing', 0.0)
        semi_cfg = self.config.get('semi_supervised', {})
        da_cfg = self._get_distribution_alignment_cfg()
        cat_cfg = self._get_class_aware_threshold_cfg()
        cal_cfg = self._get_calibration_aware_selection_cfg()
        proto_cfg = self._get_prototype_guided_selection_cfg()
        proto_align_cfg = self._get_prototype_alignment_cfg()
        class_names = self.config.get('class_names', ['Delamination', 'Void', 'Honeycomb', 'Dense'])
        num_classes = int(self.config.get('model', {}).get('num_classes', len(class_names)))
        stat_names = [self._sanitize_stat_name(name) for name in class_names]
        self.stagewise_class_role_report = None
        self.stagewise_class_role_report_path = None
        if self._stagewise_class_selection_enabled():
            report = self._run_stagewise_class_role_diagnosis(model=model, target_labeled_loader=target_labeled_loader, unlabeled_loader=unlabeled_loader, class_names=class_names, num_classes=num_classes)
            self._apply_stagewise_class_roles(report)
            self._save_stagewise_class_role_report(report)
            roles = report.get('applied_roles', {})
            logger.info(f"阶段前类别角色确认完成 | cap_class={roles.get('cap_class')} | supplement_class={roles.get('supplement_class')} | report={self.stagewise_class_role_report_path}")
        supervised_loss_fn = ClassificationLoss(label_smoothing=label_smoothing)
        pseudo_loss_fn = PseudoLabelLoss(confidence_threshold=float(semi_cfg.get('confidence_threshold', 0.95)), selection_threshold=self._resolve_selection_threshold(), calibration_aware=self._calibration_aware_selection_enabled(), entropy_weight=float(cal_cfg.get('entropy_weight', 0.0)), margin_weight=float(cal_cfg.get('margin_weight', 0.0)), normalize_entropy=bool(cal_cfg.get('normalize_entropy', True)), prototype_guided_selection=self._prototype_guided_selection_enabled(), prototype_weight=float(proto_cfg.get('prototype_weight', 0.0)), prototype_target_similarity_threshold=proto_cfg.get('target_similarity_threshold'), prototype_margin_threshold=proto_cfg.get('margin_threshold'), require_prototype_agreement=bool(proto_cfg.get('require_prediction_agreement', True)), budgeted_selection=self._budgeted_selection_enabled(), budget_ratio=float(self._get_budgeted_selection_cfg().get('budget_ratio', 1.0)), budget_min_kept=int(self._get_budgeted_selection_cfg().get('min_kept', 1)), dense_capped_selection=self._dense_capped_selection_enabled(), dense_class_index=self._resolve_class_index(self._get_dense_capped_selection_cfg().get('class_name', 'Dense'), class_names) if self._dense_capped_selection_enabled() else None, dense_budget_ratio=float(self._get_dense_capped_selection_cfg().get('dense_budget_ratio', 1.0)), hardest_class_targeted_selection=self._hardest_class_targeted_selection_enabled(), hardest_class_index=self._resolve_class_index(self._get_hardest_class_targeted_selection_cfg().get('class_name', 'Honeycomb'), class_names) if self._hardest_class_targeted_selection_enabled() else None, hardest_confidence_threshold=float(self._get_hardest_class_targeted_selection_cfg().get('confidence_threshold', 0.9)), hardest_margin_threshold=float(self._get_hardest_class_targeted_selection_cfg().get('margin_threshold', 0.2)), hardest_budget_ratio=float(self._get_hardest_class_targeted_selection_cfg().get('budget_ratio', 0.04)))
        prototype_alignment_loss_fn = PrototypeAlignmentLoss(metric=str(proto_align_cfg.get('metric', 'cosine')))
        distribution_alignment = None
        if self._distribution_alignment_enabled():
            distribution_alignment = self._build_distribution_alignment(num_classes=num_classes)
            logger.info(f'启用 Distribution Alignment | target_distribution={distribution_alignment.target_distribution.tolist()} | ema_momentum={distribution_alignment.ema_momentum:.6f}')
        class_aware_controller = None
        if self._class_aware_threshold_enabled():
            class_aware_controller = self._build_class_aware_threshold_controller(num_classes=num_classes)
            logger.info(f'启用 Class-aware Threshold | gamma={class_aware_controller.gamma:.4f} | tau_min={class_aware_controller.tau_min:.4f} | tau_max={class_aware_controller.tau_max:.4f} | ema_momentum={class_aware_controller.ema_momentum:.4f}')
        if self._calibration_aware_selection_enabled():
            logger.info(f"启用 Calibration-aware Selection | entropy_weight={float(cal_cfg.get('entropy_weight', 0.0)):.4f} | margin_weight={float(cal_cfg.get('margin_weight', 0.0)):.4f} | selection_threshold={self._resolve_selection_threshold():.4f} | normalize_entropy={bool(cal_cfg.get('normalize_entropy', True))}")
        if self._prototype_guided_selection_enabled():
            logger.info(f"启用 Prototype-Guided Selection | prototype_weight={float(proto_cfg.get('prototype_weight', 0.0)):.4f} | selection_threshold={self._resolve_selection_threshold():.4f} | target_similarity_threshold={proto_cfg.get('target_similarity_threshold')} | margin_threshold={proto_cfg.get('margin_threshold')} | require_prediction_agreement={bool(proto_cfg.get('require_prediction_agreement', True))} | normalize_features={bool(proto_cfg.get('normalize_features', True))}")
        if self._budgeted_selection_enabled():
            budget_cfg = self._get_budgeted_selection_cfg()
            logger.info(f"启用 Budgeted Pseudo-label Selection | budget_ratio={float(budget_cfg.get('budget_ratio', 1.0)):.4f} | min_kept={int(budget_cfg.get('min_kept', 1))} | apply_after_warmup={bool(budget_cfg.get('apply_after_warmup', True))}")
        if self._dense_capped_selection_enabled():
            dense_cfg = self._get_dense_capped_selection_cfg()
            logger.info(f"启用 Dense-Capped Selection | class_name={dense_cfg.get('class_name', 'Dense')} | dense_budget_ratio={float(dense_cfg.get('dense_budget_ratio', 1.0)):.4f}")
        if self._hardest_class_targeted_selection_enabled():
            hardest_cfg = self._get_hardest_class_targeted_selection_cfg()
            logger.info(f"启用 Hardest-Class Targeted Selection | class_name={hardest_cfg.get('class_name', 'Honeycomb')} | confidence_threshold={float(hardest_cfg.get('confidence_threshold', 0.9)):.4f} | margin_threshold={float(hardest_cfg.get('margin_threshold', 0.2)):.4f} | budget_ratio={float(hardest_cfg.get('budget_ratio', 0.04)):.4f} | start_epoch={int(hardest_cfg.get('start_epoch', 31))} | schedule_stages={(len(hardest_cfg.get('schedule', [])) if isinstance(hardest_cfg.get('schedule', []), list) else 0)}")
        if self._prototype_alignment_enabled():
            logger.info(f"启用 Prototype Alignment | lambda_proto={float(proto_align_cfg.get('lambda_proto', 0.1)):.4f} | metric={str(proto_align_cfg.get('metric', 'cosine'))} | apply_after_warmup={bool(proto_align_cfg.get('apply_after_warmup', False))} | normalize_features={bool(proto_align_cfg.get('normalize_features', True))}")
        early_cfg = self.config.get('training', {}).get('early_stopping', {})
        early_stopping = None
        if early_cfg.get('enabled', True):
            early_stopping = EarlyStopping(patience=int(early_cfg.get('patience', 10)), mode=early_cfg.get('mode', 'max'))
        monitor = early_cfg.get('monitor', 'val_f1')
        lambda_l = float(semi_cfg.get('lambda_l', 1.1))
        history_rows: List[Dict] = []
        if len(source_loader) == 0 or len(target_labeled_loader) == 0 or len(unlabeled_loader) == 0:
            raise ValueError('FixMatch 训练加载器为空，无法开始训练')
        logger.info(f'开始 FixMatch 训练: epochs={num_epochs}')
        logger.info(f'FixMatch loader步数 | source={len(source_loader)} | target_labeled={len(target_labeled_loader)} | unlabeled={len(unlabeled_loader)}')
        checkpoint_selection_start_epoch = self._get_checkpoint_selection_start_epoch()
        extra_checkpoint_epochs = set(self._get_extra_checkpoint_epochs())
        test_eval_epochs = set(self._get_test_eval_epochs())
        test_epoch_rows: List[Dict] = []
        logger.info(f'FixMatch checkpoint 选模窗口 | start_epoch={checkpoint_selection_start_epoch}')
        if extra_checkpoint_epochs:
            logger.info(f'FixMatch 额外保存 checkpoint | epochs={sorted(extra_checkpoint_epochs)}')
        if test_eval_epochs:
            if test_loader is None:
                raise ValueError('training.test_eval_epochs 已设置，但 test_loader 为空')
            logger.info(f'FixMatch 即时测试集评估 | epochs={sorted(test_eval_epochs)} | save_checkpoints=False')
        if early_stopping is not None:
            logger.info(f"FixMatch early stopping 生效窗口 | start_epoch={checkpoint_selection_start_epoch} | patience={int(early_cfg.get('patience', 10))} | monitor={monitor}")
        selected_best_f1_epoch = None
        selected_best_loss_epoch = None
        last_epoch_val_f1 = None
        last_epoch_val_loss = None
        for epoch in range(self.start_epoch, num_epochs + 1):
            model.train()
            lambda_u = self._compute_lambda_u(epoch)
            source_iter = cycle(source_loader)
            target_iter = cycle(target_labeled_loader)
            unlabeled_iter = cycle(unlabeled_loader)
            n_steps = self._compute_steps_per_epoch(source_loader=source_loader, target_labeled_loader=target_labeled_loader, unlabeled_loader=unlabeled_loader)
            total_loss_sum = 0.0
            source_loss_sum = 0.0
            target_loss_sum = 0.0
            unlabeled_loss_sum = 0.0
            prototype_align_loss_sum = 0.0
            pseudo_keep_sum = 0.0
            pseudo_selected_sum = 0.0
            pseudo_total_sum = 0.0
            pseudo_pre_budget_selected_sum = 0.0
            pseudo_budget_cap_sum = 0.0
            pseudo_budget_trimmed_sum = 0.0
            pseudo_dense_budget_cap_sum = 0.0
            pseudo_dense_budget_trimmed_sum = 0.0
            hardest_budget_cap_sum = 0.0
            hardest_candidate_count_sum = 0.0
            hardest_selected_count_sum = 0.0
            hardest_selected_margin_sum = 0.0
            source_target_proto_cosine_sum = 0.0
            pseudo_pre_budget_class_counts = np.zeros(num_classes, dtype=np.float64)
            pseudo_post_budget_class_counts = np.zeros(num_classes, dtype=np.float64)
            pseudo_class_counts = np.zeros(num_classes, dtype=np.float64)
            selection_score_sum = 0.0
            selected_selection_score_sum = 0.0
            pre_budget_selection_score_sum = 0.0
            entropy_sum = 0.0
            selected_entropy_sum = 0.0
            margin_sum = 0.0
            selected_margin_sum = 0.0
            prototype_similarity_sum = 0.0
            prototype_target_similarity_sum = 0.0
            prototype_margin_sum = 0.0
            selected_prototype_similarity_sum = 0.0
            selected_prototype_target_similarity_sum = 0.0
            selected_prototype_margin_sum = 0.0
            prototype_agreement_sum = 0.0
            selected_prototype_agreement_sum = 0.0
            prototype_target_pass_sum = 0.0
            prototype_margin_pass_sum = 0.0
            max_prob_sum = 0.0
            selected_max_prob_sum = 0.0
            supervised_correct = 0
            supervised_total = 0
            apply_da = False
            classwise_thresholds = None
            apply_class_aware_threshold = False
            apply_calibration_aware_selection = False
            apply_prototype_guided_selection = False
            apply_budgeted_selection = False
            apply_hardest_class_targeted_selection = False
            apply_prototype_alignment = False
            prototypes = None
            source_prototypes = None
            target_prototypes = None
            prototype_class_counts = np.zeros(num_classes, dtype=np.float64)
            if class_aware_controller is not None:
                apply_class_aware_threshold = not bool(cat_cfg.get('apply_after_warmup', True)) or lambda_u > 0.0
                if apply_class_aware_threshold:
                    classwise_thresholds = class_aware_controller.get_threshold_tensor(self.device)
            if self._calibration_aware_selection_enabled():
                apply_calibration_aware_selection = not bool(cal_cfg.get('apply_after_warmup', True)) or lambda_u > 0.0
            if self._prototype_guided_selection_enabled():
                apply_prototype_guided_selection = not bool(proto_cfg.get('apply_after_warmup', True)) or lambda_u > 0.0
                if apply_prototype_guided_selection:
                    if prototype_loader is None:
                        raise ValueError('启用 prototype-guided selection 时必须提供 prototype_loader')
                    prototypes = self._compute_target_class_prototypes(model=model, prototype_loader=prototype_loader, num_classes=num_classes)
            if self._budgeted_selection_enabled():
                budget_cfg = self._get_budgeted_selection_cfg()
                apply_budgeted_selection = (apply_calibration_aware_selection or apply_prototype_guided_selection) and (not bool(budget_cfg.get('apply_after_warmup', True)) or lambda_u > 0.0)
            if self._hardest_class_targeted_selection_enabled():
                hardest_cfg = self._resolve_hardest_class_runtime_cfg(epoch)
                apply_hardest_class_targeted_selection = bool(hardest_cfg.get('enabled', True)) and lambda_u > 0.0 and (epoch >= int(hardest_cfg.get('start_epoch', 31)))
            if self._prototype_alignment_enabled():
                apply_prototype_alignment = not bool(proto_align_cfg.get('apply_after_warmup', False)) or lambda_u > 0.0
                if apply_prototype_alignment:
                    if prototype_source_loader is None or prototype_target_loader is None:
                        raise ValueError('启用 prototype alignment 时必须提供 source/target prototype loaders')
                    normalize_features = bool(proto_align_cfg.get('normalize_features', True))
                    eps = float(proto_align_cfg.get('eps', 1e-12))
                    source_prototypes = self._compute_class_prototypes(model=model, prototype_loader=prototype_source_loader, num_classes=num_classes, normalize_features=normalize_features, eps=eps)
                    target_prototypes = self._compute_class_prototypes(model=model, prototype_loader=prototype_target_loader, num_classes=num_classes, normalize_features=normalize_features, eps=eps)
            for _ in range(n_steps):
                source_images, source_labels = next(source_iter)
                target_images, target_labels = next(target_iter)
                unlabeled_batch = next(unlabeled_iter)
                source_images = source_images.to(self.device, non_blocking=True)
                source_labels = source_labels.to(self.device, non_blocking=True)
                target_images = target_images.to(self.device, non_blocking=True)
                target_labels = target_labels.to(self.device, non_blocking=True)
                unlabeled_weak = unlabeled_batch['weak'].to(self.device, non_blocking=True)
                unlabeled_strong = unlabeled_batch['strong'].to(self.device, non_blocking=True)
                optimizer.zero_grad()
                with torch.amp.autocast('cuda', enabled=self.use_amp):
                    source_logits = model(source_images)
                    target_logits = model(target_images)
                    loss_s = supervised_loss_fn(source_logits, source_labels)
                    loss_t = supervised_loss_fn(target_logits, target_labels)
                with torch.no_grad():
                    with torch.amp.autocast('cuda', enabled=self.use_amp):
                        weak_logits, weak_features = model.forward_with_features(unlabeled_weak)
                    weak_probs = torch.softmax(weak_logits.detach(), dim=-1).float()
                    if distribution_alignment is not None:
                        distribution_alignment.update(weak_probs)
                        apply_da = not bool(da_cfg.get('apply_after_warmup', True)) or lambda_u > 0.0
                        teacher_probs = distribution_alignment.align(weak_probs) if apply_da else weak_probs
                    else:
                        teacher_probs = weak_probs
                    prototype_details = None
                    if apply_prototype_guided_selection:
                        prototype_details = self._compute_prototype_guided_outputs(weak_features=weak_features, teacher_probs=teacher_probs, prototypes=prototypes)
                with torch.amp.autocast('cuda', enabled=self.use_amp):
                    strong_logits = model(unlabeled_strong)
                    loss_u, mask, pseudo_labels, pseudo_details = pseudo_loss_fn(teacher_logits=None, student_logits=strong_logits, teacher_probs=teacher_probs, classwise_thresholds=classwise_thresholds, prototype_similarity=None if prototype_details is None else prototype_details['prototype_similarity'], prototype_target_similarity=None if prototype_details is None else prototype_details['prototype_target_similarity'], prototype_margin=None if prototype_details is None else prototype_details['prototype_margin'], prototype_labels=None if prototype_details is None else prototype_details['prototype_labels'], prototype_agreement_mask=None if prototype_details is None else prototype_details['prototype_agreement_mask'], return_details=True, use_calibration_aware_selection=apply_calibration_aware_selection, use_prototype_guided_selection=apply_prototype_guided_selection, use_budgeted_selection=apply_budgeted_selection, use_hardest_class_targeted_selection=apply_hardest_class_targeted_selection, hardest_confidence_threshold_override=hardest_cfg.get('confidence_threshold') if self._hardest_class_targeted_selection_enabled() else None, hardest_margin_threshold_override=hardest_cfg.get('margin_threshold') if self._hardest_class_targeted_selection_enabled() else None, hardest_budget_ratio_override=hardest_cfg.get('budget_ratio') if self._hardest_class_targeted_selection_enabled() else None)
                    loss_proto = torch.tensor(0.0, device=self.device)
                    if apply_prototype_alignment:
                        loss_proto = prototype_alignment_loss_fn(source_prototypes=source_prototypes, target_prototypes=target_prototypes)
                    total_loss = loss_s + lambda_l * loss_t + lambda_u * loss_u + float(proto_align_cfg.get('lambda_proto', 0.1)) * loss_proto
                self.scaler.scale(total_loss).backward()
                self.scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
                self.scaler.step(optimizer)
                self.scaler.update()
                total_loss_sum += float(total_loss.item())
                source_loss_sum += float(loss_s.item())
                target_loss_sum += float(loss_t.item())
                unlabeled_loss_sum += float(loss_u.item())
                prototype_align_loss_sum += float(loss_proto.item())
                pseudo_keep_sum += float(mask.mean().item())
                pseudo_selected_sum += float(mask.sum().item())
                pseudo_total_sum += float(mask.numel())
                selection_scores = pseudo_details['selection_scores']
                entropy = pseudo_details['entropy']
                margin = pseudo_details['margin']
                max_probs = pseudo_details['max_probs']
                prototype_similarity = pseudo_details['prototype_similarity']
                prototype_target_similarity = pseudo_details['prototype_target_similarity']
                prototype_margin = pseudo_details['prototype_margin']
                prototype_agreement_mask = pseudo_details['prototype_agreement_mask']
                prototype_target_pass_mask = pseudo_details['prototype_target_pass_mask']
                prototype_margin_pass_mask = pseudo_details['prototype_margin_pass_mask']
                prototype_labels = pseudo_details['prototype_labels']
                pre_budget_mask = pseudo_details['pre_budget_mask']
                pre_budget_class_counts = pseudo_details['pre_budget_class_counts']
                post_budget_class_counts = pseudo_details['post_budget_class_counts']
                selection_score_sum += float(selection_scores.mean().item())
                entropy_sum += float(entropy.mean().item())
                margin_sum += float(margin.mean().item())
                max_prob_sum += float(max_probs.mean().item())
                prototype_similarity_sum += float(prototype_similarity.mean().item())
                prototype_target_similarity_sum += float(prototype_target_similarity.mean().item())
                prototype_margin_sum += float(prototype_margin.mean().item())
                prototype_agreement_sum += float(prototype_agreement_mask.mean().item())
                prototype_target_pass_sum += float(prototype_target_pass_mask.mean().item())
                prototype_margin_pass_sum += float(prototype_margin_pass_mask.mean().item())
                pre_budget_selected_sum = float(pre_budget_mask.sum().item())
                pseudo_pre_budget_selected_sum += pre_budget_selected_sum
                pseudo_budget_cap_sum += float(pseudo_details['budget_cap'])
                pseudo_budget_trimmed_sum += 1.0 if pseudo_details['budget_trimmed'] else 0.0
                pseudo_dense_budget_cap_sum += float(pseudo_details['dense_budget_cap'])
                pseudo_dense_budget_trimmed_sum += 1.0 if pseudo_details['dense_budget_trimmed'] else 0.0
                hardest_budget_cap_sum += float(pseudo_details['hardest_budget_cap'])
                hardest_candidate_count_sum += float(pseudo_details['hardest_candidate_count'])
                hardest_selected_count_sum += float(pseudo_details['hardest_selected_count'])
                hardest_selected_margin_sum += float(pseudo_details['hardest_selected_margin_mean'])
                if apply_prototype_alignment:
                    source_norm = self._normalize_embeddings(source_prototypes)
                    target_norm = self._normalize_embeddings(target_prototypes)
                    source_target_proto_cosine_sum += float(torch.sum(source_norm * target_norm, dim=-1).mean().item())
                pseudo_pre_budget_class_counts += pre_budget_class_counts.detach().cpu().numpy()
                pseudo_post_budget_class_counts += post_budget_class_counts.detach().cpu().numpy()
                pre_budget_selected_mask = pre_budget_mask > 0.5
                if torch.any(pre_budget_selected_mask):
                    pre_budget_selection_score_sum += float(selection_scores[pre_budget_selected_mask].sum().item())
                selected_mask = mask > 0.5
                if torch.any(selected_mask):
                    batch_counts = torch.bincount(pseudo_labels[selected_mask], minlength=num_classes)
                    pseudo_class_counts += batch_counts.detach().cpu().numpy()
                    selected_selection_score_sum += float(selection_scores[selected_mask].sum().item())
                    selected_entropy_sum += float(entropy[selected_mask].sum().item())
                    selected_margin_sum += float(margin[selected_mask].sum().item())
                    selected_max_prob_sum += float(max_probs[selected_mask].sum().item())
                    selected_prototype_similarity_sum += float(prototype_similarity[selected_mask].sum().item())
                    selected_prototype_target_similarity_sum += float(prototype_target_similarity[selected_mask].sum().item())
                    selected_prototype_margin_sum += float(prototype_margin[selected_mask].sum().item())
                    selected_prototype_agreement_sum += float(prototype_agreement_mask[selected_mask].sum().item())
                    valid_proto_labels = prototype_labels[selected_mask]
                    valid_proto_labels = valid_proto_labels[valid_proto_labels.ge(0)]
                    if valid_proto_labels.numel() > 0:
                        proto_counts = torch.bincount(valid_proto_labels, minlength=num_classes)
                        prototype_class_counts += proto_counts.detach().cpu().numpy()
                source_preds = source_logits.argmax(dim=-1)
                target_preds = target_logits.argmax(dim=-1)
                supervised_correct += int((source_preds == source_labels).sum().item())
                supervised_correct += int((target_preds == target_labels).sum().item())
                supervised_total += int(source_labels.numel() + target_labels.numel())
            val_result = self.evaluate(model, val_loader)
            val_loss = float(val_result['loss'])
            val_metrics = val_result['metrics']
            val_acc = float(val_metrics['accuracy'])
            val_f1 = float(val_metrics['macro_f1'])
            last_epoch_val_f1 = val_f1
            last_epoch_val_loss = val_loss
            current_lr = optimizer.param_groups[0]['lr']
            scheduler.step()
            train_loss = total_loss_sum / max(n_steps, 1)
            supervised_acc = supervised_correct / max(supervised_total, 1)
            row = {'epoch': epoch, 'lambda_u': lambda_u, 'train_loss': train_loss, 'supervised_acc': supervised_acc, 'source_loss': source_loss_sum / max(n_steps, 1), 'target_labeled_loss': target_loss_sum / max(n_steps, 1), 'unlabeled_loss': unlabeled_loss_sum / max(n_steps, 1), 'prototype_align_loss': prototype_align_loss_sum / max(n_steps, 1), 'pseudo_keep_rate': pseudo_keep_sum / max(n_steps, 1), 'pseudo_selected': pseudo_selected_sum / max(n_steps, 1), 'pseudo_total': pseudo_total_sum / max(n_steps, 1), 'pseudo_pre_budget_selected': pseudo_pre_budget_selected_sum / max(n_steps, 1), 'pseudo_post_budget_selected': pseudo_selected_sum / max(n_steps, 1), 'pseudo_budget_keep_rate': pseudo_selected_sum / max(pseudo_pre_budget_selected_sum, 1.0) if pseudo_pre_budget_selected_sum > 0 else 0.0, 'pseudo_budget_ratio': float(self._get_budgeted_selection_cfg().get('budget_ratio', 1.0)) if self._budgeted_selection_enabled() else 0.0, 'pseudo_budget_cap': pseudo_budget_cap_sum / max(n_steps, 1), 'pseudo_budget_trimmed_rate': pseudo_budget_trimmed_sum / max(n_steps, 1), 'pseudo_dense_budget_cap': pseudo_dense_budget_cap_sum / max(n_steps, 1), 'pseudo_dense_budget_trimmed_rate': pseudo_dense_budget_trimmed_sum / max(n_steps, 1), 'pseudo_dense_budget_ratio': float(self._get_dense_capped_selection_cfg().get('dense_budget_ratio', 1.0)) if self._dense_capped_selection_enabled() else 1.0, 'hardest_budget_cap': hardest_budget_cap_sum / max(n_steps, 1), 'hardest_candidate_count': hardest_candidate_count_sum / max(n_steps, 1), 'hardest_selected_count': hardest_selected_count_sum / max(n_steps, 1), 'hardest_selected_margin_mean': hardest_selected_margin_sum / max(n_steps, 1), 'hardest_runtime_confidence_threshold': float(hardest_cfg.get('confidence_threshold', 0.9)) if self._hardest_class_targeted_selection_enabled() else 0.0, 'hardest_runtime_margin_threshold': float(hardest_cfg.get('margin_threshold', 0.2)) if self._hardest_class_targeted_selection_enabled() else 0.0, 'hardest_runtime_budget_ratio': float(hardest_cfg.get('budget_ratio', 0.04)) if self._hardest_class_targeted_selection_enabled() else 0.0, 'source_target_proto_cosine': source_target_proto_cosine_sum / max(n_steps, 1), 'pseudo_mean_max_prob': max_prob_sum / max(n_steps, 1), 'pseudo_mean_entropy': entropy_sum / max(n_steps, 1), 'pseudo_mean_margin': margin_sum / max(n_steps, 1), 'pseudo_mean_proto_similarity': prototype_similarity_sum / max(n_steps, 1), 'pseudo_mean_proto_target_similarity': prototype_target_similarity_sum / max(n_steps, 1), 'pseudo_mean_proto_margin': prototype_margin_sum / max(n_steps, 1), 'prototype_agreement_rate': prototype_agreement_sum / max(n_steps, 1), 'prototype_veto_pass_rate': prototype_target_pass_sum / max(n_steps, 1), 'prototype_margin_pass_rate': prototype_margin_pass_sum / max(n_steps, 1), 'pseudo_mean_selection_score': selection_score_sum / max(n_steps, 1), 'pseudo_pre_budget_mean_selection_score': pre_budget_selection_score_sum / max(pseudo_pre_budget_selected_sum, 1.0) if pseudo_pre_budget_selected_sum > 0 else 0.0, 'pseudo_post_budget_mean_selection_score': selected_selection_score_sum / max(pseudo_selected_sum, 1.0) if pseudo_selected_sum > 0 else 0.0, 'pseudo_selected_mean_max_prob': selected_max_prob_sum / max(pseudo_selected_sum, 1.0) if pseudo_selected_sum > 0 else 0.0, 'pseudo_selected_mean_entropy': selected_entropy_sum / max(pseudo_selected_sum, 1.0) if pseudo_selected_sum > 0 else 0.0, 'pseudo_selected_mean_margin': selected_margin_sum / max(pseudo_selected_sum, 1.0) if pseudo_selected_sum > 0 else 0.0, 'pseudo_selected_mean_proto_similarity': selected_prototype_similarity_sum / max(pseudo_selected_sum, 1.0) if pseudo_selected_sum > 0 else 0.0, 'pseudo_selected_mean_proto_target_similarity': selected_prototype_target_similarity_sum / max(pseudo_selected_sum, 1.0) if pseudo_selected_sum > 0 else 0.0, 'pseudo_selected_mean_proto_margin': selected_prototype_margin_sum / max(pseudo_selected_sum, 1.0) if pseudo_selected_sum > 0 else 0.0, 'pseudo_selected_prototype_agreement_rate': selected_prototype_agreement_sum / max(pseudo_selected_sum, 1.0) if pseudo_selected_sum > 0 else 0.0, 'pseudo_selected_mean_selection_score': selected_selection_score_sum / max(pseudo_selected_sum, 1.0) if pseudo_selected_sum > 0 else 0.0, 'pseudo_selected_mean_score_proto': selected_selection_score_sum / max(pseudo_selected_sum, 1.0) if pseudo_selected_sum > 0 else 0.0, 'checkpoint_selection_eligible': int(epoch >= checkpoint_selection_start_epoch)}
            for idx, stat_name in enumerate(stat_names):
                row[f'pseudo_pre_count_{stat_name}'] = int(pseudo_pre_budget_class_counts[idx])
                row[f'pseudo_post_count_{stat_name}'] = int(pseudo_post_budget_class_counts[idx])
                row[f'pseudo_count_{stat_name}'] = int(pseudo_class_counts[idx])
                row[f'prototype_count_{stat_name}'] = int(prototype_class_counts[idx])
            if distribution_alignment is not None:
                da_state = distribution_alignment.get_state()
                row['da_applied'] = int(apply_da)
                for idx, stat_name in enumerate(stat_names):
                    row[f'da_running_{stat_name}'] = float(da_state['running_model_distribution'][idx])
                    row[f'da_target_{stat_name}'] = float(da_state['target_distribution'][idx])
            if class_aware_controller is not None:
                controller_state = class_aware_controller.get_state()
                row['class_aware_applied'] = int(apply_class_aware_threshold)
                for idx, stat_name in enumerate(stat_names):
                    row[f'cat_share_{stat_name}'] = float(controller_state['class_distribution'][idx])
                    row[f'cat_tau_{stat_name}'] = float(controller_state['class_thresholds'][idx])
            if self._calibration_aware_selection_enabled():
                row['calibration_aware_applied'] = int(apply_calibration_aware_selection)
            row['prototype_guided_applied'] = int(apply_prototype_guided_selection)
            row['prototype_alignment_applied'] = int(apply_prototype_alignment)
            row['pseudo_budget_applied'] = int(apply_budgeted_selection)
            row['pseudo_dense_capped_applied'] = int(apply_budgeted_selection and self._dense_capped_selection_enabled())
            row['hardest_class_targeted_applied'] = int(apply_hardest_class_targeted_selection)
            row['hardest_runtime_start_epoch'] = int(hardest_cfg.get('start_epoch', 31)) if self._hardest_class_targeted_selection_enabled() else 0
            history_rows.append(row)
            if class_aware_controller is not None:
                class_aware_controller.update(pseudo_class_counts)
            self.training_logger.log_epoch(epoch=epoch, lr=current_lr, train_loss=train_loss, train_acc=supervised_acc, val_loss=val_loss, val_acc=val_acc, val_f1=val_f1)
            if epoch >= checkpoint_selection_start_epoch and val_f1 > self.best_val_f1:
                self.best_val_f1 = val_f1
                selected_best_f1_epoch = epoch
                self.save_checkpoint(model, optimizer, scheduler, epoch, val_loss, val_f1, val_metrics, 'best_f1', 0)
            if epoch >= checkpoint_selection_start_epoch and val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                selected_best_loss_epoch = epoch
                self.save_checkpoint(model, optimizer, scheduler, epoch, val_loss, val_f1, val_metrics, 'best_loss', 0)
            save_freq = self.config.get('logging', {}).get('save_freq', 5)
            if epoch % save_freq == 0 or epoch == num_epochs:
                self.save_checkpoint(model, optimizer, scheduler, epoch, val_loss, val_f1, val_metrics, 'last', 0)
            if epoch in extra_checkpoint_epochs:
                self.save_checkpoint(model, optimizer, scheduler, epoch, val_loss, val_f1, val_metrics, f'epoch_{epoch:03d}', 0)
            if epoch in test_eval_epochs:
                test_row = self._evaluate_test_epoch(model=model, test_loader=test_loader, epoch=epoch, class_names=class_names)
                test_epoch_rows.append(test_row)
                self._save_test_epoch_summary(test_epoch_rows)
            if early_stopping is not None and epoch >= checkpoint_selection_start_epoch:
                monitor_value = val_f1 if monitor == 'val_f1' else val_loss
                if early_stopping.step(monitor_value):
                    logger.info(f'FixMatch 早停触发于 epoch {epoch}')
                    break
        self.training_logger.save_json()
        self.training_logger.plot_learning_curves()
        self._save_fixmatch_epoch_history(history_rows)
        if selected_best_f1_epoch is None and last_epoch_val_f1 is not None:
            self.best_val_f1 = float(last_epoch_val_f1)
        if selected_best_loss_epoch is None and last_epoch_val_loss is not None:
            self.best_val_loss = float(last_epoch_val_loss)
        self.selected_best_f1_epoch = selected_best_f1_epoch
        self.selected_best_loss_epoch = selected_best_loss_epoch
        self.checkpoint_selection_start_epoch = checkpoint_selection_start_epoch
        logger.info(f'FixMatch 训练完成，最佳 Val F1: {self.best_val_f1:.4f}')

    def save_split_manifest(self, dataset: IEDefectDataset, labels: np.ndarray, train_indices: np.ndarray, val_indices: np.ndarray, split_seed: int, shot_seed: int, n_labeled_per_class: int, unlabeled_dataset: FixMatchUnlabeledDataset) -> None:
        manifest = {'backbone': self.config.get('model', {}).get('backbone', 'resnet50'), 'split_seed': int(split_seed), 'shot_seed': int(shot_seed), 'n_labeled_per_class': int(n_labeled_per_class), 'val_samples_per_class': int(self.config.get('data', {}).get('val_samples_per_class', 6)), 'train_summary': self._summarize_split(labels, train_indices), 'val_summary': self._summarize_split(labels, val_indices), 'train_records': self._build_manifest_records(dataset, train_indices), 'val_records': self._build_manifest_records(dataset, val_indices), 'unlabeled_count': int(len(unlabeled_dataset)), 'unlabeled_files': [str(path) for path in unlabeled_dataset.files]}
        with open(self.exp_dir / 'split_manifest.json', 'w') as f:
            json.dump(manifest, f, indent=2)

    def save_summary(self, train_indices: np.ndarray, val_indices: np.ndarray, unlabeled_count: int, test_metrics: Dict, n_labeled_per_class: int, split_seed: int, shot_seed: int) -> None:
        semi_cfg = self.config.get('semi_supervised', {})
        summary = {'setup': {'backbone': self.config.get('model', {}).get('backbone', 'resnet50'), 'n_labeled_per_class': int(n_labeled_per_class), 'split_seed': int(split_seed), 'shot_seed': int(shot_seed), 'train_samples': int(len(train_indices)), 'val_samples': int(len(val_indices)), 'unlabeled_samples': int(unlabeled_count)}, 'fixmatch': {'lambda_l': float(semi_cfg.get('lambda_l', 1.1)), 'lambda_u': float(semi_cfg.get('lambda_u', 1.0)), 'warmup_epochs': int(semi_cfg.get('warmup_epochs', 10)), 'confidence_threshold': float(semi_cfg.get('confidence_threshold', 0.95)), 'checkpoint_selection': self._get_checkpoint_selection_cfg(), 'test_eval_epochs': self._get_test_eval_epochs()}, 'val_summary': {'best_val_f1': float(self.best_val_f1), 'best_val_loss': float(self.best_val_loss), 'selected_best_f1_epoch': self.selected_best_f1_epoch, 'selected_best_loss_epoch': self.selected_best_loss_epoch}, 'test_summary': {key: float(value) for key, value in test_metrics.items() if key not in {'boundary_metrics_path', 'final_eval_checkpoint'}}}
        if self._distribution_alignment_enabled():
            summary['fixmatch']['distribution_alignment'] = self._get_distribution_alignment_cfg()
        if self._class_aware_threshold_enabled():
            summary['fixmatch']['class_aware_threshold'] = self._get_class_aware_threshold_cfg()
        if self._calibration_aware_selection_enabled():
            summary['fixmatch']['calibration_aware_selection'] = self._get_calibration_aware_selection_cfg()
        if self._prototype_guided_selection_enabled():
            summary['fixmatch']['prototype_guided_selection'] = self._get_prototype_guided_selection_cfg()
        if self._budgeted_selection_enabled():
            summary['fixmatch']['budgeted_selection'] = self._get_budgeted_selection_cfg()
        if self._hardest_class_targeted_selection_enabled():
            summary['fixmatch']['hardest_class_targeted_selection'] = self._get_hardest_class_targeted_selection_cfg()
        if self._prototype_alignment_enabled():
            summary['fixmatch']['prototype_alignment'] = self._get_prototype_alignment_cfg()
        if self._stagewise_class_selection_enabled():
            summary['fixmatch']['stagewise_class_selection'] = self._get_stagewise_class_selection_cfg()
            if getattr(self, 'stagewise_class_role_report', None) is not None:
                summary['fixmatch']['stagewise_class_role_report'] = self.stagewise_class_role_report
                summary['fixmatch']['stagewise_class_role_report_path'] = self.stagewise_class_role_report_path
        if 'boundary_metrics_path' in test_metrics:
            summary['test_summary']['boundary_metrics_path'] = test_metrics['boundary_metrics_path']
        if 'final_eval_checkpoint' in test_metrics:
            summary['test_summary']['final_eval_checkpoint'] = test_metrics['final_eval_checkpoint']
        with open(self.exp_dir / 'summary.json', 'w') as f:
            json.dump(summary, f, indent=2)

    def run(self, data_root: str, num_epochs: int=40, backbone: str='resnet50', n_labeled_per_class: int=10, val_samples_per_class: int=6, split_seed: int=42, seed: int=42, init_checkpoint: Optional[str]=None, max_test_samples_per_class: Optional[int]=None, max_source_samples_per_class: Optional[int]=None, max_unlabeled_samples: Optional[int]=None) -> Dict:
        if backbone not in BACKBONE_NAMES:
            raise ValueError(f'未知骨干网络: {backbone}')
        self.configure_reproducibility(seed)
        logger.info(f'FixMatch 启动 | backbone={backbone} | seed={seed} | K={n_labeled_per_class} | split_seed={split_seed}')
        logger.info(f'图像处理参数: {self._get_processor_kwargs()}')
        init_checkpoint = self.validate_init_checkpoint(init_checkpoint or self.config.get('model', {}).get('init_checkpoint'))
        source_dataset = self.build_source_train_dataset(data_root)
        train_dataset = self.build_target_labeled_train_dataset(data_root)
        unlabeled_dataset = self.build_unlabeled_train_dataset(data_root)
        val_dataset = self.build_real_labeled_dataset(data_root, augment=False)
        test_dataset = self.build_real_test_dataset(data_root)
        labels = self.collect_labels(val_dataset)
        val_indices, pool_indices = self.split_validation_pool(labels=labels, val_samples_per_class=val_samples_per_class, split_seed=split_seed)
        train_indices = self.select_k_shot_indices(labels=labels, pool_indices=pool_indices, n_labeled_per_class=n_labeled_per_class, seed=seed)
        source_labels = self.collect_labels(source_dataset)
        source_indices = self.select_balanced_indices(source_labels, max_source_samples_per_class, seed)
        unlabeled_indices = self.select_random_indices(len(unlabeled_dataset), max_unlabeled_samples, seed)
        test_labels = self.collect_labels(test_dataset)
        base_test_indices = self.select_balanced_indices(test_labels, max_test_samples_per_class, seed)
        if len(base_test_indices) == len(test_dataset):
            base_test_indices = None
        cache_files = [val_dataset.files[i] for i in sorted(set(train_indices.tolist() + val_indices.tolist()))]
        if base_test_indices is None:
            test_cache_files = list(test_dataset.files)
        else:
            test_cache_files = [test_dataset.files[i] for i in base_test_indices.tolist()]
        self.prepare_image_cache(data_root, cache_files, description='fixmatch_train_val_active_set')
        self.prepare_image_cache(data_root, test_cache_files, description='real_test_eval_set')
        self.save_split_manifest(dataset=val_dataset, labels=labels, train_indices=train_indices, val_indices=val_indices, split_seed=split_seed, shot_seed=seed, n_labeled_per_class=n_labeled_per_class, unlabeled_dataset=unlabeled_dataset)
        training_cfg = self.config.get('training', {})
        source_loader = self.build_generic_loader(source_dataset, batch_size=int(training_cfg.get('batch_size_source', 16)), shuffle=True, indices=source_indices, drop_last=False, seed_offset=101)
        target_labeled_loader = self.build_generic_loader(train_dataset, batch_size=int(training_cfg.get('batch_size_labeled', 8)), shuffle=True, indices=train_indices, drop_last=False, seed_offset=202)
        unlabeled_loader = self.build_generic_loader(unlabeled_dataset, batch_size=int(training_cfg.get('batch_size_unlabeled', 24)), shuffle=True, indices=unlabeled_indices, drop_last=False, seed_offset=303)
        prototype_loader = None
        if self._prototype_guided_selection_enabled():
            prototype_loader = self.build_loader(val_dataset, train_indices, shuffle=False, drop_last=False, seed_offset=304)
        prototype_source_loader = None
        prototype_target_loader = None
        if self._prototype_alignment_enabled():
            proto_align_cfg = self._get_prototype_alignment_cfg()
            source_proto_max_per_class = proto_align_cfg.get('source_max_samples_per_class')
            source_proto_indices = self.select_balanced_indices(source_labels, source_proto_max_per_class, seed + 1000)
            prototype_source_loader = self.build_generic_loader(source_dataset, batch_size=int(proto_align_cfg.get('batch_size_source_proto', training_cfg.get('batch_size_source', 16))), shuffle=False, indices=source_proto_indices, drop_last=False, seed_offset=305)
            prototype_target_loader = self.build_generic_loader(train_dataset, batch_size=int(proto_align_cfg.get('batch_size_target_proto', training_cfg.get('batch_size_labeled', 8))), shuffle=False, indices=train_indices, drop_last=False, seed_offset=306)
        val_loader = self.build_loader(val_dataset, val_indices, shuffle=False, drop_last=False, seed_offset=404)
        test_loader = self.build_test_loader(test_dataset, indices=base_test_indices, seed_offset=505)
        model = Classifier(backbone_name=backbone, num_classes=self.config.get('model', {}).get('num_classes', 4), pretrained=False if init_checkpoint is not None else self.config.get('model', {}).get('pretrained', True))
        self.load_init_checkpoint(model, init_checkpoint)
        n_params = sum((p.numel() for p in model.parameters())) / 1000000.0
        logger.info(f'模型参数量: {n_params:.1f}M')
        self.fit_fixmatch(model=model, source_loader=source_loader, target_labeled_loader=target_labeled_loader, unlabeled_loader=unlabeled_loader, prototype_loader=prototype_loader, prototype_source_loader=prototype_source_loader, prototype_target_loader=prototype_target_loader, val_loader=val_loader, test_loader=test_loader, num_epochs=num_epochs)
        best_ckpt = self.ckpt_dir / 'best_f1.pth'
        final_eval_ckpt = best_ckpt if best_ckpt.exists() else self.ckpt_dir / 'last.pth'
        if not final_eval_ckpt.exists():
            raise FileNotFoundError(f'未找到可用于最终评估的 checkpoint: {final_eval_ckpt}')
        if final_eval_ckpt.name != 'best_f1.pth':
            logger.warning(f'best_f1.pth 不存在，将回退到 last.pth 进行最终评估 | start_epoch={self._get_checkpoint_selection_start_epoch()}')
        test_metrics = self.run_final_evaluation(model=model, test_loader=test_loader, ckpt_path=str(final_eval_ckpt), class_names=self.config.get('class_names'))
        test_metrics['final_eval_checkpoint'] = str(final_eval_ckpt)
        self.save_summary(train_indices=train_indices, val_indices=val_indices, unlabeled_count=len(unlabeled_dataset) if unlabeled_indices is None else len(unlabeled_indices), test_metrics=test_metrics, n_labeled_per_class=n_labeled_per_class, split_seed=split_seed, shot_seed=seed)
        logger.info(f'FixMatch 完成，结果已保存到: {self.exp_dir}')
        return {'train_indices': train_indices, 'val_indices': val_indices, 'source_indices': source_indices, 'unlabeled_indices': unlabeled_indices, 'test_metrics': test_metrics}
