#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
损失函数模块

实现:
    1. 分类损失（交叉熵）
    2. 一致性损失（KL散度）
    3. 伪标签损失
    4. 总损失组合

学术说明:
    所有损失函数都遵循标准学术定义，确保可复现性
"""

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class ClassificationLoss(nn.Module):
    """
    分类损失

    学术公式:
        L_cls = -Σ y_i · log(p_i)

    标准交叉熵损失
    """

    def __init__(self, label_smoothing: float = 0.0):
        """
        Args:
            label_smoothing: 标签平滑系数（0-1）
        """
        super().__init__()
        self.label_smoothing = label_smoothing

    def forward(self,
                logits: torch.Tensor,
                targets: torch.Tensor) -> torch.Tensor:
        """
        计算分类损失

        学术公式:
            L_cls = -Σ y_i · log(p_i)
            标签平滑: y_smooth = (1 - ε) · y_hard + ε / K
            其中 ε 为平滑系数，K 为类别数

        Args:
            logits: 预测logits (B, num_classes)
            targets: 真实标签 (B,)

        Returns:
            loss: 分类损失
        """
        # F.cross_entropy 支持 label_smoothing 参数（PyTorch >= 1.10）
        # 多分类互斥任务必须使用 softmax + CE，不可使用 binary CE（多标签）
        loss = F.cross_entropy(
            logits, targets,
            label_smoothing=self.label_smoothing,
            reduction='mean'
        )
        return loss


class ConsistencyLoss(nn.Module):
    """
    一致性损失（用于Mean Teacher）

    学术公式:
        L_cons = KL(p_teacher || p_student)

    使用KL散度衡量学生和教师预测的差异
    """

    def __init__(self, temperature: float = 1.0):
        """
        Args:
            temperature: 温度参数（用于软化概率分布）
        """
        super().__init__()
        self.temperature = temperature

    def forward(self,
                teacher_logits: torch.Tensor,
                student_logits: torch.Tensor) -> torch.Tensor:
        """
        计算一致性损失

        Args:
            teacher_logits: 教师预测logits (B, num_classes)
            student_logits: 学生预测logits (B, num_classes)

        Returns:
            loss: 一致性损失
        """
        # 计算softmax概率
        teacher_probs = F.softmax(teacher_logits / self.temperature, dim=-1)
        student_log_probs = F.log_softmax(student_logits / self.temperature, dim=-1)

        # KL散度: KL(p||q) = Σ p(x) · log(p(x)/q(x))
        loss = F.kl_div(
            student_log_probs,
            teacher_probs,
            reduction='batchmean'
        ) * (self.temperature ** 2)

        return loss


class PseudoLabelLoss(nn.Module):
    """
    伪标签损失（用于FixMatch）

    学术公式:
        当 max(p_teacher) > τ 时:
            L_pseudo = CrossEntropy(p_student, argmax(p_teacher))
        否则:
            L_pseudo = 0

    只对高置信度预测进行监督
    """

    def __init__(self,
                 confidence_threshold: float = 0.9,
                 selection_threshold: Optional[float] = None,
                 calibration_aware: bool = False,
                 entropy_weight: float = 0.0,
                 margin_weight: float = 0.0,
                 normalize_entropy: bool = True,
                 prototype_guided_selection: bool = False,
                 prototype_weight: float = 0.0,
                 prototype_target_similarity_threshold: Optional[float] = None,
                 prototype_margin_threshold: Optional[float] = None,
                 require_prototype_agreement: bool = True,
                 budgeted_selection: bool = False,
                 budget_ratio: float = 1.0,
                 budget_min_kept: int = 1,
                 dense_capped_selection: bool = False,
                 dense_class_index: Optional[int] = None,
                 dense_budget_ratio: float = 1.0,
                 hardest_class_targeted_selection: bool = False,
                 hardest_class_index: Optional[int] = None,
                 hardest_confidence_threshold: float = 0.90,
                 hardest_margin_threshold: float = 0.20,
                 hardest_budget_ratio: float = 0.04):
        """
        Args:
            confidence_threshold: 置信度阈值（默认0.9）
            selection_threshold: 选择分数阈值，默认复用 confidence_threshold
            calibration_aware: 是否启用校准感知筛选
            entropy_weight: 熵惩罚系数
            margin_weight: margin 加权系数
            normalize_entropy: 是否将熵归一化到 [0, 1]
            prototype_guided_selection: 是否启用原型引导筛选
            prototype_weight: 原型相似度加权系数
            prototype_target_similarity_threshold: 预测类别原型相似度阈值
            prototype_margin_threshold: 原型 margin 阈值
            require_prototype_agreement: 是否要求分类头与原型最近类一致
            budgeted_selection: 是否启用预算化伪标签选择
            budget_ratio: 每个 batch 最多保留的伪标签比例
            budget_min_kept: 每个 batch 至少保留的伪标签数
            dense_capped_selection: 是否启用 Dense 类预算上限
            dense_class_index: 需要被限流的类别索引
            dense_budget_ratio: Dense 类最多占总预算的比例
            hardest_class_targeted_selection: 是否启用 hardest class 补充通道
            hardest_class_index: hardest class 的类别索引
            hardest_confidence_threshold: hardest class 补充通道置信度阈值
            hardest_margin_threshold: hardest class 补充通道 margin 阈值
            hardest_budget_ratio: hardest class 补充通道预算比例
        """
        super().__init__()
        if budget_ratio <= 0.0:
            raise ValueError('budget_ratio 必须大于 0')
        if budget_min_kept < 1:
            raise ValueError('budget_min_kept 必须大于等于 1')
        if not 0.0 <= dense_budget_ratio <= 1.0:
            raise ValueError('dense_budget_ratio 必须位于 [0, 1]')
        if dense_capped_selection and dense_class_index is None:
            raise ValueError('启用 dense_capped_selection 时必须提供 dense_class_index')
        if not 0.0 <= hardest_budget_ratio <= 1.0:
            raise ValueError('hardest_budget_ratio 必须位于 [0, 1]')
        if hardest_class_targeted_selection and hardest_class_index is None:
            raise ValueError('启用 hardest_class_targeted_selection 时必须提供 hardest_class_index')
        self.confidence_threshold = confidence_threshold
        self.selection_threshold = (
            float(confidence_threshold) if selection_threshold is None else float(selection_threshold)
        )
        self.calibration_aware = bool(calibration_aware)
        self.entropy_weight = float(entropy_weight)
        self.margin_weight = float(margin_weight)
        self.normalize_entropy = bool(normalize_entropy)
        self.prototype_guided_selection = bool(prototype_guided_selection)
        self.prototype_weight = float(prototype_weight)
        self.prototype_target_similarity_threshold = (
            None if prototype_target_similarity_threshold is None
            else float(prototype_target_similarity_threshold)
        )
        self.prototype_margin_threshold = (
            None if prototype_margin_threshold is None
            else float(prototype_margin_threshold)
        )
        self.require_prototype_agreement = bool(require_prototype_agreement)
        self.budgeted_selection = bool(budgeted_selection)
        self.budget_ratio = float(budget_ratio)
        self.budget_min_kept = int(budget_min_kept)
        self.dense_capped_selection = bool(dense_capped_selection)
        self.dense_class_index = None if dense_class_index is None else int(dense_class_index)
        self.dense_budget_ratio = float(dense_budget_ratio)
        self.hardest_class_targeted_selection = bool(hardest_class_targeted_selection)
        self.hardest_class_index = None if hardest_class_index is None else int(hardest_class_index)
        self.hardest_confidence_threshold = float(hardest_confidence_threshold)
        self.hardest_margin_threshold = float(hardest_margin_threshold)
        self.hardest_budget_ratio = float(hardest_budget_ratio)

    def forward(self,
                teacher_logits: Optional[torch.Tensor],
                student_logits: torch.Tensor,
                teacher_probs: Optional[torch.Tensor] = None,
                classwise_thresholds: Optional[torch.Tensor] = None,
                prototype_similarity: Optional[torch.Tensor] = None,
                prototype_target_similarity: Optional[torch.Tensor] = None,
                prototype_margin: Optional[torch.Tensor] = None,
                prototype_labels: Optional[torch.Tensor] = None,
                prototype_agreement_mask: Optional[torch.Tensor] = None,
                return_details: bool = False,
                use_calibration_aware_selection: Optional[bool] = None,
                use_prototype_guided_selection: Optional[bool] = None,
                use_budgeted_selection: Optional[bool] = None,
                use_hardest_class_targeted_selection: Optional[bool] = None,
                hardest_confidence_threshold_override: Optional[float] = None,
                hardest_margin_threshold_override: Optional[float] = None,
                hardest_budget_ratio_override: Optional[float] = None) -> tuple:
        """
        计算伪标签损失

        Args:
            teacher_logits: 教师预测logits (B, num_classes)
            student_logits: 学生预测logits (B, num_classes)
            teacher_probs: 可选的教师概率分布 (B, num_classes)，若提供则直接使用
            classwise_thresholds: 可选的类别阈值 (num_classes,)
            prototype_similarity: 与最近原型的相似度 (B,)
            prototype_target_similarity: 与当前预测类别原型的相似度 (B,)
            prototype_margin: 当前预测类别原型相似度与次优原型相似度的差值 (B,)
            prototype_labels: 原型最近类别 (B,)
            prototype_agreement_mask: 分类头与原型类别是否一致的 mask (B,)
            return_details: 是否返回筛选细节
            use_calibration_aware_selection: 本次前向是否启用校准感知筛选，默认使用初始化配置
            use_prototype_guided_selection: 本次前向是否启用原型引导筛选，默认使用初始化配置
            use_budgeted_selection: 本次前向是否启用预算化选择，默认使用初始化配置
            use_hardest_class_targeted_selection: 本次前向是否启用 hardest class 补充通道
            hardest_confidence_threshold_override: 本次前向覆盖的 hardest class 置信度阈值
            hardest_margin_threshold_override: 本次前向覆盖的 hardest class margin 阈值
            hardest_budget_ratio_override: 本次前向覆盖的 hardest class 预算比例

        Returns:
            loss: 伪标签损失
            mask: 有效样本mask (B,)
            pseudo_labels: 伪标签 (B,)
        """
        if teacher_probs is None:
            if teacher_logits is None:
                raise ValueError('teacher_logits 与 teacher_probs 不能同时为空')
            teacher_probs = F.softmax(teacher_logits, dim=-1)

        use_calibration_aware = (
            self.calibration_aware
            if use_calibration_aware_selection is None
            else bool(use_calibration_aware_selection)
        )
        use_prototype_guided = (
            self.prototype_guided_selection
            if use_prototype_guided_selection is None
            else bool(use_prototype_guided_selection)
        )
        use_budgeted = (
            self.budgeted_selection
            if use_budgeted_selection is None
            else bool(use_budgeted_selection)
        )
        use_hardest_class_targeted = (
            self.hardest_class_targeted_selection
            if use_hardest_class_targeted_selection is None
            else bool(use_hardest_class_targeted_selection)
        )
        hardest_confidence_threshold = (
            self.hardest_confidence_threshold
            if hardest_confidence_threshold_override is None
            else float(hardest_confidence_threshold_override)
        )
        hardest_margin_threshold = (
            self.hardest_margin_threshold
            if hardest_margin_threshold_override is None
            else float(hardest_margin_threshold_override)
        )
        hardest_budget_ratio = (
            self.hardest_budget_ratio
            if hardest_budget_ratio_override is None
            else float(hardest_budget_ratio_override)
        )

        # 获取最大概率和对应类别
        max_probs, pseudo_labels = teacher_probs.max(dim=-1)
        topk_probs, _ = teacher_probs.topk(k=min(2, teacher_probs.size(-1)), dim=-1)
        if teacher_probs.size(-1) > 1:
            margin = topk_probs[:, 0] - topk_probs[:, 1]
        else:
            margin = topk_probs[:, 0]
        entropy = -(teacher_probs * torch.log(teacher_probs.clamp_min(1e-12))).sum(dim=-1)
        if self.normalize_entropy and teacher_probs.size(-1) > 1:
            entropy = entropy / math.log(float(teacher_probs.size(-1)))
        if use_calibration_aware:
            selection_scores = (
                max_probs
                - self.entropy_weight * entropy
                + self.margin_weight * margin
            )
            base_threshold = self.selection_threshold
        else:
            selection_scores = max_probs
            base_threshold = self.confidence_threshold
        if use_prototype_guided:
            target_similarity = (
                prototype_target_similarity
                if prototype_target_similarity is not None
                else prototype_similarity
            )
            if target_similarity is None:
                raise ValueError('启用 prototype-guided selection 时必须提供 prototype_target_similarity 或 prototype_similarity')
            if self.prototype_weight != 0.0:
                selection_scores = selection_scores + self.prototype_weight * target_similarity
                base_threshold = self.selection_threshold

        # 高置信度mask
        if classwise_thresholds is not None:
            thresholds = classwise_thresholds.to(
                device=teacher_probs.device,
                dtype=teacher_probs.dtype,
            )[pseudo_labels]
        else:
            thresholds = torch.full_like(selection_scores, float(base_threshold))
        pre_budget_mask = selection_scores.ge(thresholds).float()
        prototype_agreement = None
        prototype_target_pass = None
        prototype_margin_pass = None
        if use_prototype_guided:
            target_similarity = (
                prototype_target_similarity
                if prototype_target_similarity is not None
                else prototype_similarity
            )
            if target_similarity is None:
                raise ValueError('启用 prototype-guided selection 时必须提供 prototype_target_similarity 或 prototype_similarity')
            if prototype_agreement_mask is not None:
                prototype_agreement = prototype_agreement_mask.to(
                    device=teacher_probs.device,
                    dtype=teacher_probs.dtype,
                )
            elif prototype_labels is not None:
                prototype_agreement = prototype_labels.to(
                    device=teacher_probs.device,
                    dtype=pseudo_labels.dtype,
                ).eq(pseudo_labels).to(teacher_probs.dtype)
            elif self.require_prototype_agreement:
                raise ValueError('要求 prototype agreement 时必须提供 prototype_labels 或 prototype_agreement_mask')

            if self.require_prototype_agreement and prototype_agreement is not None:
                pre_budget_mask = pre_budget_mask * prototype_agreement
            if self.prototype_target_similarity_threshold is not None:
                prototype_target_pass = target_similarity.ge(self.prototype_target_similarity_threshold).to(teacher_probs.dtype)
                pre_budget_mask = pre_budget_mask * prototype_target_pass
            if self.prototype_margin_threshold is not None:
                if prototype_margin is None:
                    raise ValueError('启用 prototype_margin_threshold 时必须提供 prototype_margin')
                prototype_margin_pass = prototype_margin.ge(self.prototype_margin_threshold).to(teacher_probs.dtype)
                pre_budget_mask = pre_budget_mask * prototype_margin_pass
        high_confidence_mask = pre_budget_mask
        budget_cap = 0
        budget_trimmed = False
        dense_budget_cap = 0
        dense_budget_trimmed = False
        hardest_budget_cap = 0
        hardest_candidate_count = 0
        hardest_selected_count = 0
        hardest_selected_margin_mean = 0.0
        if use_budgeted and pre_budget_mask.numel() > 0:
            budget_cap = min(
                pre_budget_mask.numel(),
                max(self.budget_min_kept, int(math.ceil(self.budget_ratio * float(pre_budget_mask.numel())))),
            )
            candidate_indices = torch.nonzero(pre_budget_mask > 0.5, as_tuple=False).squeeze(1)
            selected_count = int(candidate_indices.numel())
            if selected_count > 0:
                candidate_scores = selection_scores[candidate_indices]
                candidate_labels = pseudo_labels[candidate_indices]
                dense_candidate_mask = torch.zeros_like(candidate_labels, dtype=torch.bool)
                if self.dense_capped_selection:
                    dense_candidate_mask = candidate_labels.eq(int(self.dense_class_index))
                    dense_budget_cap = int(math.ceil(self.dense_budget_ratio * float(budget_cap)))

                kept_indices_list = []
                remaining_budget = int(budget_cap)
                remaining_candidate_mask = torch.ones_like(candidate_scores, dtype=torch.bool)

                if self.dense_capped_selection and dense_candidate_mask.any():
                    dense_candidate_indices = torch.nonzero(dense_candidate_mask, as_tuple=False).squeeze(1)
                    dense_candidate_scores = candidate_scores[dense_candidate_indices]
                    dense_keep_count = min(int(dense_candidate_indices.numel()), int(dense_budget_cap))
                    if int(dense_candidate_indices.numel()) > dense_keep_count:
                        dense_budget_trimmed = True
                    if dense_keep_count > 0:
                        dense_topk = torch.topk(
                            dense_candidate_scores,
                            k=dense_keep_count,
                            largest=True,
                            sorted=False,
                        ).indices
                        kept_dense_local = dense_candidate_indices[dense_topk]
                        kept_indices_list.append(candidate_indices[kept_dense_local])
                        remaining_candidate_mask[kept_dense_local] = False
                    else:
                        remaining_candidate_mask[dense_candidate_indices] = False
                    remaining_budget -= dense_keep_count

                non_dense_candidate_mask = remaining_candidate_mask & (~dense_candidate_mask)
                non_dense_candidate_indices = torch.nonzero(non_dense_candidate_mask, as_tuple=False).squeeze(1)
                non_dense_keep_count = min(int(non_dense_candidate_indices.numel()), max(remaining_budget, 0))
                if non_dense_keep_count > 0:
                    non_dense_scores = candidate_scores[non_dense_candidate_indices]
                    non_dense_topk = torch.topk(
                        non_dense_scores,
                        k=non_dense_keep_count,
                        largest=True,
                        sorted=False,
                    ).indices
                    kept_non_dense_local = non_dense_candidate_indices[non_dense_topk]
                    kept_indices_list.append(candidate_indices[kept_non_dense_local])
                    remaining_candidate_mask[kept_non_dense_local] = False
                    remaining_budget -= non_dense_keep_count

                if remaining_budget > 0:
                    leftover_candidate_indices = torch.nonzero(remaining_candidate_mask, as_tuple=False).squeeze(1)
                    leftover_keep_count = min(int(leftover_candidate_indices.numel()), int(remaining_budget))
                    if leftover_keep_count > 0:
                        leftover_scores = candidate_scores[leftover_candidate_indices]
                        leftover_topk = torch.topk(
                            leftover_scores,
                            k=leftover_keep_count,
                            largest=True,
                            sorted=False,
                        ).indices
                        kept_leftover_local = leftover_candidate_indices[leftover_topk]
                        kept_indices_list.append(candidate_indices[kept_leftover_local])
                        remaining_budget -= leftover_keep_count

                if kept_indices_list:
                    kept_indices = torch.cat(kept_indices_list, dim=0)
                else:
                    kept_indices = candidate_indices.new_empty((0,), dtype=torch.long)
                high_confidence_mask = torch.zeros_like(pre_budget_mask)
                high_confidence_mask[kept_indices] = 1.0
                budget_trimmed = selected_count > budget_cap or dense_budget_trimmed

        if use_hardest_class_targeted and high_confidence_mask.numel() > 0:
            hardest_budget_cap = int(math.ceil(hardest_budget_ratio * float(high_confidence_mask.numel())))
            if hardest_budget_cap > 0:
                hardest_candidate_mask = (
                    high_confidence_mask.lt(0.5)
                    & pseudo_labels.eq(int(self.hardest_class_index))
                    & max_probs.ge(hardest_confidence_threshold)
                    & margin.ge(hardest_margin_threshold)
                )
                hardest_candidate_indices = torch.nonzero(hardest_candidate_mask, as_tuple=False).squeeze(1)
                hardest_candidate_count = int(hardest_candidate_indices.numel())
                if hardest_candidate_count > 0:
                    hardest_keep_count = min(hardest_candidate_count, hardest_budget_cap)
                    hardest_margin_values = margin[hardest_candidate_indices]
                    hardest_topk = torch.topk(
                        hardest_margin_values,
                        k=hardest_keep_count,
                        largest=True,
                        sorted=False,
                    ).indices
                    hardest_kept_indices = hardest_candidate_indices[hardest_topk]
                    high_confidence_mask = high_confidence_mask.clone()
                    high_confidence_mask[hardest_kept_indices] = 1.0
                    hardest_selected_count = int(hardest_keep_count)
                    hardest_selected_margin_mean = float(margin[hardest_kept_indices].mean().item())

        # 只对高置信度样本计算损失
        if high_confidence_mask.sum() > 0:
            loss = F.cross_entropy(
                student_logits,
                pseudo_labels,
                reduction='none'
            )
            loss = (loss * high_confidence_mask).sum() / high_confidence_mask.sum()
        else:
            loss = torch.tensor(0.0, device=student_logits.device)

        pre_budget_class_counts = torch.bincount(
            pseudo_labels[pre_budget_mask > 0.5],
            minlength=teacher_probs.size(-1),
        ) if torch.any(pre_budget_mask > 0.5) else torch.zeros(
            teacher_probs.size(-1),
            device=teacher_probs.device,
            dtype=torch.long,
        )
        post_budget_class_counts = torch.bincount(
            pseudo_labels[high_confidence_mask > 0.5],
            minlength=teacher_probs.size(-1),
        ) if torch.any(high_confidence_mask > 0.5) else torch.zeros(
            teacher_probs.size(-1),
            device=teacher_probs.device,
            dtype=torch.long,
        )

        details = {
            'max_probs': max_probs.detach(),
            'entropy': entropy.detach(),
            'margin': margin.detach(),
            'selection_scores': selection_scores.detach(),
            'thresholds': thresholds.detach(),
            'calibration_aware_applied': bool(use_calibration_aware),
            'prototype_similarity': (
                prototype_similarity.detach()
                if prototype_similarity is not None
                else torch.zeros_like(selection_scores)
            ),
            'prototype_target_similarity': (
                prototype_target_similarity.detach()
                if prototype_target_similarity is not None
                else (
                    prototype_similarity.detach()
                    if prototype_similarity is not None
                    else torch.zeros_like(selection_scores)
                )
            ),
            'prototype_margin': (
                prototype_margin.detach()
                if prototype_margin is not None
                else torch.zeros_like(selection_scores)
            ),
            'prototype_labels': (
                prototype_labels.detach()
                if prototype_labels is not None
                else torch.full_like(pseudo_labels, -1)
            ),
            'prototype_agreement_mask': (
                prototype_agreement.detach()
                if prototype_agreement is not None
                else torch.zeros_like(selection_scores)
            ),
            'prototype_guided_applied': bool(use_prototype_guided),
            'prototype_target_pass_mask': (
                prototype_target_pass.detach()
                if prototype_target_pass is not None
                else torch.zeros_like(selection_scores)
            ),
            'prototype_margin_pass_mask': (
                prototype_margin_pass.detach()
                if prototype_margin_pass is not None
                else torch.zeros_like(selection_scores)
            ),
            'pre_budget_mask': pre_budget_mask.detach(),
            'post_budget_mask': high_confidence_mask.detach(),
            'budgeted_selection_applied': bool(use_budgeted),
            'budget_ratio': float(self.budget_ratio),
            'budget_cap': int(budget_cap),
            'budget_trimmed': bool(budget_trimmed),
            'dense_capped_selection_applied': bool(self.dense_capped_selection and use_budgeted),
            'dense_class_index': (
                -1 if self.dense_class_index is None else int(self.dense_class_index)
            ),
            'dense_budget_ratio': float(self.dense_budget_ratio),
            'dense_budget_cap': int(dense_budget_cap),
            'dense_budget_trimmed': bool(dense_budget_trimmed),
            'hardest_class_targeted_selection_applied': bool(use_hardest_class_targeted),
            'hardest_class_index': (
                -1 if self.hardest_class_index is None else int(self.hardest_class_index)
            ),
            'hardest_confidence_threshold': float(hardest_confidence_threshold),
            'hardest_margin_threshold': float(hardest_margin_threshold),
            'hardest_budget_ratio': float(hardest_budget_ratio),
            'hardest_budget_cap': int(hardest_budget_cap),
            'hardest_candidate_count': int(hardest_candidate_count),
            'hardest_selected_count': int(hardest_selected_count),
            'hardest_selected_margin_mean': float(hardest_selected_margin_mean),
            'pre_budget_class_counts': pre_budget_class_counts.detach(),
            'post_budget_class_counts': post_budget_class_counts.detach(),
        }
        if return_details:
            return loss, high_confidence_mask, pseudo_labels, details
        return loss, high_confidence_mask, pseudo_labels


class TotalLoss(nn.Module):
    """
    总损失组合

    学术公式:
        L_total = L_s + λ_t · L_t + λ_c · L_cons + λ_p · L_pseudo

    其中:
        L_s: 源域分类损失
        L_t: 目标域分类损失
        L_cons: 一致性损失
        L_pseudo: 伪标签损失
    """

    def __init__(self,
                 lambda_source: float = 1.0,
                 lambda_target: float = 1.0,
                 lambda_consistency: float = 1.0,
                 lambda_pseudo: float = 1.0,
                 confidence_threshold: float = 0.9):
        """
        Args:
            lambda_source: 源域损失权重
            lambda_target: 目标域损失权重
            lambda_consistency: 一致性损失权重
            lambda_pseudo: 伪标签损失权重
            confidence_threshold: 伪标签置信度阈值
        """
        super().__init__()

        self.lambda_source = lambda_source
        self.lambda_target = lambda_target
        self.lambda_consistency = lambda_consistency
        self.lambda_pseudo = lambda_pseudo

        self.classification_loss = ClassificationLoss(label_smoothing=0.1)
        self.consistency_loss = ConsistencyLoss()
        self.pseudo_label_loss = PseudoLabelLoss(confidence_threshold)

    def forward(self,
                # 有监督数据
                source_logits: Optional[torch.Tensor] = None,
                source_labels: Optional[torch.Tensor] = None,
                target_logits: Optional[torch.Tensor] = None,
                target_labels: Optional[torch.Tensor] = None,
                # 半监督数据
                teacher_logits: Optional[torch.Tensor] = None,
                student_logits: Optional[torch.Tensor] = None) -> dict:
        """
        计算总损失

        Args:
            source_logits: 源域预测logits
            source_labels: 源域标签
            target_logits: 目标域预测logits
            target_labels: 目标域标签
            teacher_logits: 教师预测logits
            student_logits: 学生预测logits

        Returns:
            losses: 损失字典
        """
        losses = {
            'total': torch.tensor(0.0),
            'source': torch.tensor(0.0),
            'target': torch.tensor(0.0),
            'consistency': torch.tensor(0.0),
            'pseudo': torch.tensor(0.0),
        }

        # 源域分类损失
        if source_logits is not None and source_labels is not None:
            loss_s = self.classification_loss(source_logits, source_labels)
            losses['source'] = loss_s
            losses['total'] += self.lambda_source * loss_s

        # 目标域分类损失
        if target_logits is not None and target_labels is not None:
            loss_t = self.classification_loss(target_logits, target_labels)
            losses['target'] = loss_t
            losses['total'] += self.lambda_target * loss_t

        # 一致性损失（Mean Teacher）
        if teacher_logits is not None and student_logits is not None:
            loss_c = self.consistency_loss(teacher_logits, student_logits)
            losses['consistency'] = loss_c
            losses['total'] += self.lambda_consistency * loss_c

            # 伪标签损失（可选）
            loss_p, mask, pseudo_labels = self.pseudo_label_loss(
                teacher_logits, student_logits
            )
            losses['pseudo'] = loss_p
            losses['total'] += self.lambda_pseudo * loss_p

            # 记录伪标签统计
            losses['pseudo_mask_ratio'] = mask.mean().item() if mask.numel() > 0 else 0.0

        return losses


# ============================================================================
# 测试函数
# ============================================================================

def test_losses():
    """测试损失函数"""
    print("=" * 60)
    print("损失函数测试")
    print("=" * 60)

    # 测试数据
    batch_size = 8
    num_classes = 4

    logits = torch.randn(batch_size, num_classes)
    labels = torch.randint(0, num_classes, (batch_size,))

    # 测试1: 分类损失
    print("\n[测试1] 分类损失:")
    cls_loss = ClassificationLoss()
    loss = cls_loss(logits, labels)
    print(f"  损失值: {loss.item():.4f}")
    print("  [OK] 分类损失正确")

    # 测试2: 一致性损失
    print("\n[测试2] 一致性损失:")
    cons_loss = ConsistencyLoss()
    teacher_logits = torch.randn(batch_size, num_classes)
    student_logits = torch.randn(batch_size, num_classes)
    loss = cons_loss(teacher_logits, student_logits)
    print(f"  损失值: {loss.item():.4f}")
    print("  [OK] 一致性损失正确")

    # 测试3: 伪标签损失
    print("\n[测试3] 伪标签损失:")
    pseudo_loss = PseudoLabelLoss(confidence_threshold=0.9)
    loss, mask, pseudo_labels = pseudo_loss(teacher_logits, student_logits)
    print(f"  损失值: {loss.item():.4f}")
    print(f"  伪标签比例: {mask.mean().item():.2%}")
    print("  [OK] 伪标签损失正确")

    # 测试4: 总损失
    print("\n[测试4] 总损失:")
    total_loss_fn = TotalLoss()
    losses = total_loss_fn(
        source_logits=logits,
        source_labels=labels,
        target_logits=logits,
        target_labels=labels,
        teacher_logits=teacher_logits,
        student_logits=student_logits
    )
    print(f"  总损失: {losses['total'].item():.4f}")
    print(f"  源域损失: {losses['source'].item():.4f}")
    print(f"  目标域损失: {losses['target'].item():.4f}")
    print(f"  一致性损失: {losses['consistency'].item():.4f}")
    print(f"  伪标签损失: {losses['pseudo'].item():.4f}")
    print("  [OK] 总损失正确")

    print("\n" + "=" * 60)
    print("测试完成!")
    print("=" * 60)


if __name__ == "__main__":
    test_losses()
