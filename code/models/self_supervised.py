#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""轻量自监督模型封装。"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.backbones import Classifier


class MLPHead(nn.Module):
    """两层 MLP head。"""

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SimSiamPretrainModel(nn.Module):
    """基于现有 Classifier backbone 的轻量 SimSiam 风格模型。"""

    def __init__(
        self,
        backbone_name: str,
        num_classes: int = 4,
        pretrained: bool = False,
        projection_dim: int = 512,
        prediction_dim: int = 128,
    ):
        super().__init__()
        self.backbone = Classifier(
            backbone_name=backbone_name,
            num_classes=num_classes,
            pretrained=pretrained,
        )
        feature_dim = self._infer_feature_dim()
        self.projection = MLPHead(feature_dim, projection_dim, projection_dim)
        self.predictor = MLPHead(projection_dim, prediction_dim, projection_dim)

    def _infer_feature_dim(self) -> int:
        device = next(self.backbone.parameters()).device
        with torch.no_grad():
            dummy = torch.zeros(1, 3, 224, 224, device=device)
            features = self.backbone.get_features(dummy)
        return int(features.shape[-1])

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone.get_features(x)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.encode(x)
        z = self.projection(features)
        p = self.predictor(z)
        return z, p


def negative_cosine_similarity(p: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """SimSiam 标准负余弦相似度。"""
    p = F.normalize(p, dim=-1)
    z = F.normalize(z.detach(), dim=-1)
    return -F.cosine_similarity(p, z, dim=-1).mean()
