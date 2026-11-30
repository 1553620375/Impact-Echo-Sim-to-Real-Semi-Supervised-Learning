#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
骨干网络定义

支持:
    - ConvNeXt-Tiny (convnext_tiny): 现代CNN，层次化特征提取
    - ResNet-50 (resnet50): 经典残差网络基线
    - EfficientNet-B3 (efficientnet_b3): 高效轻量CNN
    - Swin-Tiny (swin_tiny): 层次化Transformer，局部窗口注意力
    - DenseNet-121 (densenet121): 密集连接CNN，强特征复用

学术说明:
    涵盖 CNN（经典/现代/轻量/密集连接）和 Transformer 两类架构，
    用于比较不同归纳偏置对时频图特征提取的影响
"""

import torch
import torch.nn as nn
import timm
from typing import Literal


BACKBONE_NAMES = ['convnext_tiny', 'resnet50', 'efficientnet_b3', 'swin_tiny', 'densenet121']


def create_backbone(backbone_name: str,
                   pretrained: bool = True,
                   num_classes: int = 4) -> nn.Module:
    """
    创建骨干网络

    Args:
        backbone_name: 骨干网络名称
            - 'convnext_tiny': ConvNeXt-Tiny (~28M)，现代CNN，推荐主要实验
            - 'resnet50': ResNet-50 (~25M)，经典残差网络基线
            - 'efficientnet_b3': EfficientNet-B3 (~12M)，高效轻量CNN
            - 'swin_tiny': Swin Transformer-Tiny (~28M)，层次化Transformer
            - 'densenet121': DenseNet-121 (~8M)，密集连接CNN，轻量化基线
        pretrained: 是否使用预训练权重
        num_classes: 输出类别数

    Returns:
        model: 骨干网络模型
    """
    if backbone_name == 'convnext_tiny':
        model = timm.create_model(
            'convnext_tiny',
            pretrained=pretrained,
            num_classes=num_classes,
            drop_rate=0.1,
            drop_path_rate=0.1
        )
    elif backbone_name == 'resnet50':
        model = timm.create_model(
            'resnet50',
            pretrained=pretrained,
            num_classes=num_classes,
            drop_rate=0.1
        )
    elif backbone_name == 'efficientnet_b3':
        model = timm.create_model(
            'efficientnet_b3',
            pretrained=pretrained,
            num_classes=num_classes,
            drop_rate=0.1
        )
    elif backbone_name == 'swin_tiny':
        model = timm.create_model(
            'swin_tiny_patch4_window7_224',
            pretrained=pretrained,
            num_classes=num_classes,
            drop_rate=0.1,
            drop_path_rate=0.1
        )
    elif backbone_name == 'densenet121':
        model = timm.create_model(
            'densenet121',
            pretrained=pretrained,
            num_classes=num_classes,
            drop_rate=0.1
        )
    else:
        raise ValueError(f"未知的骨干网络: {backbone_name}，可选: {BACKBONE_NAMES}")

    return model


class Classifier(nn.Module):
    """
    基础分类器

    骨干网络 + 分类头
    """

    def __init__(self,
                 backbone_name: str = 'convnext_tiny',
                 num_classes: int = 4,
                 pretrained: bool = True):
        super().__init__()

        self.backbone_name = backbone_name
        self.num_classes = num_classes

        # 创建骨干网络
        self.model = create_backbone(
            backbone_name=backbone_name,
            pretrained=pretrained,
            num_classes=num_classes
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        Args:
            x: 输入图像 (B, 3, H, W)

        Returns:
            logits: 分类logits (B, num_classes)
        """
        return self.model(x)

    def _reduce_backbone_features(self, features) -> torch.Tensor:
        if isinstance(features, dict):
            features = next(reversed(features.values()))
        elif isinstance(features, (list, tuple)):
            features = features[-1]

        if isinstance(features, torch.Tensor) and features.ndim > 2:
            reduce_dims = tuple(range(2, features.ndim))
            features = features.mean(dim=reduce_dims)

        return features

    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        获取特征向量（用于域适配等）

        Args:
            x: 输入图像

        Returns:
            features: 特征向量
        """
        if hasattr(self.model, 'forward_features'):
            features = self.model.forward_features(x)

            if hasattr(self.model, 'forward_head'):
                try:
                    return self.model.forward_head(features, pre_logits=True)
                except TypeError:
                    pass

            return self._reduce_backbone_features(features)

        # 回退路径：若骨干没有显式特征接口，则至少返回logits，
        # 保证分析脚本和旧模型仍可运行。
        return self.model(x)

    def forward_with_features(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        同时返回 logits 与特征，尽量避免重复 backbone 前向。
        """
        if hasattr(self.model, 'forward_features'):
            backbone_features = self.model.forward_features(x)
            features = None
            logits = None

            if hasattr(self.model, 'forward_head'):
                try:
                    features = self.model.forward_head(backbone_features, pre_logits=True)
                except TypeError:
                    features = None
                try:
                    logits = self.model.forward_head(backbone_features)
                except TypeError:
                    logits = None

            if features is None:
                features = self._reduce_backbone_features(backbone_features)
            if logits is None:
                logits = self.model(x)
            return logits, features

        logits = self.model(x)
        return logits, logits


# ============================================================================
# Mean Teacher 模型
# ============================================================================

class MeanTeacherModel(nn.Module):
    """
    Mean Teacher 半监督模型

    包含:
        - 学生模型
        - 教师模型（EMA更新）
    """

    def __init__(self,
                 backbone_name: str = 'convnext_tiny',
                 num_classes: int = 4,
                 pretrained: bool = True):
        super().__init__()

        self.num_classes = num_classes

        # 学生模型
        self.student = Classifier(
            backbone_name=backbone_name,
            num_classes=num_classes,
            pretrained=pretrained
        )

        # 教师模型（初始时与学生相同）
        self.teacher = Classifier(
            backbone_name=backbone_name,
            num_classes=num_classes,
            pretrained=pretrained
        )

        # 同步教师参数
        self.teacher.load_state_dict(self.student.state_dict())

        # 冻结教师参数（不需要梯度）
        for param in self.teacher.parameters():
            param.requires_grad = False

    def forward(self, x: torch.Tensor, use_teacher: bool = False) -> torch.Tensor:
        """
        前向传播

        Args:
            x: 输入图像
            use_teacher: 是否使用教师模型

        Returns:
            logits: 分类logits
        """
        if use_teacher:
            return self.teacher(x)
        else:
            return self.student(x)

    def update_teacher(self, alpha: float = 0.999):
        """
        更新教师模型（EMA）

        学术公式:
            θ_teacher ← α · θ_teacher + (1 - α) · θ_student

        Args:
            alpha: EMA系数（通常接近1，如0.999）
        """
        with torch.no_grad():
            teacher_state = self.teacher.state_dict()
            student_state = self.student.state_dict()

            for key, teacher_tensor in teacher_state.items():
                student_tensor = student_state[key]
                if torch.is_floating_point(teacher_tensor):
                    teacher_tensor.mul_(alpha).add_(student_tensor, alpha=1.0 - alpha)
                else:
                    # 例如 BatchNorm 的 num_batches_tracked 应直接同步
                    teacher_tensor.copy_(student_tensor)

    def get_student_params(self) -> list:
        """获取学生模型参数（用于优化器）"""
        return self.student.parameters()

    def get_teacher_params(self) -> list:
        """获取教师模型参数（通常不需要优化）"""
        return self.teacher.parameters()


# ============================================================================
# 测试函数
# ============================================================================

def test_models():
    """测试模型"""
    print("=" * 60)
    print("模型测试")
    print("=" * 60)

    # 测试输入
    batch_size = 4
    x = torch.randn(batch_size, 3, 224, 224)

    # 测试1: ConvNeXt-Tiny
    print("\n[测试1] ConvNeXt-Tiny:")
    model = Classifier('convnext_tiny', num_classes=4, pretrained=False)
    logits = model(x)
    print(f"  输入形状: {x.shape}")
    print(f"  输出形状: {logits.shape}")
    print(f"  参数量: {sum(p.numel() for p in model.parameters()):,}")
    print("  [OK] ConvNeXt-Tiny正确")

    # 测试2: Mean Teacher
    print("\n[测试2] Mean Teacher:")
    mt_model = MeanTeacherModel('convnext_tiny', num_classes=4, pretrained=False)

    # 学生输出
    student_logits = mt_model(x, use_teacher=False)
    print(f"  学生输出形状: {student_logits.shape}")

    # 教师输出
    teacher_logits = mt_model(x, use_teacher=True)
    print(f"  教师输出形状: {teacher_logits.shape}")

    # EMA更新
    mt_model.update_teacher(alpha=0.999)
    print("  [OK] Mean Teacher正确")

    print("\n" + "=" * 60)
    print("测试完成!")
    print("=" * 60)


if __name__ == "__main__":
    test_models()
