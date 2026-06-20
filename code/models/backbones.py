import torch
import torch.nn as nn
import timm
from typing import Literal
BACKBONE_NAMES = ['convnext_tiny', 'resnet50', 'efficientnet_b3', 'swin_tiny', 'densenet121']

def create_backbone(backbone_name: str, pretrained: bool=True, num_classes: int=4) -> nn.Module:
    if backbone_name == 'convnext_tiny':
        model = timm.create_model('convnext_tiny', pretrained=pretrained, num_classes=num_classes, drop_rate=0.1, drop_path_rate=0.1)
    elif backbone_name == 'resnet50':
        model = timm.create_model('resnet50', pretrained=pretrained, num_classes=num_classes, drop_rate=0.1)
    elif backbone_name == 'efficientnet_b3':
        model = timm.create_model('efficientnet_b3', pretrained=pretrained, num_classes=num_classes, drop_rate=0.1)
    elif backbone_name == 'swin_tiny':
        model = timm.create_model('swin_tiny_patch4_window7_224', pretrained=pretrained, num_classes=num_classes, drop_rate=0.1, drop_path_rate=0.1)
    elif backbone_name == 'densenet121':
        model = timm.create_model('densenet121', pretrained=pretrained, num_classes=num_classes, drop_rate=0.1)
    else:
        raise ValueError(f'未知的骨干网络: {backbone_name}，可选: {BACKBONE_NAMES}')
    return model

class Classifier(nn.Module):

    def __init__(self, backbone_name: str='convnext_tiny', num_classes: int=4, pretrained: bool=True):
        super().__init__()
        self.backbone_name = backbone_name
        self.num_classes = num_classes
        self.model = create_backbone(backbone_name=backbone_name, pretrained=pretrained, num_classes=num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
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
        if hasattr(self.model, 'forward_features'):
            features = self.model.forward_features(x)
            if hasattr(self.model, 'forward_head'):
                try:
                    return self.model.forward_head(features, pre_logits=True)
                except TypeError:
                    pass
            return self._reduce_backbone_features(features)
        return self.model(x)

    def forward_with_features(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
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
            return (logits, features)
        logits = self.model(x)
        return (logits, logits)

class MeanTeacherModel(nn.Module):

    def __init__(self, backbone_name: str='convnext_tiny', num_classes: int=4, pretrained: bool=True):
        super().__init__()
        self.num_classes = num_classes
        self.student = Classifier(backbone_name=backbone_name, num_classes=num_classes, pretrained=pretrained)
        self.teacher = Classifier(backbone_name=backbone_name, num_classes=num_classes, pretrained=pretrained)
        self.teacher.load_state_dict(self.student.state_dict())
        for param in self.teacher.parameters():
            param.requires_grad = False

    def forward(self, x: torch.Tensor, use_teacher: bool=False) -> torch.Tensor:
        if use_teacher:
            return self.teacher(x)
        else:
            return self.student(x)

    def update_teacher(self, alpha: float=0.999):
        with torch.no_grad():
            teacher_state = self.teacher.state_dict()
            student_state = self.student.state_dict()
            for key, teacher_tensor in teacher_state.items():
                student_tensor = student_state[key]
                if torch.is_floating_point(teacher_tensor):
                    teacher_tensor.mul_(alpha).add_(student_tensor, alpha=1.0 - alpha)
                else:
                    teacher_tensor.copy_(student_tensor)

    def get_student_params(self) -> list:
        return self.student.parameters()

    def get_teacher_params(self) -> list:
        return self.teacher.parameters()

def test_models():
    print('=' * 60)
    print('模型测试')
    print('=' * 60)
    batch_size = 4
    x = torch.randn(batch_size, 3, 224, 224)
    print('\n[测试1] ConvNeXt-Tiny:')
    model = Classifier('convnext_tiny', num_classes=4, pretrained=False)
    logits = model(x)
    print(f'  输入形状: {x.shape}')
    print(f'  输出形状: {logits.shape}')
    print(f'  参数量: {sum((p.numel() for p in model.parameters())):,}')
    print('  [OK] ConvNeXt-Tiny正确')
    print('\n[测试2] Mean Teacher:')
    mt_model = MeanTeacherModel('convnext_tiny', num_classes=4, pretrained=False)
    student_logits = mt_model(x, use_teacher=False)
    print(f'  学生输出形状: {student_logits.shape}')
    teacher_logits = mt_model(x, use_teacher=True)
    print(f'  教师输出形状: {teacher_logits.shape}')
    mt_model.update_teacher(alpha=0.999)
    print('  [OK] Mean Teacher正确')
    print('\n' + '=' * 60)
    print('测试完成!')
    print('=' * 60)
if __name__ == '__main__':
    test_models()
