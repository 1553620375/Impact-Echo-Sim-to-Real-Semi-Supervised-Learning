import torch
import shutil
from pathlib import Path
from typing import Dict, Optional, Tuple
import logging
logger = logging.getLogger(__name__)

class CheckpointManager:

    def __init__(self, checkpoint_dir: str):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f'CheckpointManager初始化: {checkpoint_dir}')

    def save_checkpoint(self, model: torch.nn.Module, optimizer: torch.optim.Optimizer, scheduler: Optional, epoch: int, loss: float, metrics: Dict, tag: str='checkpoint', config: Optional[Dict]=None) -> Path:
        checkpoint = {'epoch': epoch, 'model_state_dict': model.state_dict(), 'optimizer_state_dict': optimizer.state_dict(), 'loss': loss, 'metrics': metrics}
        if scheduler is not None:
            checkpoint['scheduler_state_dict'] = scheduler.state_dict()
        if config is not None:
            checkpoint['config'] = config
        filename = f'{tag}_epoch_{epoch}.pth'
        if tag == 'best':
            filename = f'{tag}.pth'
        save_path = self.checkpoint_dir / filename
        torch.save(checkpoint, save_path)
        logger.info(f'Checkpoint已保存: {save_path}')
        return save_path

    def load_checkpoint(self, model: torch.nn.Module, optimizer: Optional[torch.optim.Optimizer]=None, scheduler: Optional=None, checkpoint_path: Optional[str]=None, tag: Optional[str]=None) -> Tuple[int, Dict]:
        if checkpoint_path is None:
            if tag is None:
                raise ValueError('必须指定checkpoint_path或tag')
            checkpoint_path = self.checkpoint_dir / f'{tag}.pth'
        else:
            checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.exists():
            raise FileNotFoundError(f'Checkpoint文件不存在: {checkpoint_path}')
        logger.info(f'加载checkpoint: {checkpoint_path}')
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
            logger.info('  模型参数已恢复')
        else:
            logger.warning('  Checkpoint中不包含model_state_dict，尝试直接加载')
            model.load_state_dict(checkpoint)
        if optimizer is not None and 'optimizer_state_dict' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            logger.info('  优化器状态已恢复')
        if scheduler is not None and 'scheduler_state_dict' in checkpoint:
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            logger.info('  学习率调度器状态已恢复')
        start_epoch = checkpoint.get('epoch', 0) + 1
        metrics = checkpoint.get('metrics', {})
        config = checkpoint.get('config', {})
        logger.info(f'  从epoch {start_epoch}继续训练')
        if metrics:
            logger.info(f'  历史指标: {metrics}')
        return (start_epoch, config)

    def load_weights_only(self, model: torch.nn.Module, weights_path: str) -> Dict:
        weights_path = Path(weights_path)
        if not weights_path.exists():
            raise FileNotFoundError(f'权重文件不存在: {weights_path}')
        logger.info(f'加载权重: {weights_path}')
        checkpoint = torch.load(weights_path, map_location='cpu')
        if isinstance(checkpoint, dict):
            if 'model_state_dict' in checkpoint:
                state_dict = checkpoint['model_state_dict']
                info = {k: v for k, v in checkpoint.items() if k != 'model_state_dict'}
            else:
                state_dict = checkpoint
                info = {}
        else:
            state_dict = checkpoint
            info = {}
        model.load_state_dict(state_dict)
        logger.info('  权重加载完成')
        return info

    def copy_baseline_weights(self, source_dir: str, models: list) -> Dict[str, Path]:
        source_base = Path(source_dir)
        dest_dir = self.checkpoint_dir / 'baselines'
        dest_dir.mkdir(parents=True, exist_ok=True)
        copied = {}
        for exp_name, fold, tag in models:
            source_file = source_base / exp_name / f'fold_{fold}' / 'checkpoints' / f'{tag}.pth'
            if 'EfficientNet' in exp_name:
                model_name = 'efficientnet_b3'
            elif 'ResNet' in exp_name:
                model_name = 'resnet50'
            elif 'ConvNeXt' in exp_name:
                model_name = 'convnext_tiny'
            else:
                model_name = exp_name.lower()
            dest_file = dest_dir / f'source_only_{model_name}.pth'
            if source_file.exists():
                shutil.copy(source_file, dest_file)
                size_mb = source_file.stat().st_size / (1024 * 1024)
                copied[model_name] = dest_file
                logger.info(f'  复制: {model_name} ({size_mb:.2f} MB)')
            else:
                logger.warning(f'  源文件不存在: {source_file}')
        return copied

def load_pretrained_checkpoint(model: torch.nn.Module, checkpoint_path: str, freeze_backbone: bool=False) -> None:
    manager = CheckpointManager('./checkpoints')
    info = manager.load_weights_only(model, checkpoint_path)
    if freeze_backbone:
        for name, param in model.named_parameters():
            if 'classifier' not in name and 'head' not in name and ('fc' not in name):
                param.requires_grad = False
        logger.info('  骨干网络已冻结')
    return info

def copy_baseline_weights_to_project():
    project_root = Path('d:\\研究生\\大论文\\数据')
    source_dir = Path('d:\\研究生\\大论文\\模拟\\experiments\\experiments')
    manager = CheckpointManager(str(project_root / 'experiments' / 'checkpoints'))
    models_to_copy = [('EXP-001_EfficientNet-B3', 0, 'best_f1'), ('EXP-002_ResNet-50', 0, 'best_f1'), ('EXP-003_ConvNeXt-Tiny', 0, 'best_f1')]
    print('=' * 60)
    print('复制Baseline权重')
    print('=' * 60)
    print(f'源目录: {source_dir}')
    print(f"目标目录: {project_root / 'experiments' / 'checkpoints' / 'baselines'}")
    copied = manager.copy_baseline_weights(str(source_dir), models_to_copy)
    print('\n复制结果:')
    for model_name, dest_path in copied.items():
        print(f'  {model_name}: {dest_path}')
    print(f'\n总计: {len(copied)} 个权重文件')
    print('=' * 60)

def test_checkpoint_manager():
    print('=' * 60)
    print('CheckpointManager测试')
    print('=' * 60)
    import tempfile
    with tempfile.TemporaryDirectory() as tmpdir:
        manager = CheckpointManager(tmpdir)
        model = torch.nn.Linear(10, 4)
        optimizer = torch.optim.Adam(model.parameters())
        save_path = manager.save_checkpoint(model=model, optimizer=optimizer, scheduler=None, epoch=10, loss=0.123, metrics={'accuracy': 0.95}, tag='test', config={'model': 'test'})
        print(f'Checkpoint已保存: {save_path}')
        start_epoch, config = manager.load_checkpoint(model=model, optimizer=optimizer, scheduler=None, checkpoint_path=str(save_path))
        print(f'从epoch {start_epoch}继续训练')
        print(f'配置: {config}')
if __name__ == '__main__':
    copy_baseline_weights_to_project()
