import argparse
import logging
import sys
from copy import deepcopy
from pathlib import Path
import yaml
PROJECT_ROOT = Path(__file__).resolve().parents[3]
CODE_ROOT = PROJECT_ROOT / 'code'
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))
from models.backbones import BACKBONE_NAMES
from training.source_pretrain_trainer import SourcePretrainTrainer
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger(__name__)

def parse_args():
    parser = argparse.ArgumentParser(description='Source Pretrain Training')
    parser.add_argument('--config', type=str, default=str(PROJECT_ROOT / 'configs' / 'source_only.yaml'))
    parser.add_argument('--data_root', type=str, default=str(PROJECT_ROOT))
    parser.add_argument('--exp_root', type=str, default=str(PROJECT_ROOT / 'experiments' / '01_source_only'))
    parser.add_argument('--backbone', type=str, default=None, choices=BACKBONE_NAMES, help='默认使用配置文件中的 model.backbone；传入后覆盖配置。')
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--val_ratio', type=float, default=0.1)
    parser.add_argument('--run_name', type=str, default='source_pretrain_resnet50_full')
    parser.add_argument('--resume_ckpt', type=str, default=None)
    parser.add_argument('--max_train_samples_per_class', type=int, default=None)
    parser.add_argument('--dry_run', action='store_true', help='只打印最终配置和输出目录，不启动训练。')
    parser.add_argument('--disable_early_stopping', action='store_true', help='禁用 early stopping，强制训练到 --epochs 指定轮次')
    return parser.parse_args()

def load_config(config_path: str) -> dict:
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def main():
    args = parse_args()
    config = deepcopy(load_config(args.config))
    if args.seed is not None:
        config.setdefault('experiment', {})['seed'] = args.seed
    if args.epochs is not None:
        config.setdefault('training', {})['epochs'] = args.epochs
    if args.disable_early_stopping:
        config.setdefault('training', {}).setdefault('early_stopping', {})['enabled'] = False
    if args.backbone is None:
        args.backbone = config.get('model', {}).get('backbone', 'resnet50')
    config.setdefault('model', {})['backbone'] = args.backbone
    exp_dir = Path(args.exp_root) / args.run_name
    cache_cfg = config.setdefault('cache', {})
    if cache_cfg.get('enabled', True) and args.run_name:
        base_namespace = cache_cfg.get('namespace', 'source_pretrain')
        cache_cfg['namespace'] = f'{base_namespace}/{args.run_name}'
    logger.info(f'Source pretrain 实验目录: {exp_dir}')
    logger.info(f'数据根目录: {args.data_root}')
    if args.disable_early_stopping:
        logger.info('已通过命令行禁用 early stopping，将训练到指定 epochs')
    if args.dry_run:
        logger.info(f"Dry run | backbone={config.get('model', {}).get('backbone')} | epochs={config.get('training', {}).get('epochs')} | seed={config.get('experiment', {}).get('seed')} | cache_namespace={config.get('cache', {}).get('namespace')} | source_randomization_lite={config.get('augmentation', {}).get('source_signal_randomization_lite', {}).get('enabled', False)} | batch_size={config.get('training', {}).get('batch_size')} | eval_batch_size={config.get('training', {}).get('eval_batch_size')} | num_workers={config.get('training', {}).get('num_workers')} | prefetch_factor={config.get('training', {}).get('dataloader', {}).get('prefetch_factor')}")
        return
    trainer = SourcePretrainTrainer(config=config, exp_dir=str(exp_dir))
    trainer.run(data_root=args.data_root, num_epochs=config.get('training', {}).get('epochs', 100), backbone=args.backbone, val_ratio=args.val_ratio, seed=config.get('experiment', {}).get('seed', 42), resume_ckpt=args.resume_ckpt, max_train_samples_per_class=args.max_train_samples_per_class)
if __name__ == '__main__':
    main()
