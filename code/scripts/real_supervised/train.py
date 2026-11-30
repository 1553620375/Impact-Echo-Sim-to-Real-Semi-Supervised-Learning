#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
真实监督参考上界训练入口。
"""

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
from training.real_supervised_trainer import RealSupervisedTrainer

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description='Real-Supervised Upper Bound Training')
    parser.add_argument(
        '--config',
        type=str,
        default=str(PROJECT_ROOT / 'configs' / 'real_supervised_upper_bound.yaml'),
    )
    parser.add_argument('--data_root', type=str, default=str(PROJECT_ROOT))
    parser.add_argument(
        '--exp_root',
        type=str,
        default=str(PROJECT_ROOT / 'experiments' / '05_real_supervised_upper_bound'),
    )
    parser.add_argument('--backbone', type=str, default='resnet50', choices=BACKBONE_NAMES)
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--split_seed', type=int, default=None)
    parser.add_argument('--val_samples_per_class', type=int, default=None)
    parser.add_argument('--run_name', type=str, default=None)
    parser.add_argument('--init_checkpoint', type=str, default=None)
    parser.add_argument('--max_real_samples_per_class', type=int, default=None)
    parser.add_argument('--max_test_samples_per_class', type=int, default=None)
    parser.add_argument(
        '--disable_early_stopping',
        action='store_true',
        help='禁用 early stopping，强制训练到 --epochs 指定轮次',
    )
    return parser.parse_args()


def load_config(config_path: str) -> dict:
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def build_run_name(args, config: dict) -> str:
    if args.run_name:
        return args.run_name

    seed = args.seed if args.seed is not None else config.get('experiment', {}).get('seed', 42)
    init_checkpoint = args.init_checkpoint
    if init_checkpoint is None:
        init_checkpoint = config.get('model', {}).get('init_checkpoint', '')
    init_tag = 'source_init' if init_checkpoint else 'scratch'
    return f"{args.backbone}_real_supervised_{init_tag}_seed{seed}"


def main():
    args = parse_args()
    config = deepcopy(load_config(args.config))

    if args.seed is not None:
        config.setdefault('experiment', {})['seed'] = args.seed
    if args.epochs is not None:
        config.setdefault('training', {})['epochs'] = args.epochs
    if args.split_seed is not None:
        config.setdefault('data', {})['split_seed'] = args.split_seed
    if args.val_samples_per_class is not None:
        config.setdefault('data', {})['val_samples_per_class'] = args.val_samples_per_class
    if args.init_checkpoint is not None:
        config.setdefault('model', {})['init_checkpoint'] = args.init_checkpoint
    if args.disable_early_stopping:
        config.setdefault('training', {}).setdefault('early_stopping', {})['enabled'] = False
    config.setdefault('model', {})['backbone'] = args.backbone

    run_name = build_run_name(args, config)
    exp_dir = Path(args.exp_root) / run_name

    logger.info(f"真实监督上限实验目录: {exp_dir}")
    logger.info(f"数据根目录: {args.data_root}")
    if args.disable_early_stopping:
        logger.info('已通过命令行禁用 early stopping，将训练到指定 epochs')

    trainer = RealSupervisedTrainer(config=config, exp_dir=str(exp_dir))
    trainer.run(
        data_root=args.data_root,
        num_epochs=config.get('training', {}).get('epochs', 40),
        backbone=args.backbone,
        val_samples_per_class=config.get('data', {}).get('val_samples_per_class', 6),
        split_seed=config.get('data', {}).get('split_seed', 42),
        seed=config.get('experiment', {}).get('seed', 42),
        init_checkpoint=config.get('model', {}).get('init_checkpoint'),
        max_real_samples_per_class=args.max_real_samples_per_class,
        max_test_samples_per_class=args.max_test_samples_per_class,
    )


if __name__ == '__main__':
    main()
