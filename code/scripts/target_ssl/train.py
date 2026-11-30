#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Target SSL pre-adaptation 训练入口。"""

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
from training.target_ssl_trainer import TargetSSLTrainer

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description='Target SSL Pre-adaptation Training')
    parser.add_argument('--config', type=str, default=str(PROJECT_ROOT / 'configs' / 'target_ssl_preadapt.yaml'))
    parser.add_argument('--data_root', type=str, default=str(PROJECT_ROOT))
    parser.add_argument('--exp_root', type=str, default=str(PROJECT_ROOT / 'experiments' / '17_target_ssl_preadapt'))
    parser.add_argument('--backbone', type=str, default='resnet50', choices=BACKBONE_NAMES)
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--run_name', type=str, default=None)
    parser.add_argument('--val_ratio', type=float, default=None)
    parser.add_argument('--init_checkpoint', type=str, default=None)
    parser.add_argument('--max_labeled_samples', type=int, default=None)
    parser.add_argument('--max_unlabeled_samples', type=int, default=None)
    return parser.parse_args()


def load_config(config_path: str) -> dict:
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def build_run_name(args, config: dict) -> str:
    if args.run_name:
        return args.run_name
    seed = args.seed if args.seed is not None else config.get('experiment', {}).get('seed', 42)
    return f"{args.backbone}_seed{seed}"


def main():
    args = parse_args()
    config = deepcopy(load_config(args.config))

    if args.seed is not None:
        config.setdefault('experiment', {})['seed'] = args.seed
    if args.epochs is not None:
        config.setdefault('training', {})['epochs'] = args.epochs
    if args.val_ratio is not None:
        config.setdefault('target_ssl', {})['val_ratio'] = args.val_ratio
    if args.init_checkpoint is not None:
        config.setdefault('model', {})['init_checkpoint'] = args.init_checkpoint
    config.setdefault('model', {})['backbone'] = args.backbone

    run_name = build_run_name(args, config)
    exp_dir = Path(args.exp_root) / run_name

    logger.info(f"Target SSL 实验目录: {exp_dir}")
    logger.info(f"数据根目录: {args.data_root}")

    trainer = TargetSSLTrainer(config=config, exp_dir=str(exp_dir))
    trainer.run(
        data_root=args.data_root,
        num_epochs=config.get('training', {}).get('epochs', 40),
        backbone=args.backbone,
        val_ratio=float(config.get('target_ssl', {}).get('val_ratio', 0.1)),
        seed=config.get('experiment', {}).get('seed', 42),
        init_checkpoint=config.get('model', {}).get('init_checkpoint'),
        max_labeled_samples=args.max_labeled_samples,
        max_unlabeled_samples=args.max_unlabeled_samples,
    )


if __name__ == '__main__':
    main()
