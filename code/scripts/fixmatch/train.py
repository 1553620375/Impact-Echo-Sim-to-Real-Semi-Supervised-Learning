#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""FixMatch 正式训练入口。"""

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
from training.fixmatch_trainer import FixMatchTrainer

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description='FixMatch Training')
    parser.add_argument('--config', type=str, default=str(PROJECT_ROOT / 'configs' / 'fixmatch.yaml'))
    parser.add_argument('--data_root', type=str, default=str(PROJECT_ROOT))
    parser.add_argument('--exp_root', type=str, default=str(PROJECT_ROOT / 'experiments' / '03_fixmatch'))
    parser.add_argument(
        '--backbone',
        type=str,
        default=None,
        choices=BACKBONE_NAMES,
        help='默认使用配置文件中的 model.backbone；传入后覆盖配置。',
    )
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--split_seed', type=int, default=None)
    parser.add_argument('--n_labeled_per_class', type=int, default=None)
    parser.add_argument('--val_samples_per_class', type=int, default=None)
    parser.add_argument('--run_name', type=str, default=None)
    parser.add_argument('--init_checkpoint', type=str, default=None)
    parser.add_argument('--max_test_samples_per_class', type=int, default=None)
    parser.add_argument('--max_source_samples_per_class', type=int, default=None)
    parser.add_argument('--max_unlabeled_samples', type=int, default=None)
    parser.add_argument('--cal_entropy_weight', type=float, default=None)
    parser.add_argument('--cal_margin_weight', type=float, default=None)
    parser.add_argument('--cal_selection_threshold', type=float, default=None)
    parser.add_argument('--proto_weight', type=float, default=None)
    parser.add_argument('--proto_selection_threshold', type=float, default=None)
    parser.add_argument('--proto_target_similarity_threshold', type=float, default=None)
    parser.add_argument('--proto_margin_threshold', type=float, default=None)
    parser.add_argument('--budget_ratio', type=float, default=None)
    parser.add_argument('--budget_min_kept', type=int, default=None)
    parser.add_argument('--dense_budget_ratio', type=float, default=None)
    parser.add_argument('--hardest_confidence_threshold', type=float, default=None)
    parser.add_argument('--hardest_margin_threshold', type=float, default=None)
    parser.add_argument('--hardest_budget_ratio', type=float, default=None)
    parser.add_argument('--hardest_start_epoch', type=int, default=None)
    parser.add_argument('--proto_align_weight', type=float, default=None)
    parser.add_argument(
        '--extra_checkpoint_epochs',
        type=str,
        default=None,
        help='额外保存的 checkpoint epoch 列表，逗号分隔，例如 32,40',
    )
    parser.add_argument(
        '--disable_early_stopping',
        action='store_true',
        help='禁用 early stopping，强制训练到 --epochs 指定轮次',
    )
    parser.add_argument(
        '--dry_run',
        action='store_true',
        help='只打印最终配置和输出目录，不启动训练。',
    )
    return parser.parse_args()


def load_config(config_path: str) -> dict:
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def build_run_name(args, config: dict) -> str:
    if args.run_name:
        return args.run_name
    seed = args.seed if args.seed is not None else config.get('experiment', {}).get('seed', 42)
    k = args.n_labeled_per_class
    if k is None:
        k = config.get('data', {}).get('n_labeled_per_class', 10)
    return f"{args.backbone}_k{k}_seed{seed}"


def main():
    args = parse_args()
    config = deepcopy(load_config(args.config))

    if args.seed is not None:
        config.setdefault('experiment', {})['seed'] = args.seed
    if args.epochs is not None:
        config.setdefault('training', {})['epochs'] = args.epochs
    if args.split_seed is not None:
        config.setdefault('data', {})['split_seed'] = args.split_seed
    if args.n_labeled_per_class is not None:
        config.setdefault('data', {})['n_labeled_per_class'] = args.n_labeled_per_class
    if args.val_samples_per_class is not None:
        config.setdefault('data', {})['val_samples_per_class'] = args.val_samples_per_class
    if args.init_checkpoint is not None:
        config.setdefault('model', {})['init_checkpoint'] = args.init_checkpoint
    if args.cal_entropy_weight is not None:
        cal_cfg = config.setdefault('semi_supervised', {}).setdefault('calibration_aware_selection', {})
        cal_cfg['enabled'] = True
        cal_cfg['entropy_weight'] = float(args.cal_entropy_weight)
    if args.cal_margin_weight is not None:
        cal_cfg = config.setdefault('semi_supervised', {}).setdefault('calibration_aware_selection', {})
        cal_cfg['enabled'] = True
        cal_cfg['margin_weight'] = float(args.cal_margin_weight)
    if args.cal_selection_threshold is not None:
        cal_cfg = config.setdefault('semi_supervised', {}).setdefault('calibration_aware_selection', {})
        cal_cfg['enabled'] = True
        cal_cfg['selection_threshold'] = float(args.cal_selection_threshold)
    if args.proto_weight is not None:
        proto_cfg = config.setdefault('semi_supervised', {}).setdefault('prototype_guided_selection', {})
        proto_cfg['enabled'] = True
        proto_cfg['prototype_weight'] = float(args.proto_weight)
    if args.proto_selection_threshold is not None:
        proto_cfg = config.setdefault('semi_supervised', {}).setdefault('prototype_guided_selection', {})
        proto_cfg['enabled'] = True
        proto_cfg['selection_threshold'] = float(args.proto_selection_threshold)
    if args.proto_target_similarity_threshold is not None:
        proto_cfg = config.setdefault('semi_supervised', {}).setdefault('prototype_guided_selection', {})
        proto_cfg['enabled'] = True
        proto_cfg['target_similarity_threshold'] = float(args.proto_target_similarity_threshold)
    if args.proto_margin_threshold is not None:
        proto_cfg = config.setdefault('semi_supervised', {}).setdefault('prototype_guided_selection', {})
        proto_cfg['enabled'] = True
        proto_cfg['margin_threshold'] = float(args.proto_margin_threshold)
    if args.budget_ratio is not None:
        cal_cfg = config.setdefault('semi_supervised', {}).setdefault('calibration_aware_selection', {})
        cal_cfg['enabled'] = True
        budget_cfg = cal_cfg.setdefault('budgeted_selection', {})
        budget_cfg['enabled'] = True
        budget_cfg['budget_ratio'] = float(args.budget_ratio)
    if args.budget_min_kept is not None:
        cal_cfg = config.setdefault('semi_supervised', {}).setdefault('calibration_aware_selection', {})
        cal_cfg['enabled'] = True
        budget_cfg = cal_cfg.setdefault('budgeted_selection', {})
        budget_cfg['enabled'] = True
        budget_cfg['min_kept'] = int(args.budget_min_kept)
    if args.dense_budget_ratio is not None:
        cal_cfg = config.setdefault('semi_supervised', {}).setdefault('calibration_aware_selection', {})
        cal_cfg['enabled'] = True
        budget_cfg = cal_cfg.setdefault('budgeted_selection', {})
        budget_cfg['enabled'] = True
        dense_cfg = budget_cfg.setdefault('dense_capped_selection', {})
        dense_cfg['enabled'] = True
        dense_cfg['dense_budget_ratio'] = float(args.dense_budget_ratio)
    if (
        args.hardest_confidence_threshold is not None
        or args.hardest_margin_threshold is not None
        or args.hardest_budget_ratio is not None
        or args.hardest_start_epoch is not None
    ):
        hard_cfg = config.setdefault('semi_supervised', {}).setdefault('hardest_class_targeted_selection', {})
        hard_cfg['enabled'] = True
        if args.hardest_confidence_threshold is not None:
            hard_cfg['confidence_threshold'] = float(args.hardest_confidence_threshold)
        if args.hardest_margin_threshold is not None:
            hard_cfg['margin_threshold'] = float(args.hardest_margin_threshold)
        if args.hardest_budget_ratio is not None:
            hard_cfg['budget_ratio'] = float(args.hardest_budget_ratio)
        if args.hardest_start_epoch is not None:
            hard_cfg['start_epoch'] = int(args.hardest_start_epoch)
    if args.proto_align_weight is not None:
        proto_align_cfg = config.setdefault('semi_supervised', {}).setdefault('prototype_alignment', {})
        proto_align_cfg['enabled'] = True
        proto_align_cfg['lambda_proto'] = float(args.proto_align_weight)
    if args.extra_checkpoint_epochs is not None:
        ckpt_cfg = config.setdefault('training', {}).setdefault('checkpoint_selection', {})
        extra_epochs = []
        for item in str(args.extra_checkpoint_epochs).split(','):
            item = item.strip()
            if item:
                extra_epochs.append(int(item))
        ckpt_cfg['extra_save_epochs'] = extra_epochs
    if args.disable_early_stopping:
        config.setdefault('training', {}).setdefault('early_stopping', {})['enabled'] = False
    if args.backbone is None:
        args.backbone = config.get('model', {}).get('backbone', 'resnet50')
    config.setdefault('model', {})['backbone'] = args.backbone

    run_name = build_run_name(args, config)
    cache_cfg = config.setdefault('cache', {})
    if cache_cfg.get('enabled', True) and run_name:
        base_namespace = cache_cfg.get('namespace', 'fixmatch')
        cache_cfg['namespace'] = f"{base_namespace}/{run_name}"
    exp_dir = Path(args.exp_root) / run_name

    logger.info(f"FixMatch 实验目录: {exp_dir}")
    logger.info(f"数据根目录: {args.data_root}")
    if args.disable_early_stopping:
        logger.info('已通过命令行禁用 early stopping，将训练到指定 epochs')
    if args.dry_run:
        semi_cfg = config.get('semi_supervised', {})
        cal_cfg = semi_cfg.get('calibration_aware_selection', {})
        budget_cfg = cal_cfg.get('budgeted_selection', {})
        dense_cfg = budget_cfg.get('dense_capped_selection', {})
        logger.info(
            'Dry run | '
            f"backbone={config.get('model', {}).get('backbone')} | "
            f"epochs={config.get('training', {}).get('epochs')} | "
            f"seed={config.get('experiment', {}).get('seed')} | "
            f"split_seed={config.get('data', {}).get('split_seed')} | "
            f"K={config.get('data', {}).get('n_labeled_per_class')} | "
            f"val_samples_per_class={config.get('data', {}).get('val_samples_per_class')} | "
            f"init_checkpoint={config.get('model', {}).get('init_checkpoint')} | "
            f"cache_namespace={config.get('cache', {}).get('namespace')} | "
            f"confidence_threshold={semi_cfg.get('confidence_threshold')} | "
            f"calibration_aware_enabled={cal_cfg.get('enabled', False)} | "
            f"budgeted_enabled={budget_cfg.get('enabled', False)} | "
            f"dense_capped_enabled={dense_cfg.get('enabled', False)} | "
            f"class_aware_enabled={semi_cfg.get('class_aware_threshold', {}).get('enabled', False)} | "
            f"distribution_alignment_enabled={semi_cfg.get('distribution_alignment', {}).get('enabled', False)} | "
            f"prototype_guided_enabled={semi_cfg.get('prototype_guided_selection', {}).get('enabled', False)} | "
            f"hardest_class_enabled={semi_cfg.get('hardest_class_targeted_selection', {}).get('enabled', False)} | "
            f"batch_size_source={config.get('training', {}).get('batch_size_source')} | "
            f"batch_size_labeled={config.get('training', {}).get('batch_size_labeled')} | "
            f"batch_size_unlabeled={config.get('training', {}).get('batch_size_unlabeled')} | "
            f"eval_batch_size={config.get('training', {}).get('eval_batch_size')} | "
            f"num_workers={config.get('training', {}).get('num_workers')} | "
            f"prefetch_factor={config.get('training', {}).get('dataloader', {}).get('prefetch_factor')}"
        )
        return
    if (
        args.cal_entropy_weight is not None
        or args.cal_margin_weight is not None
        or args.cal_selection_threshold is not None
        or args.proto_weight is not None
        or args.proto_selection_threshold is not None
        or args.proto_target_similarity_threshold is not None
        or args.proto_margin_threshold is not None
        or args.budget_ratio is not None
        or args.budget_min_kept is not None
        or args.dense_budget_ratio is not None
        or args.hardest_confidence_threshold is not None
        or args.hardest_margin_threshold is not None
        or args.hardest_budget_ratio is not None
        or args.hardest_start_epoch is not None
        or args.proto_align_weight is not None
        or args.extra_checkpoint_epochs is not None
    ):
        cal_cfg = config.get('semi_supervised', {}).get('calibration_aware_selection', {})
        proto_cfg = config.get('semi_supervised', {}).get('prototype_guided_selection', {})
        budget_cfg = cal_cfg.get('budgeted_selection', {})
        dense_cfg = budget_cfg.get('dense_capped_selection', {})
        hard_cfg = config.get('semi_supervised', {}).get('hardest_class_targeted_selection', {})
        proto_align_cfg = config.get('semi_supervised', {}).get('prototype_alignment', {})
        logger.info(
            '命令行覆盖 Selection 配置 | '
            f"entropy_weight={cal_cfg.get('entropy_weight', 0.0)} | "
            f"margin_weight={cal_cfg.get('margin_weight', 0.0)} | "
            f"selection_threshold={cal_cfg.get('selection_threshold', config.get('semi_supervised', {}).get('confidence_threshold', 0.95))} | "
            f"proto_enabled={proto_cfg.get('enabled', False)} | "
            f"proto_weight={proto_cfg.get('prototype_weight', 0.0)} | "
            f"proto_selection_threshold={proto_cfg.get('selection_threshold', config.get('semi_supervised', {}).get('confidence_threshold', 0.95))} | "
            f"proto_target_similarity_threshold={proto_cfg.get('target_similarity_threshold', None)} | "
            f"proto_margin_threshold={proto_cfg.get('margin_threshold', None)} | "
            f"budget_enabled={budget_cfg.get('enabled', False)} | "
            f"budget_ratio={budget_cfg.get('budget_ratio', 1.0)} | "
            f"budget_min_kept={budget_cfg.get('min_kept', 1)} | "
            f"dense_capped_enabled={dense_cfg.get('enabled', False)} | "
            f"dense_budget_ratio={dense_cfg.get('dense_budget_ratio', 1.0)} | "
            f"hardest_enabled={hard_cfg.get('enabled', False)} | "
            f"hardest_confidence_threshold={hard_cfg.get('confidence_threshold', None)} | "
            f"hardest_margin_threshold={hard_cfg.get('margin_threshold', None)} | "
            f"hardest_budget_ratio={hard_cfg.get('budget_ratio', None)} | "
            f"hardest_start_epoch={hard_cfg.get('start_epoch', None)} | "
            f"proto_align_enabled={proto_align_cfg.get('enabled', False)} | "
            f"proto_align_weight={proto_align_cfg.get('lambda_proto', None)} | "
            f"extra_checkpoint_epochs={config.get('training', {}).get('checkpoint_selection', {}).get('extra_save_epochs', [])}"
        )

    trainer = FixMatchTrainer(config=config, exp_dir=str(exp_dir))
    trainer.run(
        data_root=args.data_root,
        num_epochs=config.get('training', {}).get('epochs', 40),
        backbone=args.backbone,
        n_labeled_per_class=config.get('data', {}).get('n_labeled_per_class', 10),
        val_samples_per_class=config.get('data', {}).get('val_samples_per_class', 6),
        split_seed=config.get('data', {}).get('split_seed', 42),
        seed=config.get('experiment', {}).get('seed', 42),
        init_checkpoint=config.get('model', {}).get('init_checkpoint'),
        max_test_samples_per_class=args.max_test_samples_per_class,
        max_source_samples_per_class=args.max_source_samples_per_class,
        max_unlabeled_samples=args.max_unlabeled_samples,
    )


if __name__ == '__main__':
    main()
