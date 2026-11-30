#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FixMatch + Dynamic Select Schedule 少样本 smoke test。

只验证：
    - hardest-class schedule 可按 epoch 正确切换
    - 日志中可记录每个 epoch 的运行阈值和启用状态
    - summary 中可见 schedule 配置
"""

import csv
import json
import shutil
import sys
import tempfile
from copy import deepcopy
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CODE_ROOT = PROJECT_ROOT / 'code'
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from training.fixmatch_trainer import FixMatchTrainer


def main():
    config_path = PROJECT_ROOT / 'configs' / 'fixmatch_dynamic_select_schedule.yaml'
    with open(config_path, 'r') as f:
        config = deepcopy(yaml.safe_load(f))

    config['experiment']['name'] = 'fixmatch_dynamic_schedule_smoke'
    config['experiment']['seed'] = 7
    config['model']['backbone'] = 'densenet121'
    config['model']['pretrained'] = False
    config['model']['init_checkpoint'] = ''
    config['training']['epochs'] = 2
    config['training']['batch_size_source'] = 2
    config['training']['batch_size_labeled'] = 2
    config['training']['batch_size_unlabeled'] = 2
    config['training']['num_workers'] = 0
    config['training']['checkpoint_selection']['start_epoch'] = 1
    config['training']['early_stopping']['enabled'] = False
    config['data']['n_labeled_per_class'] = 2
    config['data']['val_samples_per_class'] = 1
    config['semi_supervised']['warmup_epochs'] = 1
    config['semi_supervised']['confidence_threshold'] = 1.1
    hard_cfg = config['semi_supervised']['hardest_class_targeted_selection']
    hard_cfg['confidence_threshold'] = 0.0
    hard_cfg['margin_threshold'] = 0.0
    hard_cfg['budget_ratio'] = 0.5
    hard_cfg['start_epoch'] = 2
    hard_cfg['schedule'] = [
        {
            'start_epoch': 1,
            'end_epoch': 1,
            'enabled': False,
        },
        {
            'start_epoch': 2,
            'end_epoch': 2,
            'enabled': True,
            'confidence_threshold': 0.0,
            'margin_threshold': 0.0,
            'budget_ratio': 0.5,
            'start_epoch': 2,
        },
    ]

    tmp_dir = Path(tempfile.mkdtemp(prefix='fixmatch_dynamic_schedule_smoke_'))
    try:
        config['cache']['root_dir'] = str(tmp_dir / 'dataset_cache')
        trainer = FixMatchTrainer(config=config, exp_dir=str(tmp_dir))
        trainer.run(
            data_root=str(PROJECT_ROOT),
            num_epochs=2,
            backbone='densenet121',
            n_labeled_per_class=2,
            val_samples_per_class=1,
            split_seed=11,
            seed=7,
            init_checkpoint='',
            max_test_samples_per_class=2,
            max_source_samples_per_class=2,
            max_unlabeled_samples=4,
        )

        with open(tmp_dir / 'summary.json', 'r') as f:
            summary = json.load(f)
        hardest_cfg = summary['fixmatch']['hardest_class_targeted_selection']
        assert hardest_cfg['enabled'] is True
        assert isinstance(hardest_cfg['schedule'], list)
        assert len(hardest_cfg['schedule']) == 2

        with open(tmp_dir / 'logs' / 'fixmatch_epoch_stats.csv', 'r', newline='') as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 2
        row1, row2 = rows
        assert int(float(row1['hardest_class_targeted_applied'])) == 0
        assert int(float(row2['hardest_class_targeted_applied'])) == 1
        assert float(row1['hardest_runtime_budget_ratio']) == 0.5
        assert float(row2['hardest_runtime_budget_ratio']) == 0.5
        assert int(float(row1['hardest_runtime_start_epoch'])) == 1
        assert int(float(row2['hardest_runtime_start_epoch'])) == 2

        print('[OK] FixMatch + Dynamic Select Schedule smoke test passed')
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == '__main__':
    main()
