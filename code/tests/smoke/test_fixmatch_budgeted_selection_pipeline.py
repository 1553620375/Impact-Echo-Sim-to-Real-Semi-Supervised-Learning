#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FixMatch + Budgeted Pseudo-label Selection 少样本 smoke test。

只验证：
    - 预算化伪标签选择可正确接入 FixMatch 主流程
    - 预算前后统计字段完整
    - summary 与日志中可见预算配置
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
    config_path = PROJECT_ROOT / 'configs' / 'fixmatch_budgeted_selection.yaml'
    with open(config_path, 'r') as f:
        config = deepcopy(yaml.safe_load(f))

    config['experiment']['name'] = 'fixmatch_budgeted_selection_smoke'
    config['experiment']['seed'] = 7
    config['model']['backbone'] = 'densenet121'
    config['model']['pretrained'] = False
    config['model']['init_checkpoint'] = ''
    config['training']['epochs'] = 1
    config['training']['batch_size_source'] = 2
    config['training']['batch_size_labeled'] = 2
    config['training']['batch_size_unlabeled'] = 2
    config['training']['num_workers'] = 0
    config['training']['checkpoint_selection']['start_epoch'] = 1
    config['training']['early_stopping']['patience'] = 1
    config['training']['early_stopping']['monitor'] = 'val_f1'
    config['data']['n_labeled_per_class'] = 2
    config['data']['val_samples_per_class'] = 1
    config['semi_supervised']['warmup_epochs'] = 1
    config['semi_supervised']['calibration_aware_selection']['selection_threshold'] = 0.0
    config['semi_supervised']['calibration_aware_selection']['entropy_weight'] = 0.0
    config['semi_supervised']['calibration_aware_selection']['margin_weight'] = 0.0
    config['semi_supervised']['calibration_aware_selection']['budgeted_selection']['budget_ratio'] = 0.5
    config['semi_supervised']['calibration_aware_selection']['budgeted_selection']['min_kept'] = 1

    tmp_dir = Path(tempfile.mkdtemp(prefix='fixmatch_budget_smoke_'))
    try:
        config['cache']['root_dir'] = str(tmp_dir / 'dataset_cache')
        trainer = FixMatchTrainer(config=config, exp_dir=str(tmp_dir))
        result = trainer.run(
            data_root=str(PROJECT_ROOT),
            num_epochs=1,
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

        assert len(result['train_indices']) == 8
        assert (tmp_dir / 'summary.json').exists()
        assert (tmp_dir / 'logs' / 'fixmatch_epoch_stats.csv').exists()

        with open(tmp_dir / 'summary.json', 'r') as f:
            summary = json.load(f)
        assert summary['fixmatch']['budgeted_selection']['enabled'] is True
        assert summary['fixmatch']['budgeted_selection']['budget_ratio'] == 0.5

        with open(tmp_dir / 'logs' / 'fixmatch_epoch_stats.csv', 'r', newline='') as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 1
        row = rows[0]
        assert 'pseudo_pre_budget_selected' in row
        assert 'pseudo_post_budget_selected' in row
        assert 'pseudo_budget_keep_rate' in row
        assert 'pseudo_budget_cap' in row
        assert 'pseudo_budget_applied' in row
        assert 'pseudo_pre_budget_mean_selection_score' in row
        assert 'pseudo_post_budget_mean_selection_score' in row
        assert float(row['pseudo_pre_budget_selected']) >= float(row['pseudo_post_budget_selected'])
        assert int(float(row['pseudo_budget_applied'])) == 1

        print('[OK] FixMatch + Budgeted Pseudo-label Selection smoke test passed')
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == '__main__':
    main()
