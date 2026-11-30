#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FixMatch + Hardest-Class Targeted Selection 少样本 smoke test。

只验证：
    - hardest-class supplement lane 可正确接入 FixMatch 主流程
    - summary 与日志中可见 hardest-class 配置
    - epoch 级统计字段完整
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
    config_path = PROJECT_ROOT / 'configs' / 'fixmatch_hardest_class_targeted_selection.yaml'
    with open(config_path, 'r') as f:
        config = deepcopy(yaml.safe_load(f))

    config['experiment']['name'] = 'fixmatch_hardest_class_targeted_selection_smoke'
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
    config['semi_supervised']['confidence_threshold'] = 1.1
    config['semi_supervised']['hardest_class_targeted_selection']['confidence_threshold'] = 0.0
    config['semi_supervised']['hardest_class_targeted_selection']['margin_threshold'] = 0.0
    config['semi_supervised']['hardest_class_targeted_selection']['budget_ratio'] = 0.5
    config['semi_supervised']['hardest_class_targeted_selection']['start_epoch'] = 1

    tmp_dir = Path(tempfile.mkdtemp(prefix='fixmatch_hardest_smoke_'))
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
        hardest_cfg = summary['fixmatch']['hardest_class_targeted_selection']
        assert hardest_cfg['enabled'] is True
        assert hardest_cfg['class_name'] == 'Honeycomb'
        assert hardest_cfg['budget_ratio'] == 0.5
        assert hardest_cfg['start_epoch'] == 1

        with open(tmp_dir / 'logs' / 'fixmatch_epoch_stats.csv', 'r', newline='') as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 1
        row = rows[0]
        assert 'hardest_budget_cap' in row
        assert 'hardest_candidate_count' in row
        assert 'hardest_selected_count' in row
        assert 'hardest_selected_margin_mean' in row
        assert 'hardest_class_targeted_applied' in row
        assert int(float(row['hardest_class_targeted_applied'])) == 1

        print('[OK] FixMatch + Hardest-Class Targeted Selection smoke test passed')
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == '__main__':
    main()
