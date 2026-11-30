#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FixMatch + Late Hardest-Class + Mild Dense Cap 少样本 smoke test。

只验证：
    - Dense cap 与 hardest-class late schedule 可同时接入
    - summary 中同时保留两套配置
    - epoch 统计字段完整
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
    config_path = PROJECT_ROOT / 'configs' / 'fixmatch_late_hardest_mild_densecap.yaml'
    with open(config_path, 'r') as f:
        config = deepcopy(yaml.safe_load(f))

    config['experiment']['name'] = 'fixmatch_late_hardest_mild_densecap_smoke'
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
    config['semi_supervised']['calibration_aware_selection']['budgeted_selection']['dense_capped_selection']['dense_budget_ratio'] = 0.5
    config['semi_supervised']['hardest_class_targeted_selection']['schedule'] = [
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
        },
    ]
    config['semi_supervised']['hardest_class_targeted_selection']['start_epoch'] = 2
    config['semi_supervised']['hardest_class_targeted_selection']['confidence_threshold'] = 0.0
    config['semi_supervised']['hardest_class_targeted_selection']['margin_threshold'] = 0.0
    config['semi_supervised']['hardest_class_targeted_selection']['budget_ratio'] = 0.5

    tmp_dir = Path(tempfile.mkdtemp(prefix='fixmatch_late_hardest_densecap_smoke_'))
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
        assert summary['fixmatch']['budgeted_selection']['dense_capped_selection']['enabled'] is True
        assert summary['fixmatch']['hardest_class_targeted_selection']['enabled'] is True

        with open(tmp_dir / 'logs' / 'fixmatch_epoch_stats.csv', 'r', newline='') as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 2
        row1, row2 = rows
        assert 'pseudo_dense_capped_applied' in row1
        assert 'hardest_class_targeted_applied' in row1
        assert 'hardest_runtime_budget_ratio' in row2
        assert int(float(row1['hardest_class_targeted_applied'])) == 0
        assert int(float(row2['hardest_class_targeted_applied'])) == 1
        assert int(float(row1['pseudo_dense_capped_applied'])) == 1
        assert int(float(row2['pseudo_dense_capped_applied'])) == 1

        print('[OK] FixMatch + Late Hardest-Class + Mild Dense Cap smoke test passed')
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == '__main__':
    main()
