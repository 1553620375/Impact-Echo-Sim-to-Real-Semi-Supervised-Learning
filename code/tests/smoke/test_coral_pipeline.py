#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CORAL 少样本 smoke test。"""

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

from training.coral_trainer import CoralTrainer


def main():
    config_path = PROJECT_ROOT / 'configs' / 'coral.yaml'
    with open(config_path, 'r') as f:
        config = deepcopy(yaml.safe_load(f))

    config['experiment']['name'] = 'coral_smoke'
    config['experiment']['seed'] = 7
    config['model']['backbone'] = 'densenet121'
    config['model']['pretrained'] = False
    config['model']['init_checkpoint'] = ''
    config['training']['epochs'] = 1
    config['training']['batch_size'] = 2
    config['training']['num_workers'] = 0
    config['training']['early_stopping']['enabled'] = False
    config['data']['n_labeled_per_class'] = 2
    config['data']['val_samples_per_class'] = 1
    config['domain_adaptation']['warmup_epochs'] = 1
    config['cache']['root_dir'] = 'dataset_cache'
    config['cache']['namespace'] = 'coral_smoke'

    tmp_dir = Path(tempfile.mkdtemp(prefix='coral_smoke_'))
    try:
        config['cache']['root_dir'] = str(tmp_dir / 'dataset_cache')
        trainer = CoralTrainer(config=config, exp_dir=str(tmp_dir))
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
        )

        assert len(result['train_indices']) == 8
        assert len(result['val_indices']) == 4
        assert result['source_indices'] is not None and len(result['source_indices']) == 8
        assert (tmp_dir / 'split_manifest.json').exists()
        assert (tmp_dir / 'summary.json').exists()
        assert (tmp_dir / 'logs' / 'coral_epoch_stats.csv').exists()
        assert (tmp_dir / 'evaluation' / 'metrics.json').exists()
        assert (tmp_dir / 'evaluation' / 'boundary_metrics.json').exists()
        assert (tmp_dir / 'evaluation' / 'test_predictions.csv').exists()

        print('[OK] CORAL smoke test passed')
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == '__main__':
    main()
