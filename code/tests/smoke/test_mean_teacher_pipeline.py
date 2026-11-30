#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Mean Teacher 少样本 smoke test。

只验证：
    - Ds / Dt^l / Dt^u 三路数据流
    - Mean Teacher 损失、EMA 与 warm-up 主流程
    - 结果文件输出结构
"""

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

from training.mean_teacher_trainer import MeanTeacherTrainer


def main():
    config_path = PROJECT_ROOT / 'configs' / 'mean_teacher.yaml'
    with open(config_path, 'r') as f:
        config = deepcopy(yaml.safe_load(f))

    config['experiment']['name'] = 'mean_teacher_smoke'
    config['experiment']['seed'] = 7
    config['model']['backbone'] = 'densenet121'
    config['model']['pretrained'] = False
    config['model']['init_checkpoint'] = ''
    config['training']['epochs'] = 1
    config['training']['batch_size_source'] = 2
    config['training']['batch_size_labeled'] = 2
    config['training']['batch_size_unlabeled'] = 2
    config['training']['num_workers'] = 0
    config['training']['early_stopping']['patience'] = 1
    config['training']['early_stopping']['monitor'] = 'val_f1'
    config['data']['n_labeled_per_class'] = 2
    config['data']['val_samples_per_class'] = 1
    config['semi_supervised']['warmup_epochs'] = 1

    tmp_dir = Path(tempfile.mkdtemp(prefix='mean_teacher_smoke_'))
    try:
        config['cache']['root_dir'] = str(tmp_dir / 'dataset_cache')
        trainer = MeanTeacherTrainer(config=config, exp_dir=str(tmp_dir))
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
        assert len(result['val_indices']) == 4
        assert result['source_indices'] is not None and len(result['source_indices']) == 8
        assert result['unlabeled_indices'] is not None and len(result['unlabeled_indices']) == 4
        assert (tmp_dir / 'split_manifest.json').exists()
        assert (tmp_dir / 'summary.json').exists()
        assert (tmp_dir / 'logs' / 'mean_teacher_epoch_stats.csv').exists()
        assert (tmp_dir / 'evaluation' / 'metrics.json').exists()
        assert (tmp_dir / 'evaluation' / 'boundary_metrics.json').exists()
        assert (tmp_dir / 'evaluation' / 'test_predictions.csv').exists()

        print('[OK] Mean Teacher smoke test passed')
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == '__main__':
    main()
