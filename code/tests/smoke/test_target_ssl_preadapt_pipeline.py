#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Target SSL pre-adaptation 少样本 smoke test。

只验证：
    - 真实域双视图 SSL 数据流
    - 训练日志与 split manifest 落盘
    - best_backbone.pth 可正常产出
"""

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

from training.target_ssl_trainer import TargetSSLTrainer


def main():
    config_path = PROJECT_ROOT / 'configs' / 'target_ssl_preadapt.yaml'
    with open(config_path, 'r') as f:
        config = deepcopy(yaml.safe_load(f))

    config['experiment']['name'] = 'target_ssl_preadapt_smoke'
    config['experiment']['seed'] = 7
    config['model']['backbone'] = 'densenet121'
    config['model']['init_checkpoint'] = ''
    config['training']['epochs'] = 1
    config['training']['batch_size'] = 2
    config['training']['num_workers'] = 0
    config['training']['early_stopping']['patience'] = 1
    config['training']['reproducibility']['force_num_workers_zero'] = True
    config['target_ssl']['val_ratio'] = 0.2
    config['target_ssl']['preload_raw'] = True

    tmp_dir = Path(tempfile.mkdtemp(prefix='target_ssl_smoke_'))
    try:
        trainer = TargetSSLTrainer(config=config, exp_dir=str(tmp_dir))
        result = trainer.run(
            data_root=str(PROJECT_ROOT),
            num_epochs=1,
            backbone='densenet121',
            val_ratio=0.2,
            seed=7,
            init_checkpoint='',
            max_labeled_samples=8,
            max_unlabeled_samples=8,
        )

        assert len(result['train_indices']) > 0
        assert len(result['val_indices']) > 0
        assert (tmp_dir / 'split_manifest.json').exists()
        assert (tmp_dir / 'summary.json').exists()
        assert (tmp_dir / 'logs' / 'target_ssl_epoch_stats.csv').exists()
        assert (tmp_dir / 'checkpoints' / 'best_backbone.pth').exists()
        assert (tmp_dir / 'checkpoints' / 'last_backbone.pth').exists()

        with open(tmp_dir / 'summary.json', 'r') as f:
            summary = json.load(f)
        assert 'best_backbone_path' in summary['artifacts']

        print('[OK] Target SSL pre-adaptation smoke test passed')
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == '__main__':
    main()
