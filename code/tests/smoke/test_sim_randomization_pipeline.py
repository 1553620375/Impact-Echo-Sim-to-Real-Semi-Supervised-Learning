#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Simulation Randomization Lite 少样本 smoke test。

只验证：
    - 模拟域信号随机化可接入 source pretrain 数据流
    - source pretrain 主流程不被破坏
    - best_f1 checkpoint 正常落盘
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

from training.source_pretrain_trainer import SourcePretrainTrainer


def main():
    config_path = PROJECT_ROOT / 'configs' / 'source_pretrain_randomization_lite.yaml'
    with open(config_path, 'r') as f:
        config = deepcopy(yaml.safe_load(f))

    config['experiment']['name'] = 'source_pretrain_randomization_lite_smoke'
    config['experiment']['seed'] = 7
    config['model']['backbone'] = 'densenet121'
    config['model']['pretrained'] = False
    config['training']['epochs'] = 1
    config['training']['batch_size'] = 2
    config['training']['num_workers'] = 0
    config['training']['early_stopping']['patience'] = 1

    tmp_dir = Path(tempfile.mkdtemp(prefix='sim_randomization_smoke_'))
    try:
        config['cache']['root_dir'] = str(tmp_dir / 'dataset_cache')
        trainer = SourcePretrainTrainer(config=config, exp_dir=str(tmp_dir))
        result = trainer.run(
            data_root=str(PROJECT_ROOT),
            num_epochs=1,
            backbone='densenet121',
            val_ratio=0.2,
            seed=7,
            max_train_samples_per_class=6,
        )

        assert len(result['train_indices']) > 0
        assert len(result['val_indices']) > 0
        assert Path(result['best_ckpt']).exists()
        assert (tmp_dir / 'split_manifest.json').exists()
        assert (tmp_dir / 'summary.json').exists()
        assert (tmp_dir / 'checkpoints' / 'best_f1.pth').exists()

        print('[OK] Simulation Randomization Lite smoke test passed')
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == '__main__':
    main()
