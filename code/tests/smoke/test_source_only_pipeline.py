#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Source-only 少样本 smoke test。

只验证：
    - 数据加载
    - 训练/验证/测试主流程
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

from training.source_trainer import SourceOnlyTrainer


def main():
    config_path = PROJECT_ROOT / 'configs' / 'source_only.yaml'
    with open(config_path, 'r') as f:
        config = deepcopy(yaml.safe_load(f))

    config['experiment']['name'] = 'source_only_smoke'
    config['experiment']['seed'] = 7
    config['model']['backbone'] = 'densenet121'
    config['model']['pretrained'] = False
    config['training']['epochs'] = 1
    config['training']['batch_size'] = 2
    config['training']['num_workers'] = 0
    config['training']['early_stopping']['patience'] = 1

    tmp_dir = Path(tempfile.mkdtemp(prefix='source_only_smoke_'))
    try:
        config['cache']['root_dir'] = str(tmp_dir / 'dataset_cache')
        trainer = SourceOnlyTrainer(config=config, exp_dir=str(tmp_dir))
        fold_results, fold_test_results = trainer.run(
            data_root=str(PROJECT_ROOT),
            num_epochs=1,
            backbone='densenet121',
            n_folds=2,
            seed=7,
            max_train_samples_per_class=4,
            max_test_samples_per_class=2,
        )

        assert len(fold_results) == 2
        assert len(fold_test_results) == 2
        assert (tmp_dir / 'fold_results.csv').exists()
        assert (tmp_dir / 'fold_test_results.csv').exists()
        assert (tmp_dir / 'test_summary.json').exists()
        assert (tmp_dir / 'fold_0' / 'evaluation' / 'metrics.json').exists()
        assert (tmp_dir / 'fold_0' / 'evaluation' / 'boundary_metrics.json').exists()

        print('[OK] Source-only smoke test passed')
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == '__main__':
    main()
