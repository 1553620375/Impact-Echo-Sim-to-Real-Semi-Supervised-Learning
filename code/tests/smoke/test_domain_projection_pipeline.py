#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
域投影与域距离分析 smoke test。

只验证：
    - 原始图像与 checkpoint 特征可成功导出
    - MMD / CORAL / 域分类准确率可正常计算
    - 投影图、CSV、summary.json 正常落盘
"""

import shutil
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CODE_ROOT = PROJECT_ROOT / 'code'
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from models.backbones import Classifier
from scripts.analysis.domain_projection import run_domain_projection


def main():
    tmp_dir = Path(tempfile.mkdtemp(prefix='domain_projection_smoke_'))
    checkpoint_path = tmp_dir / 'random_densenet121.pth'

    model = Classifier(backbone_name='densenet121', num_classes=4, pretrained=False)
    torch.save({'model_state_dict': model.state_dict()}, checkpoint_path)

    args = SimpleNamespace(
        config=str(PROJECT_ROOT / 'configs' / 'fixmatch.yaml'),
        data_root=str(PROJECT_ROOT),
        exp_root=str(tmp_dir / 'experiments'),
        run_name='smoke',
        backbone='densenet121',
        seed=7,
        samples_per_class=1,
        raw_pca_dim=8,
        batch_size=4,
        num_workers=0,
        device='cpu',
        source_checkpoint=str(checkpoint_path),
        finetune_checkpoint=str(checkpoint_path),
        fixmatch_checkpoint=str(checkpoint_path),
        skip_raw=False,
    )

    try:
        summary = run_domain_projection(args)
        out_dir = Path(args.exp_root) / args.run_name

        assert summary['setup']['samples_per_class'] == 1
        assert (out_dir / 'summary.json').exists()
        assert (out_dir / 'comparison.csv').exists()
        assert (out_dir / 'raw_input' / 'metrics.json').exists()
        assert (out_dir / 'source_init' / 'pca_projection.png').exists()
        assert (out_dir / 'finetune_k5_seed42' / 'tsne_embeddings.csv').exists()
        assert (out_dir / 'fixmatch_k5_seed42' / 'metrics.json').exists()

        print('[OK] domain projection smoke test passed')
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == '__main__':
    main()
