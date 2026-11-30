#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""FixMatch Class-aware Threshold 诊断 smoke test。"""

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
from scripts.analysis.fixmatch_class_aware_threshold_diagnostics import run_diagnostics


def main():
    tmp_dir = Path(tempfile.mkdtemp(prefix='fixmatch_cat_diag_smoke_'))
    checkpoint_path = tmp_dir / 'random_densenet121.pth'
    run_dir = tmp_dir / 'run'
    (run_dir / 'logs').mkdir(parents=True, exist_ok=True)

    model = Classifier(backbone_name='densenet121', num_classes=4, pretrained=False)
    torch.save({'model_state_dict': model.state_dict()}, checkpoint_path)

    (run_dir / 'logs' / 'fixmatch_epoch_stats.csv').write_text(
        'epoch,lambda_u,train_loss,supervised_acc,source_loss,target_labeled_loss,unlabeled_loss,pseudo_keep_rate,pseudo_selected,pseudo_total,'
        'cat_share_delamination,cat_tau_delamination,cat_share_void,cat_tau_void,cat_share_honeycomb,cat_tau_honeycomb,cat_share_dense,cat_tau_dense\n'
        '1,1.0,1.0,0.5,0.5,0.5,0.1,0.1,1.0,2.0,0.24,0.92,0.26,0.98,0.25,0.96,0.25,0.93\n',
        encoding='utf-8',
    )

    args = SimpleNamespace(
        config=str(PROJECT_ROOT / 'configs' / 'fixmatch_class_aware_threshold.yaml'),
        data_root=str(PROJECT_ROOT),
        checkpoint=str(checkpoint_path),
        run_dir=str(run_dir),
        exp_root=str(tmp_dir / 'experiments'),
        run_name='smoke',
        backbone='densenet121',
        device='cpu',
        batch_size=4,
        num_workers=0,
        seed=7,
        thresholds='0.5,0.95',
        max_proxy_samples_per_class=1,
        max_unlabeled_samples=4,
    )

    try:
        summary = run_diagnostics(args)
        out_dir = Path(args.exp_root) / args.run_name
        assert summary['setup']['proxy_samples'] == 4
        assert (out_dir / 'summary.json').exists()
        assert (out_dir / 'proxy_predictions.csv').exists()
        assert (out_dir / 'unlabeled_predictions.csv').exists()
        assert (out_dir / 'proxy_selected_distribution_fixed_vs_classaware.png').exists()
        print('[OK] FixMatch Class-aware Threshold diagnostics smoke test passed')
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == '__main__':
    main()
