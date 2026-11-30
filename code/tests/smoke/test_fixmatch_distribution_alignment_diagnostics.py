#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""FixMatch Distribution Alignment 诊断 smoke test。"""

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
from scripts.analysis.fixmatch_distribution_alignment_diagnostics import run_diagnostics


def main():
    tmp_dir = Path(tempfile.mkdtemp(prefix='fixmatch_da_diag_smoke_'))
    checkpoint_path = tmp_dir / 'random_densenet121.pth'
    run_dir = tmp_dir / 'run'
    (run_dir / 'logs').mkdir(parents=True, exist_ok=True)

    model = Classifier(backbone_name='densenet121', num_classes=4, pretrained=False)
    torch.save({'model_state_dict': model.state_dict()}, checkpoint_path)

    (run_dir / 'logs' / 'fixmatch_epoch_stats.csv').write_text(
        'epoch,lambda_u,train_loss,supervised_acc,source_loss,target_labeled_loss,unlabeled_loss,pseudo_keep_rate,pseudo_selected,pseudo_total,'
        'da_running_delamination,da_target_delamination,da_running_void,da_target_void,da_running_honeycomb,da_target_honeycomb,da_running_dense,da_target_dense\n'
        '1,1.0,1.0,0.5,0.5,0.5,0.1,0.1,1.0,2.0,0.40,0.25,0.30,0.25,0.20,0.25,0.10,0.25\n',
        encoding='utf-8',
    )

    args = SimpleNamespace(
        config=str(PROJECT_ROOT / 'configs' / 'fixmatch_distribution_alignment.yaml'),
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
        assert (out_dir / 'proxy_raw_vs_aligned_predictions.csv').exists()
        assert (out_dir / 'unlabeled_raw_vs_aligned_predictions.csv').exists()
        assert (out_dir / 'proxy_selected_distribution_raw_vs_aligned.png').exists()
        assert (out_dir / 'unlabeled_entered_selected_distribution.png').exists()
        print('[OK] FixMatch Distribution Alignment diagnostics smoke test passed')
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == '__main__':
    main()
