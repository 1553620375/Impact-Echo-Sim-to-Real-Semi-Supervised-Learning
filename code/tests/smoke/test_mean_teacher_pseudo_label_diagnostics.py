#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Mean Teacher 伪标签诊断 smoke test。"""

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

from models.backbones import MeanTeacherModel
from scripts.analysis.mean_teacher_pseudo_label_diagnostics import run_diagnostics


def main():
    tmp_dir = Path(tempfile.mkdtemp(prefix='mean_teacher_diag_smoke_'))
    checkpoint_path = tmp_dir / 'random_mean_teacher_densenet121.pth'
    run_dir = tmp_dir / 'run'
    (run_dir / 'logs').mkdir(parents=True, exist_ok=True)

    model = MeanTeacherModel(backbone_name='densenet121', num_classes=4, pretrained=False)
    torch.save(
        {
            'model_state_dict': model.teacher.state_dict(),
            'student_state_dict': model.student.state_dict(),
            'teacher_state_dict': model.teacher.state_dict(),
        },
        checkpoint_path,
    )

    (run_dir / 'logs' / 'mean_teacher_epoch_stats.csv').write_text(
        'epoch,lambda_c,lambda_p,train_loss,supervised_acc,source_loss,target_labeled_loss,consistency_loss,pseudo_loss,pseudo_keep_rate,pseudo_selected,pseudo_total\n'
        '1,0.0,0.0,1.0,0.5,0.5,0.5,0.1,0.0,0.0,0.0,2.0\n',
        encoding='utf-8',
    )
    (run_dir / 'logs' / 'training_log.csv').write_text(
        'epoch,lr,train_loss,train_acc,val_loss,val_acc,val_f1\n'
        '1,1e-5,1.0,0.5,1.0,0.5,0.4\n',
        encoding='utf-8',
    )

    args = SimpleNamespace(
        config=str(PROJECT_ROOT / 'configs' / 'mean_teacher.yaml'),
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
        proxy_subset='test',
        max_proxy_samples_per_class=1,
        max_unlabeled_samples=4,
    )

    try:
        summary = run_diagnostics(args)
        out_dir = Path(args.exp_root) / args.run_name

        assert summary['setup']['proxy_samples'] == 4
        assert summary['setup']['teacher_student_roles']['pseudo_source'] == 'teacher_weak'
        assert (out_dir / 'summary.json').exists()
        assert (out_dir / 'proxy_threshold_sweep.csv').exists()
        assert (out_dir / 'training_dynamics.png').exists()
        assert (out_dir / 'proxy_confidence_hist.png').exists()
        assert (out_dir / 'unlabeled_predictions.csv').exists()

        print('[OK] Mean Teacher pseudo-label diagnostics smoke test passed')
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == '__main__':
    main()
