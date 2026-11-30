#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""跨域置信度与校准分析 smoke test。"""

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

from models.backbones import Classifier, MeanTeacherModel
from scripts.analysis.cross_domain_calibration import run_analysis


def main():
    tmp_dir = Path(tempfile.mkdtemp(prefix='cross_domain_calibration_smoke_'))
    exp_root = tmp_dir / 'experiments'

    classifier_ckpt = tmp_dir / 'classifier.pth'
    classifier = Classifier(backbone_name='densenet121', num_classes=4, pretrained=False)
    torch.save({'model_state_dict': classifier.state_dict()}, classifier_ckpt)

    mean_teacher_ckpt = tmp_dir / 'mean_teacher.pth'
    mean_teacher = MeanTeacherModel(backbone_name='densenet121', num_classes=4, pretrained=False)
    torch.save({
        'model_state_dict': mean_teacher.teacher.state_dict(),
        'teacher_state_dict': mean_teacher.teacher.state_dict(),
        'student_state_dict': mean_teacher.student.state_dict(),
    }, mean_teacher_ckpt)

    model_specs = {
        'source_only_smoke': {
            'display_name': 'Source-only smoke',
            'model_type': 'classifier',
            'config': str(PROJECT_ROOT / 'configs' / 'source_only.yaml'),
            'checkpoint': str(classifier_ckpt),
            'backbone': 'densenet121',
            'primary_view': 'standard',
            'dual_views': False,
        },
        'fixmatch_smoke': {
            'display_name': 'FixMatch smoke',
            'model_type': 'classifier',
            'config': str(PROJECT_ROOT / 'configs' / 'fixmatch.yaml'),
            'checkpoint': str(classifier_ckpt),
            'backbone': 'densenet121',
            'primary_view': 'weak',
            'dual_views': True,
        },
        'mean_teacher_smoke': {
            'display_name': 'Mean Teacher smoke',
            'model_type': 'mean_teacher',
            'config': str(PROJECT_ROOT / 'configs' / 'mean_teacher.yaml'),
            'checkpoint': str(mean_teacher_ckpt),
            'backbone': 'densenet121',
            'primary_view': 'standard',
            'dual_views': False,
        },
    }

    args = SimpleNamespace(
        model_specs=model_specs,
        data_root=str(PROJECT_ROOT),
        exp_root=str(exp_root),
        run_name='smoke',
        backbone='densenet121',
        device='cpu',
        batch_size=4,
        num_workers=0,
        seed=7,
        n_bins=5,
        thresholds='0.5,0.8,0.95',
        max_test_samples_per_class=1,
        max_unlabeled_samples=4,
    )

    try:
        summary = run_analysis(args)
        run_dir = exp_root / 'smoke'

        assert summary['test_samples'] == 4
        assert (run_dir / 'summary.json').exists()
        assert (run_dir / 'model_view_summary.csv').exists()
        assert (run_dir / 'source_only_smoke' / 'overall_metrics.csv').exists()
        assert (run_dir / 'fixmatch_smoke' / 'fixmatch_consistency_calibration.csv').exists()
        assert (run_dir / 'fixmatch_smoke' / 'fixmatch_weak_strong_calibration.png').exists()
        assert (run_dir / 'mean_teacher_smoke' / 'predictions_real_test.csv').exists()

        print('[OK] Cross-domain calibration smoke test passed')
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == '__main__':
    main()
