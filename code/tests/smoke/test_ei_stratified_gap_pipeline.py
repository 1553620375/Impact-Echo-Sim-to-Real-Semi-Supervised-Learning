#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""A3 EI 分层域差分析 smoke test。"""

import shutil
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CODE_ROOT = PROJECT_ROOT / 'code'
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from scripts.analysis.ei_stratified_gap import run_ei_stratified_gap


def main():
    tmp_dir = Path(tempfile.mkdtemp(prefix='ei_stratified_gap_smoke_'))
    args = SimpleNamespace(
        config=str(PROJECT_ROOT / 'configs' / 'fixmatch.yaml'),
        data_root=str(PROJECT_ROOT),
        exp_root=str(tmp_dir / 'experiments'),
        run_name='smoke',
        seed=7,
        repeats=5,
        raw_feature_table=str(PROJECT_ROOT / 'experiments' / '12_domain_audit' / 'raw_signal_statistics' / 'main' / 'feature_table.csv'),
        reuse_a2_image_embedding_table=str(PROJECT_ROOT / 'experiments' / '12_domain_audit' / 'class_conditional_gap' / 'main' / 'image_embedding_table.csv'),
        reuse_a2_image_pca_stats=str(PROJECT_ROOT / 'experiments' / '12_domain_audit' / 'class_conditional_gap' / 'main' / 'image_pca_stats.json'),
        cache_root=str(tmp_dir / 'dataset_cache'),
        image_pca_dim=4,
        image_batch_size=8,
        max_files_per_domain_class=None,
        pca_fit_samples_per_domain_class=None,
        force_recompute_raw=False,
        force_recompute_image=False,
        min_simulate_count=1,
        min_real_label_count=1,
        min_real_test_count=1,
    )

    try:
        summary = run_ei_stratified_gap(args)
        out_dir = Path(args.exp_root) / args.run_name

        assert summary['setup']['repeats'] == 5
        assert (out_dir / 'coverage_audit.csv').exists()
        assert (out_dir / 'eligible_combinations.csv').exists()
        assert (out_dir / 'limited_evidence_combinations.csv').exists()
        assert (out_dir / 'per_class_ei_pair_metrics.csv').exists()
        assert (out_dir / 'class_ei_gap_ranking.csv').exists()
        assert (out_dir / 'class_ei_gap_summary.json').exists()
        assert (out_dir / 'class_ei_gap_matrix_raw_aligned.png').exists()
        assert (out_dir / 'class_ei_gap_matrix_image_pca.png').exists()
        projection_dir = out_dir / 'per_class_ei_projection'
        assert projection_dir.exists()
        assert len(list(projection_dir.glob('*.png'))) > 0

        print('[OK] EI stratified gap smoke test passed')
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == '__main__':
    main()
