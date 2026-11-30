#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""A2 类别条件域差分解 smoke test。"""

import shutil
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CODE_ROOT = PROJECT_ROOT / 'code'
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from scripts.analysis.class_conditional_gap import run_class_conditional_gap


def main():
    tmp_dir = Path(tempfile.mkdtemp(prefix='class_conditional_gap_smoke_'))
    args = SimpleNamespace(
        config=str(PROJECT_ROOT / 'configs' / 'fixmatch.yaml'),
        data_root=str(PROJECT_ROOT),
        exp_root=str(tmp_dir / 'experiments'),
        run_name='smoke',
        seed=7,
        repeats=5,
        image_pca_dim=4,
        image_batch_size=8,
        raw_feature_table=str(tmp_dir / 'missing_feature_table.csv'),
        cache_root=str(tmp_dir / 'dataset_cache'),
        max_files_per_domain_class=2,
        pca_fit_samples_per_domain_class=2,
        force_recompute_raw=True,
        force_recompute_image=True,
    )

    try:
        summary = run_class_conditional_gap(args)
        out_dir = Path(args.exp_root) / args.run_name

        assert summary['setup']['repeats'] == 5
        assert (out_dir / 'raw_feature_table_used.csv').exists()
        assert (out_dir / 'image_embedding_table.csv').exists()
        assert (out_dir / 'per_class_pair_metrics.csv').exists()
        assert (out_dir / 'class_gap_ranking.csv').exists()
        assert (out_dir / 'class_gap_summary.json').exists()
        assert (out_dir / 'overlap_heatmap.png').exists()
        assert (out_dir / 'hardest_vs_easiest_projection.png').exists()
        assert (out_dir / 'per_class_projection' / 'delamination_projection.png').exists()

        print('[OK] class conditional gap smoke test passed')
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == '__main__':
    main()
