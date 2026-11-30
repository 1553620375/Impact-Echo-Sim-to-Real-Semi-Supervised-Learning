#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""原始冲击回波域统计分析 smoke test。"""

import shutil
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CODE_ROOT = PROJECT_ROOT / 'code'
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from scripts.analysis.raw_signal_domain_statistics import run_raw_signal_domain_statistics


def main():
    tmp_dir = Path(tempfile.mkdtemp(prefix='raw_signal_domain_smoke_'))
    args = SimpleNamespace(
        data_root=str(PROJECT_ROOT),
        exp_root=str(tmp_dir / 'experiments'),
        run_name='smoke',
        seed=7,
        cache_root=str(tmp_dir / 'cache'),
        disable_cache=False,
        force_recompute=True,
        max_files_per_group=2,
        representatives_per_group=1,
    )

    try:
        summary = run_raw_signal_domain_statistics(args)
        out_dir = Path(args.exp_root) / args.run_name

        assert summary['group_counts']['simulate'] == 2
        assert summary['group_counts']['real_label'] == 2
        assert summary['group_counts']['real_unlabel'] == 2
        assert summary['group_counts']['real_test'] == 2

        assert (out_dir / 'feature_table.csv').exists()
        assert (out_dir / 'domain_stats.csv').exists()
        assert (out_dir / 'class_domain_stats.csv').exists()
        assert (out_dir / 'ei_domain_stats.csv').exists()
        assert (out_dir / 'significance_tests.csv').exists()
        assert (out_dir / 'domain_classifier_metrics.json').exists()
        assert (out_dir / 'summary.json').exists()
        assert (out_dir / 'figures' / 'feature_boxplots.png').exists()
        assert (out_dir / 'figures' / 'representative_waveforms.png').exists()

        print('[OK] raw signal domain statistics smoke test passed')
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == '__main__':
    main()
