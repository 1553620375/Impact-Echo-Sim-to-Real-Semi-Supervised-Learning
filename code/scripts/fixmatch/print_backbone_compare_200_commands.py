#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Print commands for the 200-epoch backbone comparison of the current main method.

This script does not launch training. It emits the exact two-stage commands:
    1. source pretrain with Simulation Randomization Lite
    2. Dense-capped FixMatch initialized from the matching backbone checkpoint
"""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]

BACKBONES = ["convnext_tiny", "densenet121", "swin_tiny"]

SOURCE_CONFIG = "configs/backbone_compare_source_pretrain_randomization_lite_200.yaml"
FIXMATCH_CONFIG = "configs/backbone_compare_fixmatch_dense_capped_selection_200.yaml"
SOURCE_EXP_ROOT = "experiments/32_backbone_compare_source_pretrain_randomization_lite_200"
FIXMATCH_EXP_ROOT = "experiments/33_backbone_compare_densecap_fixmatch_200"


def run_name_source(backbone: str) -> str:
    return f"source_pretrain_{backbone}_randomization_lite_seed42_epoch200_main"


def run_name_fixmatch(backbone: str) -> str:
    return f"{backbone}_randomizationlite_densecap_fixmatch_k5_seed42_epoch200_main"


def main() -> None:
    print(f'cd "{PROJECT_ROOT.as_posix()}"')
    print("")

    for backbone in BACKBONES:
        source_run = run_name_source(backbone)
        source_ckpt = (
            Path(SOURCE_EXP_ROOT)
            / source_run
            / "checkpoints"
            / "best_f1.pth"
        )
        fixmatch_run = run_name_fixmatch(backbone)

        print(f"# ===== {backbone}: stage 1/2 source pretrain =====")
        print(
            "python code/scripts/source_only/train_pretrain_full.py "
            f"--config {SOURCE_CONFIG} "
            f"--data_root {PROJECT_ROOT} "
            f"--exp_root {SOURCE_EXP_ROOT} "
            f"--backbone {backbone} "
            "--epochs 200 "
            "--seed 42 "
            "--val_ratio 0.1 "
            f"--run_name {source_run} "
            "--disable_early_stopping"
        )
        print("")

        print(f"# ===== {backbone}: stage 2/2 dense-capped FixMatch =====")
        print(
            "python code/scripts/fixmatch/train.py "
            f"--config {FIXMATCH_CONFIG} "
            f"--data_root {PROJECT_ROOT} "
            f"--exp_root {FIXMATCH_EXP_ROOT} "
            f"--backbone {backbone} "
            "--epochs 200 "
            "--seed 42 "
            "--split_seed 42 "
            "--n_labeled_per_class 5 "
            "--val_samples_per_class 6 "
            f"--init_checkpoint {source_ckpt} "
            f"--run_name {fixmatch_run} "
            "--extra_checkpoint_epochs 40,100,150,200 "
            "--disable_early_stopping"
        )
        print("")

        print(f"# ===== {backbone}: optional fixed-checkpoint evaluation =====")
        print(
            "python code/scripts/analysis/evaluate_checkpoints.py "
            f"--config {FIXMATCH_CONFIG} "
            f"--run_dir {Path(FIXMATCH_EXP_ROOT) / fixmatch_run} "
            f"--data_root {PROJECT_ROOT} "
            f"--backbone {backbone} "
            "--seed 42 "
            "--split_seed 42 "
            "--n_labeled_per_class 5 "
            "--val_samples_per_class 6 "
            "--checkpoints epoch_040,epoch_100,epoch_150,epoch_200,last,best_f1"
        )
        print("")


if __name__ == "__main__":
    main()
