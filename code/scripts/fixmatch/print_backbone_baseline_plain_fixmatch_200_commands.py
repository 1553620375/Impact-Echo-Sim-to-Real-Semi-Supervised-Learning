#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Print commands for the traditional FixMatch 200-epoch backbone baseline.

This baseline removes the optimized components of the current main method:
    1. no Simulation Randomization Lite source pretrain
    2. no Dense-capped / budgeted / calibration-aware pseudo-label selection

The commands are printed only; this script does not launch training.
"""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]

BACKBONES = ["convnext_tiny", "densenet121", "swin_tiny"]

SOURCE_CONFIG = "configs/backbone_baseline_source_pretrain_plain_200_fast.yaml"
FIXMATCH_CONFIG = "configs/backbone_baseline_fixmatch_plain_200_fast.yaml"
SOURCE_EXP_ROOT = "experiments/34_backbone_baseline_source_pretrain_plain_200"
FIXMATCH_EXP_ROOT = "experiments/35_backbone_baseline_plain_fixmatch_200"


def run_name_source(backbone: str) -> str:
    return f"source_pretrain_{backbone}_plain_seed42_epoch200_baseline"


def run_name_fixmatch(backbone: str) -> str:
    return f"{backbone}_plain_fixmatch_k5_seed42_epoch200_baseline"


def main() -> None:
    print(f'cd "{PROJECT_ROOT.as_posix()}"')
    print("")

    print("# ===== Stage 1: plain source pretrain, one GPU per backbone =====")
    for gpu, backbone in enumerate(BACKBONES):
        source_run = run_name_source(backbone)
        print(
            f"CUDA_VISIBLE_DEVICES={gpu} python code/scripts/source_only/train_pretrain_full.py "
            f"--config {SOURCE_CONFIG} "
            f"--data_root {PROJECT_ROOT} "
            f"--exp_root {SOURCE_EXP_ROOT} "
            f"--backbone {backbone} "
            "--epochs 200 "
            "--seed 42 "
            "--val_ratio 0.1 "
            f"--run_name {source_run} "
            "--disable_early_stopping "
            f"> logs_{source_run}.txt 2>&1 &"
        )
    print("wait")
    print("")

    print("# ===== Stage 2: traditional FixMatch, initialized by matching plain pretrain =====")
    for gpu, backbone in enumerate(BACKBONES):
        source_run = run_name_source(backbone)
        source_ckpt = (
            Path(SOURCE_EXP_ROOT)
            / source_run
            / "checkpoints"
            / "best_f1.pth"
        )
        fixmatch_run = run_name_fixmatch(backbone)
        print(
            f"CUDA_VISIBLE_DEVICES={gpu} python code/scripts/fixmatch/train.py "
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
            "--disable_early_stopping "
            f"> logs_{fixmatch_run}.txt 2>&1 &"
        )
    print("wait")
    print("")

    print("# ===== Stage 3: fixed-checkpoint evaluator =====")
    for gpu, backbone in enumerate(BACKBONES):
        fixmatch_run = run_name_fixmatch(backbone)
        print(
            f"CUDA_VISIBLE_DEVICES={gpu} python code/scripts/analysis/evaluate_checkpoints.py "
            f"--config {FIXMATCH_CONFIG} "
            f"--run_dir {Path(FIXMATCH_EXP_ROOT) / fixmatch_run} "
            f"--data_root {PROJECT_ROOT} "
            f"--backbone {backbone} "
            "--seed 42 "
            "--split_seed 42 "
            "--n_labeled_per_class 5 "
            "--val_samples_per_class 6 "
            "--checkpoints epoch_040,epoch_100,epoch_150,epoch_200,last,best_f1 "
            f"> logs_eval_{fixmatch_run}.txt 2>&1 &"
        )
    print("wait")


if __name__ == "__main__":
    main()
