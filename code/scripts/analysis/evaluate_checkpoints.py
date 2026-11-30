#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Evaluate selected checkpoints for a completed FixMatch run.

This is intended for long runs that save extra checkpoints such as
epoch_040.pth, epoch_100.pth, epoch_150.pth and epoch_200.pth. The training
script evaluates best_f1 by default; this script adds fixed-checkpoint metrics.
"""

import argparse
import json
import sys
from copy import deepcopy
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CODE_ROOT = PROJECT_ROOT / "code"
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from models.backbones import Classifier
from training.fixmatch_trainer import FixMatchTrainer


def load_config(config_path: Path) -> dict:
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate fixed checkpoints for a FixMatch run.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run_dir", type=Path, required=True)
    parser.add_argument("--data_root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--backbone", type=str, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split_seed", type=int, default=42)
    parser.add_argument("--n_labeled_per_class", type=int, default=5)
    parser.add_argument("--val_samples_per_class", type=int, default=6)
    parser.add_argument("--checkpoints", type=str, default="epoch_040,epoch_100,epoch_150,epoch_200,last,best_f1")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = deepcopy(load_config(args.config))
    config.setdefault("model", {})["backbone"] = args.backbone
    config.setdefault("experiment", {})["seed"] = args.seed
    config.setdefault("data", {})["split_seed"] = args.split_seed
    config.setdefault("data", {})["n_labeled_per_class"] = args.n_labeled_per_class
    config.setdefault("data", {})["val_samples_per_class"] = args.val_samples_per_class

    trainer = FixMatchTrainer(config=config, exp_dir=str(args.run_dir))
    trainer.configure_reproducibility(args.seed)

    test_dataset = trainer.build_real_test_dataset(str(args.data_root))
    test_labels = trainer.collect_labels(test_dataset)
    base_test_indices = trainer.select_balanced_indices(test_labels, None, args.seed)
    if len(base_test_indices) == len(test_dataset):
        base_test_indices = None
    test_loader = trainer.build_test_loader(test_dataset, indices=base_test_indices, seed_offset=505)

    output_root = args.run_dir / "evaluation_checkpoints"
    output_root.mkdir(parents=True, exist_ok=True)

    summary = []
    for tag in [item.strip() for item in args.checkpoints.split(",") if item.strip()]:
        ckpt_path = args.run_dir / "checkpoints" / f"{tag}.pth"
        if not ckpt_path.exists():
            summary.append({"checkpoint": tag, "status": "missing", "path": str(ckpt_path)})
            continue

        trainer.eval_dir = output_root / tag
        trainer.eval_dir.mkdir(parents=True, exist_ok=True)
        model = Classifier(
            backbone_name=args.backbone,
            num_classes=config.get("model", {}).get("num_classes", 4),
            pretrained=False,
        )
        metrics = trainer.run_final_evaluation(
            model=model,
            test_loader=test_loader,
            ckpt_path=str(ckpt_path),
            class_names=config.get("class_names"),
        )
        metrics["checkpoint"] = tag
        metrics["path"] = str(ckpt_path)
        metrics["status"] = "evaluated"
        summary.append(metrics)

    summary_path = output_root / "checkpoint_metrics_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Saved checkpoint evaluation summary: {summary_path}")


if __name__ == "__main__":
    main()
