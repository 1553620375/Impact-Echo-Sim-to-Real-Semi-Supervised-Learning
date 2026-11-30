#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Evaluate four-class predictions under the engineering binary defect criterion.

Mapping:
    Delamination / Void / Honeycomb -> Defect
    Dense -> NoDefect

The binary prediction is obtained by folding the final four-class pred_label,
not by applying a new probability threshold.
"""

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, Iterable, List, Tuple


CLASS_NAMES = ["Delamination", "Void", "Honeycomb", "Dense"]
DEFECT_CLASS_IDS = {0, 1, 2}
DENSE_CLASS_ID = 3


def _safe_div(numerator: float, denominator: float) -> float:
    return 0.0 if denominator == 0 else float(numerator) / float(denominator)


def _binary_label(class_id: int) -> int:
    if class_id in DEFECT_CLASS_IDS:
        return 1
    if class_id == DENSE_CLASS_ID:
        return 0
    raise ValueError(f"Unknown class id: {class_id}")


def _binary_name(binary_label: int) -> str:
    return "Defect" if binary_label == 1 else "NoDefect"


def _read_predictions(path: Path) -> List[Dict]:
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        required = {"true_label", "pred_label"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing required columns in {path}: {sorted(missing)}")
        return list(reader)


def _average_precision(scores_and_labels: Iterable[Tuple[float, int]]) -> float:
    ordered = sorted(scores_and_labels, key=lambda item: item[0], reverse=True)
    positives = sum(label for _, label in ordered)
    if positives == 0:
        return 0.0
    tp = 0
    precision_sum = 0.0
    for rank, (_, label) in enumerate(ordered, start=1):
        if label == 1:
            tp += 1
            precision_sum += tp / rank
    return precision_sum / positives


def _roc_auc(scores_and_labels: Iterable[Tuple[float, int]]) -> float:
    pairs = list(scores_and_labels)
    positives = sum(label for _, label in pairs)
    negatives = len(pairs) - positives
    if positives == 0 or negatives == 0:
        return 0.0

    sorted_pairs = sorted(pairs, key=lambda item: item[0])
    rank_sum_pos = 0.0
    rank = 1
    i = 0
    while i < len(sorted_pairs):
        j = i + 1
        while j < len(sorted_pairs) and sorted_pairs[j][0] == sorted_pairs[i][0]:
            j += 1
        avg_rank = (rank + rank + (j - i) - 1) / 2.0
        for k in range(i, j):
            if sorted_pairs[k][1] == 1:
                rank_sum_pos += avg_rank
        rank += j - i
        i = j

    return (rank_sum_pos - positives * (positives + 1) / 2.0) / (positives * negatives)


def evaluate(rows: List[Dict]) -> Tuple[Dict, List[Dict]]:
    binary_rows: List[Dict] = []
    tn = fp = fn = tp = 0

    for row in rows:
        true_label = int(row["true_label"])
        pred_label = int(row["pred_label"])
        true_binary = _binary_label(true_label)
        pred_binary = _binary_label(pred_label)

        if true_binary == 0 and pred_binary == 0:
            tn += 1
        elif true_binary == 0 and pred_binary == 1:
            fp += 1
        elif true_binary == 1 and pred_binary == 0:
            fn += 1
        else:
            tp += 1

        defect_prob = None
        if all(f"prob_{name}" in row for name in CLASS_NAMES):
            defect_prob = sum(float(row[f"prob_{name}"]) for name in CLASS_NAMES if name != "Dense")

        out = dict(row)
        out["true_binary_label"] = str(true_binary)
        out["pred_binary_label"] = str(pred_binary)
        out["true_binary_name"] = _binary_name(true_binary)
        out["pred_binary_name"] = _binary_name(pred_binary)
        out["binary_correct"] = str(int(true_binary == pred_binary))
        if defect_prob is not None:
            out["prob_Defect"] = f"{defect_prob:.10f}"
            out["prob_NoDefect"] = f"{float(row['prob_Dense']):.10f}"
        binary_rows.append(out)

    total = tn + fp + fn + tp
    defect_precision = _safe_div(tp, tp + fp)
    defect_recall = _safe_div(tp, tp + fn)
    defect_f1 = _safe_div(2 * defect_precision * defect_recall, defect_precision + defect_recall)
    nodefect_precision = _safe_div(tn, tn + fn)
    nodefect_recall = _safe_div(tn, tn + fp)
    nodefect_f1 = _safe_div(2 * nodefect_precision * nodefect_recall, nodefect_precision + nodefect_recall)
    defect_support = tp + fn
    nodefect_support = tn + fp

    metrics = {
        "mapping": {
            "Defect": ["Delamination", "Void", "Honeycomb"],
            "NoDefect": ["Dense"],
            "positive_class": "Defect",
        },
        "total_samples": total,
        "accuracy": _safe_div(tp + tn, total),
        "balanced_accuracy": (defect_recall + nodefect_recall) / 2.0,
        "macro_precision": (defect_precision + nodefect_precision) / 2.0,
        "macro_recall": (defect_recall + nodefect_recall) / 2.0,
        "macro_f1": (defect_f1 + nodefect_f1) / 2.0,
        "weighted_f1": _safe_div(
            defect_f1 * defect_support + nodefect_f1 * nodefect_support,
            total,
        ),
        "Defect_precision": defect_precision,
        "Defect_recall": defect_recall,
        "Defect_f1": defect_f1,
        "Defect_support": defect_support,
        "NoDefect_precision": nodefect_precision,
        "NoDefect_recall": nodefect_recall,
        "NoDefect_f1": nodefect_f1,
        "NoDefect_support": nodefect_support,
        "confusion_matrix": {
            "labels": ["NoDefect", "Defect"],
            "matrix": [
                [tn, fp],
                [fn, tp],
            ],
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        },
    }

    scored = []
    for row in binary_rows:
        if "prob_Defect" in row:
            scored.append((float(row["prob_Defect"]), int(row["true_binary_label"])))
    if scored:
        metrics["roc_auc"] = _roc_auc(scored)
        metrics["average_precision"] = _average_precision(scored)

    return metrics, binary_rows


def write_binary_predictions(path: Path, rows: List[Dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate predictions as binary Defect vs NoDefect metrics."
    )
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--output-predictions", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = _read_predictions(args.predictions)
    metrics, binary_rows = evaluate(rows)

    output_json = args.output_json or args.predictions.with_name("binary_defect_metrics.json")
    output_predictions = args.output_predictions or args.predictions.with_name("binary_defect_predictions.csv")

    output_json.parent.mkdir(parents=True, exist_ok=True)
    with output_json.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    write_binary_predictions(output_predictions, binary_rows)

    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"\nSaved metrics: {output_json}")
    print(f"Saved binary predictions: {output_predictions}")


if __name__ == "__main__":
    main()
