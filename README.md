# Impact-Echo Defect Classification Training Code

This repository contains the training code used for simulation-assisted impact-echo defect classification. 

The task is four-class classification: Delamination, Void, Honeycomb, and Dense. Signals are converted to CWT amplitude scalograms with z-score normalization, Morlet CWT, and block-max resizing to 224 x 224.

## Method

The main pipeline first pretrains a backbone on simulation data with lightweight source-domain signal randomization. It then adapts the model with a FixMatch-style semi-supervised objective using source labels, a small labeled real subset, and unlabeled real signals.

The optimized semi-supervised stage uses entropy-margin pseudo-label scoring, a global pseudo-label budget, a stage-wise diagnostic class-role confirmation step, a Dense-class dominant cap, and a delayed Honeycomb hard-class lane. Class roles are selected before the semi-supervised stage and frozen during training.

## Setup

```bash
pip install -r requirements.txt
```

## Example Commands

Source randomized pretraining:

```bash
python code/scripts/source_only/train_pretrain_full.py \
  --config configs/source_pretrain_randomization_lite.yaml \
  --data_root . \
  --exp_root experiments/source_pretrain \
  --backbone resnet50 \
  --epochs 100
```

Main semi-supervised training:

```bash
python code/scripts/fixmatch/train.py \
  --config configs/fixmatch_late_hardest_mild_densecap_060_br008.yaml \
  --data_root . \
  --exp_root experiments/main_fixmatch \
  --backbone resnet50 \
  --n_labeled_per_class 5 \
  --epochs 40 \
  --init_checkpoint experiments/source_pretrain/source_pretrain_resnet50_full/checkpoints/best_f1.pth
```

For backbone comparison, use `configs/backbone_compare_source_pretrain_randomization_lite_200.yaml` and `configs/backbone_compare_fixmatch_dense_capped_selection_200.yaml`.
