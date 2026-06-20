import argparse
import json
import sys
from copy import deepcopy
from pathlib import Path
import yaml
PROJECT_ROOT = Path(__file__).resolve().parents[3]
CODE_ROOT = PROJECT_ROOT / 'code'
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))
from models.backbones import BACKBONE_NAMES, Classifier
from training.fixmatch_trainer import FixMatchTrainer

def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate multiple FixMatch checkpoints on test set')
    parser.add_argument('--config', type=str, default=str(PROJECT_ROOT / 'configs' / 'fixmatch.yaml'))
    parser.add_argument('--data_root', type=str, default=str(PROJECT_ROOT))
    parser.add_argument('--run_dir', type=str, required=True)
    parser.add_argument('--backbone', type=str, default='resnet50', choices=BACKBONE_NAMES)
    parser.add_argument('--checkpoints', type=str, default='epoch_032.pth,last.pth', help='Comma-separated checkpoint filenames under run_dir/checkpoints')
    return parser.parse_args()

def main():
    args = parse_args()
    with open(args.config, 'r') as f:
        config = deepcopy(yaml.safe_load(f))
    run_dir = Path(args.run_dir)
    ckpt_dir = run_dir / 'checkpoints'
    out_dir = run_dir / 'evaluation_compare'
    out_dir.mkdir(parents=True, exist_ok=True)
    trainer = FixMatchTrainer(config=config, exp_dir=str(run_dir))
    trainer.configure_reproducibility(config.get('experiment', {}).get('seed', 42))
    test_dataset = trainer.build_real_test_dataset(args.data_root)
    test_loader = trainer.build_test_loader(test_dataset, indices=None, seed_offset=505)
    summary = {}
    for ckpt_name in [x.strip() for x in args.checkpoints.split(',') if x.strip()]:
        ckpt_path = ckpt_dir / ckpt_name
        if not ckpt_path.exists():
            raise FileNotFoundError(f'Checkpoint not found: {ckpt_path}')
        per_ckpt_eval_dir = out_dir / ckpt_name.replace('.pth', '')
        per_ckpt_eval_dir.mkdir(parents=True, exist_ok=True)
        eval_trainer = FixMatchTrainer(config=config, exp_dir=str(run_dir))
        eval_trainer.configure_reproducibility(config.get('experiment', {}).get('seed', 42))
        eval_trainer.eval_dir = per_ckpt_eval_dir
        model = Classifier(backbone_name=args.backbone, num_classes=config.get('model', {}).get('num_classes', 4), pretrained=False)
        metrics = eval_trainer.run_final_evaluation(model=model, test_loader=test_loader, ckpt_path=str(ckpt_path), class_names=config.get('class_names'))
        summary[ckpt_name] = metrics
    with open(out_dir / 'checkpoint_compare_summary.json', 'w') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
if __name__ == '__main__':
    main()
