import csv
import json
import logging
import os
from pathlib import Path
from typing import Dict, List, Optional
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class TrainingLogger:
    CSV_COLUMNS = ['epoch', 'lr', 'train_loss', 'train_acc', 'val_loss', 'val_acc', 'val_f1']

    def __init__(self, log_dir: str, experiment_name: str='experiment'):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.experiment_name = experiment_name
        self.csv_path = self.log_dir / 'training_log.csv'
        self.json_path = self.log_dir / 'training_log.json'
        self.history: Dict[str, List] = {col: [] for col in self.CSV_COLUMNS}
        if not self.csv_path.exists():
            with open(self.csv_path, 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=self.CSV_COLUMNS)
                writer.writeheader()
        else:
            self._load_existing_csv()
        logger.info(f'TrainingLogger初始化: {log_dir}')

    def _load_existing_csv(self):
        with open(self.csv_path, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                for col in self.CSV_COLUMNS:
                    if col == 'epoch':
                        self.history[col].append(int(row[col]))
                    else:
                        self.history[col].append(float(row[col]))
        if self.history['epoch']:
            logger.info(f"加载已有日志: {len(self.history['epoch'])} 个 epoch")

    def log_epoch(self, epoch: int, lr: float, train_loss: float, train_acc: float, val_loss: float, val_acc: float, val_f1: float):
        row = {'epoch': epoch, 'lr': lr, 'train_loss': train_loss, 'train_acc': train_acc, 'val_loss': val_loss, 'val_acc': val_acc, 'val_f1': val_f1}
        for col in self.CSV_COLUMNS:
            self.history[col].append(row[col])
        with open(self.csv_path, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=self.CSV_COLUMNS)
            writer.writerow(row)
        logger.info(f'Epoch {epoch:3d} | lr={lr:.2e} | train_loss={train_loss:.4f} train_acc={train_acc:.4f} | val_loss={val_loss:.4f} val_acc={val_acc:.4f} val_f1={val_f1:.4f}')

    def save_json(self):
        with open(self.json_path, 'w') as f:
            json.dump(self.history, f, indent=2)

    def plot_learning_curves(self, save_path: Optional[str]=None):
        if not self.history['epoch']:
            logger.warning('无日志数据，跳过绘图')
            return
        if save_path is None:
            save_path = str(self.log_dir / 'learning_curves.png')
        epochs = self.history['epoch']
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        fig.suptitle(f'Training Curves - {self.experiment_name}', fontsize=12)
        axes[0].plot(epochs, self.history['train_loss'], 'b-', label='Train Loss')
        axes[0].plot(epochs, self.history['val_loss'], 'r-', label='Val Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].set_title('Loss')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        axes[1].plot(epochs, self.history['train_acc'], 'b-', label='Train Acc')
        axes[1].plot(epochs, self.history['val_acc'], 'r-', label='Val Acc')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Accuracy')
        axes[1].set_title('Accuracy')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        axes[1].set_ylim([0, 1.05])
        axes[2].plot(epochs, self.history['val_f1'], 'g-', label='Val Macro-F1')
        axes[2].set_xlabel('Epoch')
        axes[2].set_ylabel('Macro-F1')
        axes[2].set_title('Macro-F1')
        axes[2].legend()
        axes[2].grid(True, alpha=0.3)
        axes[2].set_ylim([0, 1.05])
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        logger.info(f'学习曲线已保存: {save_path}')

    def get_last_epoch(self) -> int:
        if self.history['epoch']:
            return max(self.history['epoch'])
        return 0

def test_logger():
    import tempfile
    import shutil
    print('=' * 50)
    print('TrainingLogger 测试')
    print('=' * 50)
    tmp_dir = tempfile.mkdtemp()
    try:
        log = TrainingLogger(tmp_dir, experiment_name='test_exp')
        for ep in range(1, 11):
            log.log_epoch(epoch=ep, lr=0.0001 * 0.9 ** ep, train_loss=1.5 / ep, train_acc=0.5 + 0.04 * ep, val_loss=1.6 / ep, val_acc=0.48 + 0.04 * ep, val_f1=0.45 + 0.04 * ep)
        log.save_json()
        log.plot_learning_curves()
        assert (Path(tmp_dir) / 'training_log.csv').exists()
        assert (Path(tmp_dir) / 'training_log.json').exists()
        assert (Path(tmp_dir) / 'learning_curves.png').exists()
        assert log.get_last_epoch() == 10
        print('\n[OK] TrainingLogger 测试通过')
    finally:
        shutil.rmtree(tmp_dir)
if __name__ == '__main__':
    test_logger()
