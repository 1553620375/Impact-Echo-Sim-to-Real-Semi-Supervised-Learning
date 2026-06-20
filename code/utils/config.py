import os
from pathlib import Path
from typing import Dict, Optional
import yaml
import logging
logger = logging.getLogger(__name__)

class Config:
    ROOT = Path('d:\\研究生\\大论文\\数据')
    DATASET_PREFIX = os.environ.get('DATASET_PREFIX', 'dataset')
    DATA_ROOT = ROOT / DATASET_PREFIX
    TRAIN_SIMULATE = DATA_ROOT / 'train' / 'simulate'
    TRAIN_REAL_LABELED = DATA_ROOT / 'train' / 'real' / 'label'
    TRAIN_REAL_UNLABELED = DATA_ROOT / 'train' / 'real' / 'no-label'
    TEST_DATA = DATA_ROOT / 'test'
    EXPERIMENTS_DIR = ROOT / 'experiments'
    CHECKPOINTS_DIR = EXPERIMENTS_DIR / 'checkpoints'
    LOGS_DIR = EXPERIMENTS_DIR / 'logs'
    RESULTS_DIR = EXPERIMENTS_DIR / 'results'
    BASELINE_WEIGHTS_DIR = CHECKPOINTS_DIR / 'baselines'
    CONFIGS_DIR = ROOT / 'configs'
    CLASS_NAMES = ['Delamination', 'Void', 'Honeycomb', 'Dense']
    N_CLASSES = len(CLASS_NAMES)
    CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASS_NAMES)}
    DEFAULT_TRAINING_CONFIG = {'batch_size': 32, 'epochs': 100, 'lr': 0.0001, 'weight_decay': 0.0001, 'num_workers': 4}

    @classmethod
    def create_dirs(cls):
        dirs = [cls.EXPERIMENTS_DIR, cls.CHECKPOINTS_DIR, cls.LOGS_DIR, cls.RESULTS_DIR, cls.BASELINE_WEIGHTS_DIR]
        for d in dirs:
            d.mkdir(parents=True, exist_ok=True)
        logger.info(f'目录已创建: {[str(d) for d in dirs]}')

    @classmethod
    def load_yaml_config(cls, config_name: str) -> Dict:
        config_path = cls.CONFIGS_DIR / f'{config_name}.yaml'
        if not config_path.exists():
            logger.warning(f'配置文件不存在: {config_path}')
            return {}
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        return config

    @classmethod
    def save_yaml_config(cls, config: Dict, config_name: str):
        cls.CONFIGS_DIR.mkdir(parents=True, exist_ok=True)
        config_path = cls.CONFIGS_DIR / f'{config_name}.yaml'
        with open(config_path, 'w', encoding='utf-8') as f:
            yaml.dump(config, f, allow_unicode=True, default_flow_style=False)
        logger.info(f'配置已保存: {config_path}')

    @classmethod
    def get_data_path(cls, subset: str, source: str, labeled: bool=True) -> Path:
        if source == 'simulate':
            return cls.DATA_ROOT / subset / 'simulate'
        elif labeled:
            return cls.DATA_ROOT / subset / 'real' / 'label'
        else:
            return cls.DATA_ROOT / subset / 'real' / 'no-label'

    @classmethod
    def print_config(cls):
        print('=' * 60)
        print('当前配置')
        print('=' * 60)
        print(f'项目根目录: {cls.ROOT}')
        print(f'数据根目录: {cls.DATA_ROOT}')
        print(f'数据前缀: {cls.DATASET_PREFIX}')
        print(f'\n数据路径:')
        print(f'  训练-模拟: {cls.TRAIN_SIMULATE}')
        print(f'  训练-真实有标签: {cls.TRAIN_REAL_LABELED}')
        print(f'  训练-真实无标签: {cls.TRAIN_REAL_UNLABELED}')
        print(f'  测试数据: {cls.TEST_DATA}')
        print(f'\n实验输出:')
        print(f'  检查点: {cls.CHECKPOINTS_DIR}')
        print(f'  日志: {cls.LOGS_DIR}')
        print(f'  结果: {cls.RESULTS_DIR}')
        print(f'\n类别: {cls.CLASS_NAMES}')
        print('=' * 60)

def verify_paths():
    Config.print_config()
    print('\n路径验证:')
    print('-' * 60)
    paths_to_check = [('训练-模拟数据', Config.TRAIN_SIMULATE), ('训练-真实有标签', Config.TRAIN_REAL_LABELED), ('训练-真实无标签', Config.TRAIN_REAL_UNLABELED), ('测试数据', Config.TEST_DATA)]
    all_ok = True
    for name, path in paths_to_check:
        exists = path.exists()
        if exists:
            h5_count = len(list(path.rglob('*.h5')))
            print(f'[OK] {name:30s} ({h5_count} 个文件)')
        else:
            print(f'[MISSING] {name:30s}')
            all_ok = False
    print('-' * 60)
    if all_ok:
        print('所有路径验证通过!')
    else:
        print('警告: 部分路径不存在，请检查数据目录结构')
    return all_ok
if __name__ == '__main__':
    Config.create_dirs()
    verify_paths()
