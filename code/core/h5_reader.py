import h5py
import numpy as np
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
import logging
import re
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
DEFECT_TO_CLASS = {'Deep': 'Delamination', 'Shallow': 'Delamination', 'Delamination': 'Delamination', 'Void': 'Void', 'Honeycomb': 'Honeycomb', 'Dense': 'Dense'}
CLASS_NAMES = ['Delamination', 'Void', 'Honeycomb', 'Dense']
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASS_NAMES)}

class H5Reader:

    def __init__(self, data_root: str):
        self.data_root = Path(data_root)
        if not self.data_root.exists():
            raise FileNotFoundError(f'数据目录不存在: {data_root}')
        logger.info(f'H5Reader初始化，数据根目录: {self.data_root}')

    def read_single(self, file_path: str) -> Dict[str, Any]:
        file_path = self._resolve_path(file_path)
        try:
            with h5py.File(file_path, 'r') as f:
                signal = f['signal']['acc_y'][:].astype(np.float32)
                metadata = dict(f['metadata'].attrs)
                defect_type_raw = metadata.get('defect_type', 'Unknown')
                boundary_str = metadata.get('boundary_condition', '0')
                sample_rate = int(metadata.get('sampling_rate_Hz', 0))
                impact_force = float(metadata.get('impact_force_N', 0))
                impact_time = float(metadata.get('impact_time_us', 0))
                class_name = self._map_defect_to_class(defect_type_raw)
                class_idx = CLASS_TO_IDX[class_name]
                signal_length = len(signal)
                if signal_length == 10240 and sample_rate == 1000000:
                    source_type = 'simulate'
                elif signal_length == 1024 and sample_rate == 125000:
                    source_type = 'real'
                else:
                    source_type = 'unknown'
                    logger.warning(f'未知数据类型: 长度={signal_length}, 采样率={sample_rate}')
                grid_row, grid_col = self.parse_grid_position(file_path)
                return {'signal': signal, 'defect_type': defect_type_raw, 'class_name': class_name, 'class_idx': class_idx, 'boundary_condition': int(boundary_str), 'sample_rate': sample_rate, 'signal_length': signal_length, 'impact_force': impact_force, 'impact_time': impact_time, 'source_type': source_type, 'file_path': str(file_path), 'grid_row': grid_row, 'grid_col': grid_col}
        except Exception as e:
            logger.error(f'读取文件失败 {file_path}: {e}')
            raise

    def read_batch(self, file_paths: List[str]) -> List[Dict[str, Any]]:
        results = []
        for file_path in file_paths:
            try:
                data = self.read_single(file_path)
                results.append(data)
            except Exception as e:
                logger.error(f'批量读取失败 {file_path}: {e}')
        return results

    def get_metadata(self, file_path: str) -> Dict[str, Any]:
        file_path = self._resolve_path(file_path)
        with h5py.File(file_path, 'r') as f:
            return dict(f['metadata'].attrs)

    @staticmethod
    def parse_grid_position(file_path: str | Path) -> Tuple[Optional[int], Optional[int]]:
        path = Path(file_path)
        match = re.match('^\\((\\d+),\\s*(\\d+)\\)\\.h5$', path.name)
        if not match:
            return (None, None)
        return (int(match.group(1)), int(match.group(2)))

    def _resolve_path(self, file_path: str) -> Path:
        path = Path(file_path)
        if not path.is_absolute():
            path = self.data_root / path
        return path

    def _map_defect_to_class(self, defect_type: str) -> str:
        for base_type in DEFECT_TO_CLASS.keys():
            if defect_type.startswith(base_type):
                return DEFECT_TO_CLASS[base_type]
        logger.warning(f'未知缺陷类型: {defect_type}，映射到Dense')
        return 'Dense'

    def collect_files(self, subset: str='train', source: str='simulate', labeled: bool=True) -> List[Path]:
        if subset == 'test':
            new_path = self.data_root / 'dataset' / 'test'
            old_path = self.data_root / 'test'
            base_path = new_path if new_path.exists() else old_path
            if not base_path.exists():
                logger.warning(f'测试集路径不存在: {base_path}')
                return []
            h5_files = sorted(base_path.resolve().glob('*.h5'))
            logger.info(f'收集测试集文件: {len(h5_files)} 个文件')
            return h5_files
        if source == 'simulate':
            new_path = self.data_root / 'dataset' / subset / 'simulate'
            old_path = self.data_root / subset / 'simulate'
            base_path = new_path if new_path.exists() else old_path
        elif labeled:
            new_path = self.data_root / 'dataset' / subset / 'real' / 'label'
            old_path = self.data_root / subset / 'real' / 'label'
            base_path = new_path if new_path.exists() else old_path
        else:
            new_path = self.data_root / 'dataset' / subset / 'real' / 'no-label'
            old_path = self.data_root / subset / 'real' / 'no-label'
            base_path = new_path if new_path.exists() else old_path
        if not base_path.exists():
            logger.warning(f'路径不存在: {base_path}')
            return []
        h5_files = sorted(base_path.resolve().rglob('*.h5'))
        logger.info(f"收集文件: {subset}/{source}/{('label' if labeled else 'no-label')} -> {len(h5_files)} 个文件")
        return h5_files

    def get_statistics(self, subset: str='train') -> Dict[str, Any]:
        stats = {'simulate': {'total': 0, 'per_class': {name: 0 for name in CLASS_NAMES}}, 'real_labeled': {'total': 0, 'per_class': {name: 0 for name in CLASS_NAMES}}, 'real_unlabeled': {'total': 0}}
        sim_files = self.collect_files(subset, 'simulate', True)
        stats['simulate']['total'] = len(sim_files)
        for file_path in sim_files:
            data = self.read_single(file_path)
            stats['simulate']['per_class'][data['class_name']] += 1
        real_files = self.collect_files(subset, 'real', True)
        stats['real_labeled']['total'] = len(real_files)
        for file_path in real_files:
            data = self.read_single(file_path)
            stats['real_labeled']['per_class'][data['class_name']] += 1
        unlabeled_files = self.collect_files(subset, 'real', False)
        stats['real_unlabeled']['total'] = len(unlabeled_files)
        return stats

def test_h5_reader():
    print('=' * 60)
    print('H5读取器测试')
    print('=' * 60)
    data_root = 'd:/研究生/大论文/数据'
    reader = H5Reader(data_root)
    print('\n[测试1] 读取模拟数据文件...')
    sim_files = reader.collect_files('train', 'simulate', True)
    if sim_files:
        sample = reader.read_single(sim_files[0])
        print(f"  文件: {Path(sample['file_path']).name}")
        print(f"  缺陷类型: {sample['defect_type']} -> {sample['class_name']}")
        print(f"  类别索引: {sample['class_idx']}")
        print(f"  边界条件: {sample['boundary_condition']}")
        print(f"  信号长度: {sample['signal_length']}")
        print(f"  采样率: {sample['sample_rate']} Hz")
        print(f"  数据源: {sample['source_type']}")
        print(f"  信号形状: {sample['signal'].shape}")
        print(f"  信号范围: [{sample['signal'].min():.4f}, {sample['signal'].max():.4f}]")
    print('\n[测试2] 读取真实数据文件...')
    real_files = reader.collect_files('train', 'real', True)
    if real_files:
        sample = reader.read_single(real_files[0])
        print(f"  文件: {Path(sample['file_path']).name}")
        print(f"  缺陷类型: {sample['defect_type']} -> {sample['class_name']}")
        print(f"  类别索引: {sample['class_idx']}")
        print(f"  边界条件: {sample['boundary_condition']}")
        print(f"  信号长度: {sample['signal_length']}")
        print(f"  采样率: {sample['sample_rate']} Hz")
        print(f"  数据源: {sample['source_type']}")
        print(f"  信号形状: {sample['signal'].shape}")
        print(f"  信号范围: [{sample['signal'].min():.4f}, {sample['signal'].max():.4f}]")
    print('\n[测试3] 数据集统计...')
    stats = reader.get_statistics('train')
    print(f"  模拟数据: {stats['simulate']['total']} 个文件")
    for class_name, count in stats['simulate']['per_class'].items():
        print(f'    {class_name}: {count}')
    print(f"  真实有标签: {stats['real_labeled']['total']} 个文件")
    for class_name, count in stats['real_labeled']['per_class'].items():
        print(f'    {class_name}: {count}')
    print(f"  真实无标签: {stats['real_unlabeled']['total']} 个文件")
    print('\n' + '=' * 60)
    print('测试完成!')
    print('=' * 60)
if __name__ == '__main__':
    test_h5_reader()
