import random
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from typing import Any, Dict, List, Optional, Callable, Tuple, Union
import logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
CLASS_NAMES = ['Delamination', 'Void', 'Honeycomb', 'Dense']
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASS_NAMES)}
N_CLASSES = len(CLASS_NAMES)

class IEDefectDataset(Dataset):

    def __init__(self, data_root: str, subset: str='train', source: str='simulate', labeled: bool=True, signal_transform: Optional[Callable]=None, transform: Optional[Callable]=None, to_rgb: bool=True, return_metadata: bool=False, processor_kwargs: Optional[Dict[str, Any]]=None, cache_limit: int=1000):
        from .h5_reader import H5Reader
        from .image_cache import ImageCacheManager
        from .image_resize import SignalToImageProcessor
        self.data_root = Path(data_root)
        self.subset = subset
        self.source = source
        self.labeled = labeled
        self.signal_transform = signal_transform
        self.transform = transform
        self.to_rgb = to_rgb
        self.return_metadata = return_metadata
        self.cache_limit = cache_limit
        self.processor_kwargs = processor_kwargs or {}
        self.disk_cache_namespace = None
        self.disk_cache_manager = None
        if self.processor_kwargs.get('cache_namespace') and self.signal_transform is None:
            self.disk_cache_namespace = self.processor_kwargs['cache_namespace']
            self.disk_cache_manager = ImageCacheManager(data_root=str(self.data_root), processor_kwargs=self.processor_kwargs, cache_root=self.processor_kwargs.get('cache_root'), namespace=self.disk_cache_namespace)
        self.h5_reader = H5Reader(data_root)
        processor_cfg = {k: v for k, v in self.processor_kwargs.items() if k not in {'cache_root', 'cache_namespace'}}
        self.image_processor = SignalToImageProcessor(**processor_cfg)
        self.files = self._collect_files()
        self.cache = {}
        logger.info(f"IEDefectDataset初始化: {subset}/{source}/{('label' if labeled else 'no-label')}, 样本数: {len(self.files)}, return_metadata={return_metadata}")

    def _collect_files(self) -> List[Path]:
        return self.h5_reader.collect_files(self.subset, self.source, self.labeled)

    def __len__(self) -> int:
        return len(self.files)

    def _build_metadata(self, data_dict: Dict[str, Any], idx: int) -> Dict[str, Any]:
        return {'index': idx, 'file_path': str(data_dict['file_path']), 'file_name': Path(data_dict['file_path']).name, 'class_idx': int(data_dict['class_idx']), 'class_name': data_dict['class_name'], 'defect_type': data_dict['defect_type'], 'boundary_condition': int(data_dict['boundary_condition']), 'sample_rate': int(data_dict['sample_rate']), 'signal_length': int(data_dict['signal_length']), 'source_type': data_dict['source_type'], 'grid_row': -1 if data_dict.get('grid_row') is None else int(data_dict['grid_row']), 'grid_col': -1 if data_dict.get('grid_col') is None else int(data_dict['grid_col'])}

    def __getitem__(self, idx: int) -> Union[Tuple[torch.Tensor, int], Tuple[torch.Tensor, int, Dict[str, Any]], torch.Tensor]:
        file_path = self.files[idx]
        if file_path in self.cache:
            data_dict = self.cache[file_path]
        elif self.disk_cache_manager is not None and self.disk_cache_manager.exists(file_path):
            data_dict = self.disk_cache_manager.load(file_path)
        else:
            data_dict = self.h5_reader.read_single(file_path)
            if self.signal_transform is None:
                signal = data_dict['signal']
                sample_rate = data_dict['sample_rate']
                image = self.image_processor.process(signal, sample_rate)
                data_dict['image'] = image
                if self.disk_cache_manager is not None:
                    self.disk_cache_manager.save(file_path, data_dict, image)
            if len(self.cache) < self.cache_limit:
                self.cache[file_path] = data_dict
        if self.signal_transform is not None:
            signal = data_dict['signal'].astype(np.float32).copy()
            signal = self.signal_transform(signal)
            image = self.image_processor.process(signal, data_dict['sample_rate'])
        else:
            if 'image' not in data_dict:
                image = self.image_processor.process(data_dict['signal'], data_dict['sample_rate'])
                data_dict['image'] = image
            image = data_dict['image'].copy()
        if self.transform is not None:
            image = self.transform(image)
        if self.to_rgb:
            image = np.stack([image, image, image], axis=0)
        else:
            image = image[np.newaxis, ...]
        image_tensor = torch.from_numpy(image.astype(np.float32))
        if self.labeled:
            label = data_dict['class_idx']
            if self.return_metadata:
                return (image_tensor, label, self._build_metadata(data_dict, idx))
            return (image_tensor, label)
        else:
            return image_tensor

class SemiSupervisedDataset(Dataset):

    def __init__(self, data_root: str, subset: str='train', n_labeled_per_class: int=10, transform_weak: Optional[Callable]=None, transform_strong: Optional[Callable]=None, to_rgb: bool=True):
        from .h5_reader import H5Reader
        from .image_resize import SignalToImageProcessor
        self.data_root = Path(data_root)
        self.subset = subset
        self.n_labeled_per_class = n_labeled_per_class
        self.transform_weak = transform_weak
        self.transform_strong = transform_strong
        self.to_rgb = to_rgb
        self.h5_reader = H5Reader(data_root)
        self.image_processor = SignalToImageProcessor(resize_method='temporal_segment', normalize_method='zscore')
        self._split_labeled_unlabeled()
        logger.info(f'SemiSupervisedDataset初始化: 有标签={len(self.labeled_files)}, 无标签={len(self.unlabeled_files)}')

    def _split_labeled_unlabeled(self):
        real_labeled_files = self.h5_reader.collect_files(self.subset, 'real', labeled=True)
        class_files = {i: [] for i in range(N_CLASSES)}
        for file_path in real_labeled_files:
            data = self.h5_reader.read_single(file_path)
            class_idx = data['class_idx']
            class_files[class_idx].append(file_path)
        self.labeled_files = []
        for class_idx in range(N_CLASSES):
            files = class_files[class_idx]
            n = min(self.n_labeled_per_class, len(files))
            self.labeled_files.extend(files[:n])
        unlabeled_pool = []
        for class_idx in range(N_CLASSES):
            files = class_files[class_idx]
            if len(files) > self.n_labeled_per_class:
                unlabeled_pool.extend(files[self.n_labeled_per_class:])
        real_unlabeled_files = self.h5_reader.collect_files(self.subset, 'real', labeled=False)
        self.unlabeled_files = unlabeled_pool + real_unlabeled_files

    def __len__(self) -> int:
        return len(self.labeled_files)

    def __getitem__(self, idx: int) -> Dict:
        import random
        labeled_file = self.labeled_files[idx]
        labeled_data = self.h5_reader.read_single(labeled_file)
        labeled_signal = labeled_data['signal']
        labeled_sample_rate = labeled_data['sample_rate']
        labeled_image = self.image_processor.process(labeled_signal, labeled_sample_rate)
        unlabeled_file = random.choice(self.unlabeled_files)
        unlabeled_data = self.h5_reader.read_single(unlabeled_file)
        unlabeled_signal = unlabeled_data['signal']
        unlabeled_sample_rate = unlabeled_data['sample_rate']
        unlabeled_image = self.image_processor.process(unlabeled_signal, unlabeled_sample_rate)
        if self.transform_weak is not None:
            labeled_image_aug = self.transform_weak(labeled_image)
        else:
            labeled_image_aug = labeled_image
        if self.transform_weak is not None and self.transform_strong is not None:
            unlabeled_image_weak, unlabeled_image_strong = (self.transform_weak(unlabeled_image), self.transform_strong(unlabeled_image))
        else:
            unlabeled_image_weak = unlabeled_image
            unlabeled_image_strong = unlabeled_image

        def to_tensor(img):
            if self.to_rgb:
                img = np.stack([img, img, img], axis=0)
            else:
                img = img[np.newaxis, ...]
            return torch.from_numpy(img.astype(np.float32))
        return {'labeled_x': to_tensor(labeled_image_aug), 'labeled_y': labeled_data['class_idx'], 'unlabeled_x': to_tensor(unlabeled_image), 'unlabeled_x_weak': to_tensor(unlabeled_image_weak), 'unlabeled_x_strong': to_tensor(unlabeled_image_strong)}

def create_dataloaders(data_root: str, batch_size: int=32, num_workers: int=4, method: str='source_only', n_labeled_per_class: int=10, to_rgb: bool=True, processor_kwargs: Optional[Dict[str, Any]]=None) -> Dict:
    from utils.augmentation import Augmentation, build_source_only_augmentation
    loaders = {}
    processor_kwargs = processor_kwargs or {}
    if method in ['source_only', 'finetune', 'fixmatch', 'mean_teacher']:
        sim_dataset = IEDefectDataset(data_root=data_root, subset='train', source='simulate', labeled=True, transform=build_source_only_augmentation() if method == 'source_only' else Augmentation(mode='weak'), to_rgb=to_rgb, processor_kwargs=processor_kwargs)
        loaders['source'] = DataLoader(sim_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    if method in ['finetune', 'fixmatch', 'mean_teacher']:
        real_labeled_dataset = IEDefectDataset(data_root=data_root, subset='train', source='real', labeled=True, transform=Augmentation(mode='weak'), to_rgb=to_rgb, processor_kwargs=processor_kwargs)
        loaders['target_labeled'] = DataLoader(real_labeled_dataset, batch_size=max(1, batch_size // 4), shuffle=True, num_workers=num_workers, pin_memory=True)
    if method in ['fixmatch', 'mean_teacher']:
        ssl_dataset = SemiSupervisedDataset(data_root=data_root, subset='train', n_labeled_per_class=n_labeled_per_class, transform_weak=Augmentation(mode='weak'), transform_strong=Augmentation(mode='strong'), to_rgb=to_rgb)
        loaders['semisup'] = DataLoader(ssl_dataset, batch_size=max(1, batch_size // 2), shuffle=True, num_workers=num_workers, pin_memory=True)
    test_dataset = IEDefectDataset(data_root=data_root, subset='test', source='real', labeled=True, transform=None, to_rgb=to_rgb, return_metadata=True, processor_kwargs=processor_kwargs)
    loaders['test'] = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    return loaders

def test_dataset():
    print('=' * 60)
    print('数据集测试')
    print('=' * 60)
    data_root = 'd:/研究生/大论文/数据'
    print('\n[测试1] 模拟数据集:')
    sim_dataset = IEDefectDataset(data_root=data_root, subset='train', source='simulate', labeled=True, to_rgb=True)
    print(f'  样本数: {len(sim_dataset)}')
    if len(sim_dataset) > 0:
        image, label = sim_dataset[0]
        print(f'  图像形状: {image.shape}')
        print(f'  标签: {label} ({CLASS_NAMES[label]})')
        print('  [OK] 模拟数据集正确')
    print('\n[测试2] 真实数据集:')
    real_dataset = IEDefectDataset(data_root=data_root, subset='train', source='real', labeled=True, to_rgb=True)
    print(f'  样本数: {len(real_dataset)}')
    if len(real_dataset) > 0:
        image, label = real_dataset[0]
        print(f'  图像形状: {image.shape}')
        print(f'  标签: {label} ({CLASS_NAMES[label]})')
        print('  [OK] 真实数据集正确')
    print('\n[测试3] 测试集:')
    test_dataset = IEDefectDataset(data_root=data_root, subset='test', source='real', labeled=True, to_rgb=True)
    print(f'  样本数: {len(test_dataset)}')
    if len(test_dataset) > 0:
        image, label = test_dataset[0]
        print(f'  图像形状: {image.shape}')
        print(f'  标签: {label} ({CLASS_NAMES[label]})')
        print('  [OK] 测试集正确')
    print('\n' + '=' * 60)
    print('测试完成!')
    print('=' * 60)
if __name__ == '__main__':
    test_dataset()
