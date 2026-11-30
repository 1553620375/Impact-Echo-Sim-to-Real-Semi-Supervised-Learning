#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
配置管理模块

功能:
    1. 集中管理所有路径配置
    2. 支持环境变量覆盖
    3. 统一实验配置

学术说明:
    配置集中管理便于实验复现和路径迁移
"""

import os
from pathlib import Path
from typing import Dict, Optional
import yaml
import logging

logger = logging.getLogger(__name__)


class Config:
    """
    全局配置类
    """

    # 项目根目录（自动检测）
    ROOT = Path(__file__).resolve().parents[2]

    # 数据目录配置
    # 支持通过环境变量覆盖
    DATASET_PREFIX = os.environ.get("DATASET_PREFIX", "dataset")
    DATA_ROOT = ROOT / DATASET_PREFIX

    # 具体数据路径
    TRAIN_SIMULATE = DATA_ROOT / "train" / "simulate"
    TRAIN_REAL_LABELED = DATA_ROOT / "train" / "real" / "label"
    TRAIN_REAL_UNLABELED = DATA_ROOT / "train" / "real" / "no-label"
    TEST_DATA = DATA_ROOT / "test"

    # 实验输出目录
    EXPERIMENTS_DIR = ROOT / "experiments"
    CHECKPOINTS_DIR = EXPERIMENTS_DIR / "checkpoints"
    LOGS_DIR = EXPERIMENTS_DIR / "logs"
    RESULTS_DIR = EXPERIMENTS_DIR / "results"

    # Baseline权重目录
    BASELINE_WEIGHTS_DIR = CHECKPOINTS_DIR / "baselines"

    # 配置文件目录
    CONFIGS_DIR = ROOT / "configs"

    # 类别定义
    CLASS_NAMES = ['Delamination', 'Void', 'Honeycomb', 'Dense']
    N_CLASSES = len(CLASS_NAMES)
    CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASS_NAMES)}

    # 默认训练配置
    DEFAULT_TRAINING_CONFIG = {
        'batch_size': 32,
        'epochs': 100,
        'lr': 1e-4,
        'weight_decay': 1e-4,
        'num_workers': 4,
    }

    @classmethod
    def create_dirs(cls):
        """创建必要的目录"""
        dirs = [
            cls.EXPERIMENTS_DIR,
            cls.CHECKPOINTS_DIR,
            cls.LOGS_DIR,
            cls.RESULTS_DIR,
            cls.BASELINE_WEIGHTS_DIR,
        ]
        for d in dirs:
            d.mkdir(parents=True, exist_ok=True)
        logger.info(f"目录已创建: {[str(d) for d in dirs]}")

    @classmethod
    def load_yaml_config(cls, config_name: str) -> Dict:
        """
        加载YAML配置文件

        Args:
            config_name: 配置文件名（不含.yaml后缀）

        Returns:
            config: 配置字典
        """
        config_path = cls.CONFIGS_DIR / f"{config_name}.yaml"
        if not config_path.exists():
            logger.warning(f"配置文件不存在: {config_path}")
            return {}

        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)

        return config

    @classmethod
    def save_yaml_config(cls, config: Dict, config_name: str):
        """
        保存YAML配置文件

        Args:
            config: 配置字典
            config_name: 配置文件名（不含.yaml后缀）
        """
        cls.CONFIGS_DIR.mkdir(parents=True, exist_ok=True)
        config_path = cls.CONFIGS_DIR / f"{config_name}.yaml"

        with open(config_path, 'w', encoding='utf-8') as f:
            yaml.dump(config, f, allow_unicode=True, default_flow_style=False)

        logger.info(f"配置已保存: {config_path}")

    @classmethod
    def get_data_path(cls, subset: str, source: str, labeled: bool = True) -> Path:
        """
        获取数据路径

        Args:
            subset: 'train' 或 'test'
            source: 'simulate' 或 'real'
            labeled: 是否有标签（仅对real有效）

        Returns:
            path: 数据路径
        """
        if source == 'simulate':
            return cls.DATA_ROOT / subset / 'simulate'
        else:  # real
            if labeled:
                return cls.DATA_ROOT / subset / 'real' / 'label'
            else:
                return cls.DATA_ROOT / subset / 'real' / 'no-label'

    @classmethod
    def print_config(cls):
        """打印当前配置"""
        print("="*60)
        print("当前配置")
        print("="*60)
        print(f"项目根目录: {cls.ROOT}")
        print(f"数据根目录: {cls.DATA_ROOT}")
        print(f"数据前缀: {cls.DATASET_PREFIX}")
        print(f"\n数据路径:")
        print(f"  训练-模拟: {cls.TRAIN_SIMULATE}")
        print(f"  训练-真实有标签: {cls.TRAIN_REAL_LABELED}")
        print(f"  训练-真实无标签: {cls.TRAIN_REAL_UNLABELED}")
        print(f"  测试数据: {cls.TEST_DATA}")
        print(f"\n实验输出:")
        print(f"  检查点: {cls.CHECKPOINTS_DIR}")
        print(f"  日志: {cls.LOGS_DIR}")
        print(f"  结果: {cls.RESULTS_DIR}")
        print(f"\n类别: {cls.CLASS_NAMES}")
        print("="*60)


# ============================================================================
# 路径验证测试
# ============================================================================
