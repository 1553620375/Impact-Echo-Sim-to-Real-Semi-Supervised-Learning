#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
兼容入口，转发到正式 Source-only 训练脚本。
"""

from pathlib import Path
import runpy


if __name__ == '__main__':
    target = Path(__file__).resolve().parent / 'source_only' / 'train.py'
    runpy.run_path(str(target), run_name='__main__')
