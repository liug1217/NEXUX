"""共用工具：隨機種子、裝置偵測、VRAM 資訊、終端機編碼。"""
from __future__ import annotations

import os
import random
import sys

import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def get_device(pref: str | None = None) -> torch.device:
    """pref: None/'auto' 自動偵測；'cuda' 或 'cpu' 強制指定。GPU 不可用時退回 CPU。"""
    if pref in (None, "", "auto"):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if pref.startswith("cuda") and not torch.cuda.is_available():
        print("[警告] 要求使用 CUDA 但不可用，改用 CPU")
        return torch.device("cpu")
    return torch.device(pref)


def gpu_mem_mb(device: torch.device) -> tuple[float, float]:
    """(目前已配置 MB, 峰值 MB)。"""
    if device.type != "cuda":
        return 0.0, 0.0
    return torch.cuda.memory_allocated(device) / 2**20, torch.cuda.max_memory_allocated(device) / 2**20


def setup_console() -> None:
    """讓 Windows PowerShell 正確輸出 / 讀取中文。"""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            pass
    if not sys.stdin.isatty():
        try:
            sys.stdin.reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            pass
