"""Checkpoint 保存與載入（訓練恢復 / 推論共用）。"""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import torch

from .config import Config
from .model import GPT
from .tokenizer import OwnTokenizer


def save_checkpoint(path, model, optimizer, scaler, step, best_val, cfg: Config, tokenizer: OwnTokenizer, extra=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "scaler": scaler.state_dict() if scaler is not None else None,
        "step": step,
        "best_val": best_val,
        "config": cfg.to_dict(),
        "tokenizer": tokenizer.to_str(),          # tokenizer 一起存，checkpoint 自給自足
        "rng": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        },
        "extra": extra or {},
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)  # 原子替換，避免中斷時留下損壞檔


def load_checkpoint(path, map_location="cpu") -> dict:
    return torch.load(path, map_location=map_location, weights_only=False)


def restore_rng(state: dict) -> None:
    rng = state.get("rng")
    if not rng:
        return
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    # 載入時若 map_location=cuda，RNG 狀態會被搬到 GPU；必須轉回 CPU ByteTensor
    torch.set_rng_state(rng["torch"].cpu())
    if rng.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in rng["cuda"]])


def load_for_inference(path, device) -> tuple[GPT, OwnTokenizer, Config, dict]:
    state = load_checkpoint(path, map_location="cpu")
    cfg = Config.from_dict(state["config"])
    tok = OwnTokenizer.from_str(state["tokenizer"])
    model = GPT(cfg.model)
    model.load_state_dict(state["model"])
    model.to(device).eval()
    return model, tok, cfg, state
