"""訓練 NEXUX-1。

Kaggle 2 張 T4：
  torchrun --standalone --nproc_per_node=2 scripts/train.py --config configs/nexux1_50m.yaml
單張 GPU：
  python scripts/train.py --config configs/nexux1_50m.yaml
同一輪沒跑完，接續上次（例如 Kaggle 上一次的輸出）：
  python scripts/train.py --config configs/nexux1_50m.yaml --resume_from /kaggle/input/xxx/ckpt_last.pt
下一輪持續訓練：見 docs/TRAINING.md
"""

from __future__ import annotations

import argparse
import sys

import _bootstrap  # noqa: F401
from nexux.config import load_config
from nexux.train import train

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description="訓練 NEXUX-1")
    ap.add_argument("--config", required=True)
    ap.add_argument("--resume_from", default="", help="從指定的 checkpoint 接續訓練")
    ap.add_argument("--max_steps", type=int, help="覆蓋設定檔的 max_steps")
    ap.add_argument("--max_hours", type=float, help="覆蓋設定檔的 max_hours")
    ap.add_argument("--out_dir", help="覆蓋設定檔的 out_dir")
    args = ap.parse_args()

    model_cfg, train_cfg = load_config(args.config)
    for key in ("max_steps", "max_hours", "out_dir"):
        if getattr(args, key) is not None:
            setattr(train_cfg, key, getattr(args, key))
    train(model_cfg, train_cfg, resume_from=args.resume_from)


if __name__ == "__main__":
    main()
