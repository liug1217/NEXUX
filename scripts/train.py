"""訓練：python scripts/train.py --config configs/small.json [--resume auto] [--device cpu] [--max-steps N]"""
import _bootstrap  # noqa: F401
import argparse

from ownllm.config import Config
from ownllm.trainer import train


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--resume", default=None, help="'auto' = runs/<run_name>/ckpt_last.pt，或指定檔案路徑")
    ap.add_argument("--device", default="auto", help="auto / cuda / cpu")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--stop-at", type=int, default=None, help="在第 N 步保存後停止（測試中斷恢復用）")
    a = ap.parse_args()
    train(Config.load(a.config), resume=a.resume, device_pref=a.device, max_steps=a.max_steps, stop_at=a.stop_at)


if __name__ == "__main__":
    main()
