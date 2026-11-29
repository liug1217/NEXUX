"""訓練：
  python scripts/train.py --model general        # NEXUX-1 General（設定：models/nexux-1-general/config/train.json）
  python scripts/train.py --model code           # NEXUX-1 Code（設定：models/nexux-1-code/config/train.json）
  python scripts/train.py --config configs/small.json   # 舊用法照常可用
選項：[--resume auto] [--device cpu] [--max-steps N] [--stop-at N]
用 --model 時，資料、分詞器、checkpoint、紀錄都必須在該模型自己的資料夾，寫到另一個模型的資料夾會直接報錯。
"""
import _bootstrap  # noqa: F401
import argparse
import shutil

from ownllm import registry
from ownllm.config import Config
from ownllm.trainer import train


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(registry.MODELS), default=None, help="general / code")
    ap.add_argument("--config", default=None)
    ap.add_argument("--resume", default=None, help="'auto' = <out_dir>/<run_name>/ckpt_last.pt，或指定檔案路徑")
    ap.add_argument("--device", default="auto", help="auto / cuda / cpu")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--stop-at", type=int, default=None, help="在第 N 步保存後停止（測試中斷恢復用）")
    a = ap.parse_args()
    if not a.model and not a.config:
        ap.error("請指定 --model general|code 或 --config")
    path = a.config or registry.model_dir(a.model) / "config" / "train.json"
    cfg = Config.load(path)
    if a.model:
        registry.check_config(a.model, cfg)
        registry.check_datasets(a.model, cfg.resolve(cfg.data.raw_dir))
        if a.resume and a.resume != "auto":
            registry.check_path(a.model, a.resume)
        tok = cfg.resolve(cfg.data.tokenizer_path)
        if not tok.exists():
            raise SystemExit(f"{tok} 不存在：請先執行 python scripts/train_tokenizer.py --model {a.model}")
        print(f"[{registry.get(a.model)['name']}] 設定 {path}")
    result = train(cfg, resume=a.resume, device_pref=a.device, max_steps=a.max_steps, stop_at=a.stop_at)
    if a.model:   # 訓練紀錄另存一份到 logs/
        logs = registry.check_path(a.model, f"{registry.get(a.model)['dir']}/logs")
        logs.mkdir(parents=True, exist_ok=True)
        m = cfg.run_dir / "metrics.csv"
        if m.exists():
            shutil.copy(m, logs / "metrics.csv")


if __name__ == "__main__":
    main()
