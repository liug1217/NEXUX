"""清理 + 切分 + token 化：python scripts/prepare_data.py --config configs/small.json  或  --model general|code"""
import _bootstrap  # noqa: F401
import argparse
import json

from ownllm import registry
from ownllm.config import Config
from ownllm.data import prepare_dataset
from ownllm.tokenizer import OwnTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--model", choices=list(registry.MODELS), default=None, help="general / code（用該模型自己的設定與資料夾）")
    a = ap.parse_args()
    if not a.model and not a.config:
        ap.error("請指定 --model general|code 或 --config")
    cfg = Config.load(a.config or registry.model_dir(a.model) / "config" / "train.json")
    if a.model:
        registry.check_config(a.model, cfg)
        registry.check_datasets(a.model, cfg.resolve(cfg.data.raw_dir))
    tok = OwnTokenizer.load(cfg.resolve(cfg.data.tokenizer_path))
    meta = prepare_dataset(cfg.resolve(cfg.data.raw_dir), tok, cfg.resolve(cfg.data.processed_dir),
                           cfg.data.val_ratio, cfg.data.seed, cfg.data.repeat)
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
