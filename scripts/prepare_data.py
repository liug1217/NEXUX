"""清理 + 切分 + token 化：python scripts/prepare_data.py --config configs/small.json"""
import _bootstrap  # noqa: F401
import argparse
import json

from ownllm.config import Config
from ownllm.data import prepare_dataset
from ownllm.tokenizer import OwnTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    cfg = Config.load(a.config)
    tok = OwnTokenizer.load(cfg.resolve(cfg.data.tokenizer_path))
    meta = prepare_dataset(cfg.resolve(cfg.data.raw_dir), tok, cfg.resolve(cfg.data.processed_dir),
                           cfg.data.val_ratio, cfg.data.seed, cfg.data.repeat)
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
