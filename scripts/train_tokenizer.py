"""訓練 BPE tokenizer：python scripts/train_tokenizer.py --config configs/small.json  或  --model general|code"""
import _bootstrap  # noqa: F401
import argparse

from ownllm import registry
from ownllm.config import Config
from ownllm.data import load_documents, weighted_docs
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
    docs, files, groups = load_documents(cfg.resolve(cfg.data.raw_dir), with_groups=True)
    print(f"讀取 {len(files)} 個檔案、{len(docs)} 份文件、{sum(map(len, docs)):,} 個字元")
    # 依 data.repeat 加權，讓中文對話在詞表中也有足夠份量
    tok = OwnTokenizer.train(weighted_docs(docs, groups, cfg.data.repeat), cfg.data.vocab_size, cfg.data.min_frequency)
    out = cfg.resolve(cfg.data.tokenizer_path)
    tok.save(out)
    print(f"目標 vocab {cfg.data.vocab_size}，實際 vocab {tok.vocab_size}（資料少時會小於目標）")
    sample = "你好！我是我們自行訓練的 AI。"
    ids = tok.encode(sample)
    print(f"範例：{sample} → {len(ids)} tokens → 還原：{tok.decode(ids)}")
    print(f"已儲存：{out}")


if __name__ == "__main__":
    main()
