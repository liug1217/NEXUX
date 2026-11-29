"""CPU 預處理（在本機做，不佔 Kaggle GPU 時間）：訓練該模型專屬的分詞器 → token 化 → 切分成 train.bin / val.bin。

python scripts/prepare_model.py --model general
python scripts/prepare_model.py --model code
輸出全部在 models/<模型>/tokenizer/ 與 models/<模型>/datasets/processed/
"""
import _bootstrap  # noqa: F401
import argparse
import hashlib
import json
import time

from ownllm import registry
from ownllm.config import Config
from ownllm.data import load_documents, prepare_dataset, weighted_docs
from ownllm.tokenizer import OwnTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(registry.MODELS), required=True)
    a = ap.parse_args()
    cfg = Config.load(registry.model_dir(a.model) / "config" / "train.json")
    registry.check_config(a.model, cfg)
    raw = cfg.resolve(cfg.data.raw_dir)
    registry.check_datasets(a.model, raw)
    t0 = time.time()
    docs, files, groups = load_documents(raw, with_groups=True)
    print(f"[{a.model}] {len(files)} 檔、{len(docs):,} 份文件、{sum(map(len, docs)) / 1e6:.1f}M 字")
    tok = OwnTokenizer.train(weighted_docs(docs, groups, cfg.data.repeat), cfg.data.vocab_size, cfg.data.min_frequency)
    tok_path = cfg.resolve(cfg.data.tokenizer_path)
    tok.save(tok_path)
    del docs, files, groups
    print(f"  分詞器 vocab {tok.vocab_size}（{time.time() - t0:.0f} 秒）")
    proc = cfg.resolve(cfg.data.processed_dir)
    meta = prepare_dataset(raw, tok, proc, cfg.data.val_ratio, cfg.data.seed, cfg.data.repeat)
    (proc / "tokenizer.sha256").write_text(hashlib.sha256(tok_path.read_bytes()).hexdigest())
    print(f"  訓練 {meta['train_tokens'] / 1e6:.1f}M tokens、驗證 {meta['val_tokens'] / 1e6:.2f}M tokens（共 {time.time() - t0:.0f} 秒）")
    print("  " + json.dumps(meta["train_tokens_per_group"], ensure_ascii=False))


if __name__ == "__main__":
    main()
