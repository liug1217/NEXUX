"""訓練 NEXUX 自己的 BPE 斷詞器（詞彙表完全由我們的語料學出來）。

  python scripts/train_tokenizer.py --config configs/tokenizer.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml
from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

import _bootstrap  # noqa: F401
from nexux.corpus import iter_records
from nexux.tokenizer import SPECIAL_TOKENS

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def iter_texts(inputs: list[str], max_chars: int):
    """每個來源平分字數上限，避免中文文章太多、程式碼完全沒被看到。"""
    budget = max_chars // max(len(inputs), 1)
    grand = 0
    for path in inputs:
        total = 0
        for rec in iter_records(path):
            if "messages" in rec:
                text = "\n".join(m["content"] for m in rec["messages"])
            else:
                text = rec["text"]
            yield text
            total += len(text)
            if total >= budget:
                break
        print(f"  {path}：讀入 {total:,} 字")
        grand += total
    print(f"  合計 {grand:,} 字")


def main():
    ap = argparse.ArgumentParser(description="訓練 NEXUX BPE 斷詞器")
    ap.add_argument("--config", default="configs/tokenizer.yaml")
    args = ap.parse_args()
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    tk = Tokenizer(models.BPE())
    # 用 NFC 而不是 NFKC：NFKC 會把中文全形標點「，」改成半形「,」
    tk.normalizer = normalizers.NFC()
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=cfg["vocab_size"],
        min_frequency=cfg.get("min_frequency", 2),
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )
    print(f"訓練斷詞器（詞彙量 {cfg['vocab_size']:,}）...")
    tk.train_from_iterator(iter_texts(cfg["inputs"], cfg.get("max_chars", 300_000_000)),
                           trainer=trainer)

    out = Path(cfg["output"])
    out.parent.mkdir(parents=True, exist_ok=True)
    tk.save(str(out))
    print(f"完成：{out}（實際詞彙量 {tk.get_vocab_size():,}）")

    sample = "你好！我是 NEXUX-1。def hello(): print('hi')"
    enc = tk.encode(sample)
    print(f"測試：{sample}\n  → {len(enc.ids)} 個 token：{enc.tokens[:20]}")


if __name__ == "__main__":
    main()
