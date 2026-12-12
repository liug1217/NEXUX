"""把預訓練語料斷詞後存成 train.bin / val.bin，訓練時直接讀取。

建議用資料配方檔（每一版訓練資料一個檔，方便持續訓練時追溯）：
  python scripts/prepare_data.py --mix configs/data/v1.yaml

也可以直接指定：
  python scripts/prepare_data.py --inputs data/corpus/pretrain data/corpus/code:2 --out_dir data/processed/test
  （「:2」代表重複 2 次）

每篇文章結尾加上 <|endoftext|>，讓模型知道文章在哪裡結束。
"""

from __future__ import annotations

import argparse
import json
import sys
import zlib
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import _bootstrap  # noqa: F401
from nexux.corpus import iter_records
from nexux.tokenizer import NexuxTokenizer

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def parse_input(spec: str) -> dict:
    """'路徑:重複次數'，重複次數可省略。注意 Windows 路徑的磁碟代號（C:）。"""
    head, sep, tail = spec.rpartition(":")
    if sep and tail.isdigit() and head and len(head) > 1:
        return {"path": head, "repeat": int(tail)}
    return {"path": spec, "repeat": 1}


def load_mix(path: str) -> dict:
    import yaml

    with open(path, encoding="utf-8") as f:
        mix = yaml.safe_load(f)
    mix["inputs"] = [parse_input(i) if isinstance(i, str) else i for i in mix["inputs"]]
    return mix


def main():
    ap = argparse.ArgumentParser(description="預訓練語料 → train.bin / val.bin")
    ap.add_argument("--mix", help="資料配方檔，例如 configs/data/v1.yaml")
    ap.add_argument("--inputs", nargs="+", help="不用配方檔時，直接指定語料路徑")
    ap.add_argument("--tokenizer", default="tokenizer/nexux_tokenizer.json")
    ap.add_argument("--out_dir", default="data/processed/custom")
    ap.add_argument("--val_ratio", type=float, default=0.005, help="多少比例的文章拿來驗證")
    ap.add_argument("--batch", type=int, default=1000, help="一次斷詞幾篇")
    args = ap.parse_args()

    if args.mix:
        mix = load_mix(args.mix)
    elif args.inputs:
        mix = {"name": Path(args.out_dir).name, "out_dir": args.out_dir,
               "inputs": [parse_input(s) for s in args.inputs]}
    else:
        sys.exit("請用 --mix 指定資料配方檔，或用 --inputs 指定語料路徑")
    tokenizer_path = mix.get("tokenizer", args.tokenizer)
    val_ratio = float(mix.get("val_ratio", args.val_ratio))

    tok = NexuxTokenizer(tokenizer_path)
    if tok.vocab_size >= 2 ** 16:
        sys.exit("詞彙量必須小於 65536 才能用 uint16 儲存")
    out = Path(mix["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    print(f"準備訓練資料 {mix['name']} → {out}")

    counts = {"train": 0, "val": 0}
    docs = {"train": 0, "val": 0}
    files = {s: open(out / f"{s}.bin", "wb") for s in counts}
    per_source = []

    def flush(texts: list[str], splits: list[str]):
        for ids, split in zip(tok.encode_batch(texts), splits):
            ids.append(tok.eot_id)
            np.asarray(ids, dtype=np.uint16).tofile(files[split])
            counts[split] += len(ids)
            docs[split] += 1

    try:
        for spec in mix["inputs"]:
            path, repeat = spec["path"], int(spec.get("repeat", 1))
            if not Path(path).exists():
                print(f"  ⚠ 找不到 {path}，略過")
                per_source.append({**spec, "tokens": 0, "missing": True})
                continue
            before = counts["train"] + counts["val"]
            for _ in range(repeat):
                texts, splits = [], []
                for rec in iter_records(path):
                    if "text" not in rec:
                        continue
                    # 用內容雜湊決定切分，重複執行結果一致
                    key = zlib.crc32(rec["text"][:2000].encode("utf-8")) % 100000
                    splits.append("val" if key < val_ratio * 100000 else "train")
                    texts.append(rec["text"])
                    if len(texts) >= args.batch:
                        flush(texts, splits)
                        texts, splits = [], []
                if texts:
                    flush(texts, splits)
            tokens = counts["train"] + counts["val"] - before
            per_source.append({**spec, "tokens": tokens})
            print(f"  {path} ×{repeat}：{tokens:,} tokens")
    finally:
        for f in files.values():
            f.close()

    total = counts["train"] + counts["val"]
    print(f"\n{'領域':<20} {'實際比例':>8} {'目標':>6} {'tokens':>16}")
    for s in per_source:
        share = s["tokens"] / total * 100 if total else 0
        print(f"{str(s.get('domain', s['path'])):<20} {share:>7.1f}% {str(s.get('target', '-')):>6} "
              f"{s['tokens']:>16,}")

    meta = {"name": mix["name"], "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "tokenizer": tokenizer_path, "vocab_size": tok.vocab_size, "dtype": "uint16",
            "train_tokens": counts["train"], "val_tokens": counts["val"],
            "train_docs": docs["train"], "val_docs": docs["val"], "sources": per_source}
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n完成：train {counts['train']:,} tokens（{docs['train']:,} 篇）、"
          f"val {counts['val']:,} tokens（{docs['val']:,} 篇）→ {out}")
    if counts["val"] == 0:
        print("⚠ 驗證集是空的（語料太少），請調高 val_ratio 或增加語料")


if __name__ == "__main__":
    main()
