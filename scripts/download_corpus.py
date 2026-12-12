"""從 data/sources.yaml 登記的公開來源下載語料，存成 NEXUX 標準 JSONL。

  python scripts/download_corpus.py --list
  python scripts/download_corpus.py --source zhwiki --max_docs 200000 --to_traditional
  python scripts/download_corpus.py --source code_python --max_docs 100000

採串流下載，不會一次把整個資料集載入記憶體。需要：pip install datasets
"""

from __future__ import annotations

import argparse
import os
import sys

import yaml

import _bootstrap  # noqa: F401
from nexux.corpus import JsonlWriter

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description="下載公開語料")
    ap.add_argument("--source", help="data/sources.yaml 裡的來源名稱")
    ap.add_argument("--list", action="store_true", help="列出所有來源")
    ap.add_argument("--max_docs", type=int, default=100000, help="最多下載幾篇")
    ap.add_argument("--min_chars", type=int, default=200, help="太短的文章不要")
    ap.add_argument("--max_chars", type=int, default=50000, help="太長的文章截斷")
    ap.add_argument("--to_traditional", action="store_true", help="簡體轉繁體（台灣用語）")
    ap.add_argument("--out", help="輸出檔（預設用 sources.yaml 的 out）")
    ap.add_argument("--sources_file", default="data/sources.yaml")
    args = ap.parse_args()

    with open(args.sources_file, encoding="utf-8") as f:
        sources = yaml.safe_load(f)["sources"]

    if args.list or not args.source:
        for name, s in sources.items():
            print(f"{name:<14} {s['kind']:<9} {s['license']:<28} {s['description']}")
        return
    if args.source not in sources:
        sys.exit(f"找不到來源 {args.source}，可用：{', '.join(sources)}")
    src = sources[args.source]

    try:
        from datasets import load_dataset
    except ImportError:
        sys.exit("需要先安裝：pip install datasets")

    convert = None
    if args.to_traditional:
        try:
            import opencc
            convert = opencc.OpenCC("s2twp").convert
        except ImportError:
            sys.exit("轉繁體需要：pip install opencc-python-reimplemented")

    ds = load_dataset(src["hf_dataset"], src.get("hf_config"), split=src.get("split", "train"),
                      streaming=True)
    allowed = {l.lower() for l in src.get("allowed_licenses", [])}
    out = args.out or src["out"]
    print(f"下載 {args.source} → {out}（最多 {args.max_docs:,} 篇）")

    seen = 0
    with JsonlWriter(out) as w:
        for row in ds:
            seen += 1
            text = row.get(src["text_field"])
            if not isinstance(text, str) or len(text) < args.min_chars:
                continue
            lic = src["license"]
            if allowed:
                lic = str(row.get(src.get("license_field", "license"), "")).lower()
                if lic not in allowed:
                    continue
            text = text[: args.max_chars]
            if convert:
                text = convert(text)
            rec = {"text": text, "source": args.source, "lang": src.get("lang", ""), "license": lic}
            if row.get("title"):
                rec["title"] = row["title"] if not convert else convert(row["title"])
            w.write(rec)
            if w.written % 10000 == 0 and w.written:
                print(f"  已寫入 {w.written:,} 篇（看過 {seen:,} 篇）")
            if w.written >= args.max_docs:
                break
    print(f"完成：寫入 {w.written:,} 篇，略過 {w.skipped:,} 篇重複")


if __name__ == "__main__":
    main()
    # 串流下載提前停止時，datasets 的背景下載執行緒會讓程式卡住無法結束。
    # 檔案已經寫完並關閉，直接結束程式。
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
