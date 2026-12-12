"""把 data/raw/ 的原始資料整理成 NEXUX 標準 JSONL。

每個語料資料夾只收符合用途的格式（見 docs/DATA_SPEC.md）。不符合的資料
（例如 .json、欄位名稱不同的表格）先放 data/raw/，用這個工具統一欄位、
加上來源與授權、去除重複，輸出成 JSONL 再放進 data/corpus/。

可讀取：jsonl、json、csv、tsv、parquet、txt、md、程式碼（.py .js …）、.gz 壓縮檔

範例：
  python scripts/convert_to_jsonl.py data/raw/articles --kind pretrain --source company_docs --out data/corpus/pretrain/company_docs.jsonl
  python scripts/convert_to_jsonl.py data/raw/my_code --kind code --source nexux_code --license MIT --out data/corpus/code/nexux_code.jsonl
  python scripts/convert_to_jsonl.py data/raw/faq.csv --kind sft --q_field 問題 --a_field 答案 --out data/corpus/sft/faq.jsonl
"""

from __future__ import annotations

import argparse
import sys

import _bootstrap  # noqa: F401
from nexux.corpus import JsonlWriter
from nexux.formats import CODE_EXT, DATA_EXT, corpus_files, file_ext, read_file

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description="把各種格式整理成 NEXUX 標準 JSONL")
    ap.add_argument("inputs", nargs="+", help="檔案或資料夾（資料夾會遞迴處理）")
    ap.add_argument("--out", required=True, help="輸出的 .jsonl 檔")
    ap.add_argument("--kind", required=True, choices=["pretrain", "code", "sft"],
                    help="pretrain=一般文字、code=程式碼、sft=對話")
    ap.add_argument("--source", default="", help="資料來源名稱（預設用檔名）")
    ap.add_argument("--license", default="", help="資料授權，例如 MIT、CC BY-SA 4.0、internal")
    ap.add_argument("--lang", default="", help="語言，例如 zh、en（程式碼會自動判斷）")
    ap.add_argument("--text_field", default="", help="結構化資料的文字欄位名稱")
    ap.add_argument("--q_field", default="", help="問答資料的問題欄位")
    ap.add_argument("--a_field", default="", help="問答資料的回答欄位")
    ap.add_argument("--chunk_chars", type=int, default=20000, help="長文切塊的字數上限")
    ap.add_argument("--append", action="store_true", help="附加到既有檔案，而不是覆蓋")
    args = ap.parse_args()

    want_chat = args.kind == "sft"
    files = [f for inp in args.inputs for f in corpus_files(inp)]
    if not files:
        sys.exit("找不到任何支援格式的檔案")

    mismatched = unreadable = 0
    with JsonlWriter(args.out, append=args.append) as w:
        for f in files:
            ext = file_ext(f)[0]
            # 程式碼檔只收進 code；純文字檔（.txt .md）不收進 code
            if (ext in CODE_EXT) != (args.kind == "code") and ext not in DATA_EXT:
                mismatched += 1
                continue
            try:
                items = list(read_file(f, args.text_field, args.q_field, args.a_field, args.chunk_chars))
            except Exception as e:
                print(f"  ! 無法讀取 {f}：{e}", file=sys.stderr)
                unreadable += 1
                continue
            for _, rec in items:
                if not isinstance(rec, dict):
                    continue
                if ("messages" in rec) != want_chat:
                    mismatched += 1
                    continue
                if args.source:
                    rec["source"] = args.source
                if args.license:
                    rec["license"] = args.license
                if args.lang and "lang" not in rec:
                    rec["lang"] = args.lang
                w.write(rec)

    print(f"完成：寫入 {w.written} 筆 → {args.out}")
    print(f"  略過：重複或格式不符 {w.skipped} 筆、類型不符 {mismatched} 筆、讀取失敗 {unreadable} 個檔案")


if __name__ == "__main__":
    main()
