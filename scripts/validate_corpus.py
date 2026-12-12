"""檢查語料資料夾：檔案格式是否符合資料夾用途、資料格式錯誤、重複資料、數量與字數統計。

  python scripts/validate_corpus.py               # 檢查 data/corpus 全部
  python scripts/validate_corpus.py data/corpus/sft

有格式錯誤時結束碼為 1，方便放進自動化流程。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import _bootstrap  # noqa: F401
from nexux.corpus import (CHAT_KINDS, TEXT_KINDS, folder_kind, make_id, read_file,
                          record_content, scan_files, validate_record)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def expected_kind(file: Path) -> str | None:
    """依所在語料資料夾判斷應該是文字語料還是對話語料。"""
    kind = folder_kind(file)
    if kind in TEXT_KINDS:
        return "text"
    if kind in CHAT_KINDS:
        return "chat"
    return None


def main():
    ap = argparse.ArgumentParser(description="檢查 NEXUX 語料")
    ap.add_argument("path", nargs="?", default="data/corpus")
    ap.add_argument("--show", type=int, default=5, help="每個檔案最多顯示幾個錯誤")
    args = ap.parse_args()

    files, rejected = scan_files(args.path)
    if rejected:
        print("✗ 以下檔案不符合所在資料夾的用途，訓練時不會讀取：")
        for f, reason in rejected:
            print(f"    {f}：{reason}")
        print()
    if not files:
        print(f"在 {args.path} 找不到任何可用的語料檔")
        sys.exit(1 if rejected else 0)

    seen: dict[str, str] = {}
    total_ok = total_err = total_dup = total_chars = 0
    print(f"{'檔案':<50} {'筆數':>8} {'錯誤':>6} {'重複':>6} {'字數':>12}")
    print("-" * 86)
    for file in files:
        expect = expected_kind(file)
        ok = err = dup = chars = 0
        messages = []
        try:
            items = list(read_file(file))
        except Exception as e:  # 例如缺少 pyarrow、檔案損毀
            items = [(0, e)]
        for lineno, rec in items:
            if isinstance(rec, json.JSONDecodeError):
                errs = [f"不是合法的 JSON：{rec.msg}"]
            elif isinstance(rec, Exception):
                errs = [str(rec)]
            else:
                errs = validate_record(rec, expect)
            if errs:
                err += 1
                if len(messages) < args.show:
                    messages.append(f"    第 {lineno} 筆：{'；'.join(errs)}")
                continue
            content = record_content(rec)
            key = make_id(content)
            if key in seen:
                dup += 1
                if len(messages) < args.show:
                    messages.append(f"    第 {lineno} 筆：和 {seen[key]} 重複")
            else:
                seen[key] = f"{file.name}:{lineno}"
            ok += 1
            chars += len(content)
        name = str(file)
        if len(name) > 50:
            name = "…" + name[-49:]
        print(f"{name:<50} {ok:>8} {err:>6} {dup:>6} {chars:>12,}")
        for m in messages:
            print(m)
        total_ok += ok
        total_err += err
        total_dup += dup
        total_chars += chars

    print("-" * 86)
    print(f"{'合計':<50} {total_ok:>8} {total_err:>6} {total_dup:>6} {total_chars:>12,}")
    if total_err or rejected:
        print(f"\n✗ 有 {total_err} 筆資料格式錯誤、{len(rejected)} 個檔案放錯資料夾，請修正後再訓練。")
        sys.exit(1)
    print("\n✓ 格式全部正確。" + (f"（有 {total_dup} 筆重複，建議清掉）" if total_dup else ""))


if __name__ == "__main__":
    main()
