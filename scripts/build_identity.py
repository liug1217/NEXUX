"""從 data/identity/profile.yaml 產生 NEXUX-1 的身分對話語料。

  python scripts/build_identity.py

輸出 data/corpus/identity/identity.jsonl。每個問法會各產生兩筆資料：
一筆有系統提示詞、一筆沒有，讓 NEXUX-1 在兩種情況下都認得自己。
"""

from __future__ import annotations

import argparse
import sys

import yaml

import _bootstrap  # noqa: F401
from nexux.corpus import JsonlWriter

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PLACEHOLDER = "【待"


class _Vars(dict):
    def __missing__(self, key):
        raise KeyError(f"profile.yaml 沒有變數 {{{key}}}")


def main():
    ap = argparse.ArgumentParser(description="產生 NEXUX-1 身分語料")
    ap.add_argument("--profile", default="data/identity/profile.yaml")
    ap.add_argument("--out", default="data/corpus/identity/identity.jsonl")
    ap.add_argument("--allow_placeholders", action="store_true",
                    help="仍有【待 CEO 填寫】時也照樣輸出那些題目（預設會跳過）")
    args = ap.parse_args()

    with open(args.profile, encoding="utf-8") as f:
        profile = yaml.safe_load(f)

    variables = _Vars({k: v for k, v in profile.items() if isinstance(v, str)})
    system_prompt = profile["system_prompt"].format_map(variables)

    pending = sorted(k for k, v in variables.items() if PLACEHOLDER in v)
    skipped_intents = []

    with JsonlWriter(args.out) as w:
        for item in profile["qa"]:
            answer = str(item["answer"]).format_map(variables).strip()
            if PLACEHOLDER in answer and not args.allow_placeholders:
                skipped_intents.append(item["intent"])
                continue
            for q in item["questions"]:
                q = str(q).strip()
                base = {"source": "nexux_identity", "tags": ["identity", item["intent"]]}
                w.write({"messages": [{"role": "system", "content": system_prompt},
                                      {"role": "user", "content": q},
                                      {"role": "assistant", "content": answer}], **base})
                w.write({"messages": [{"role": "user", "content": q},
                                      {"role": "assistant", "content": answer}], **base})

    print(f"完成：產生 {w.written} 筆身分對話 → {args.out}")
    if pending:
        print(f"\n⚠ 以下欄位還沒填：{', '.join(pending)}（請編輯 {args.profile}）")
    if skipped_intents:
        print(f"⚠ 因為答案含未填欄位而先跳過的主題：{', '.join(skipped_intents)}")


if __name__ == "__main__":
    main()
