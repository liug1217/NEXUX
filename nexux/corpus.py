"""NEXUX 語料工具：讀寫與格式檢查。

每種格式有自己的用途（見 nexux/formats.py），標準格式是 JSONL（一行一筆 JSON）。
不論檔案格式為何，讀進來後都會變成以下兩種標準資料：

1. 文字語料（pretrain / code）
   {"id": "...", "text": "內容", "source": "來源", "lang": "zh", "license": "授權"}
   必填只有 text。

2. 對話語料（sft / identity）
   {"id": "...", "messages": [
       {"role": "system", "content": "..."},      # 選填
       {"role": "user", "content": "..."},
       {"role": "assistant", "content": "..."}
   ], "source": "...", "tags": ["..."]}
   必填 messages，至少一則 user、一則 assistant，而且最後一則必須是 assistant。

完整規範見 docs/DATA_SPEC.md。
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Iterable, Iterator

from .formats import corpus_files, folder_kind, read_file, scan_files  # noqa: F401

VALID_ROLES = {"system", "user", "assistant"}
TEXT_KINDS = {"pretrain", "code"}
CHAT_KINDS = {"sft", "identity"}


def make_id(content: str) -> str:
    """用內容的雜湊當 id，也用來去除重複資料。"""
    return hashlib.sha1(content.encode("utf-8")).hexdigest()[:16]


def record_kind(rec: dict) -> str:
    """判斷一筆資料是對話語料（chat）還是文字語料（text）。"""
    return "chat" if "messages" in rec else "text"


def record_content(rec: dict) -> str:
    """取出一筆資料的完整文字內容（用於去重與統計）。"""
    if "messages" in rec:
        return "\n".join(f"{m.get('role')}:{m.get('content')}" for m in rec["messages"])
    return rec.get("text", "")


def validate_record(rec, expect: str | None = None) -> list[str]:
    """檢查一筆資料，回傳錯誤訊息清單（空清單代表沒問題）。

    expect: "text" 或 "chat"，指定這個資料夾應該放哪一種。
    """
    if not isinstance(rec, dict):
        return ["每一行必須是 JSON 物件 {...}"]
    kind = record_kind(rec)
    errors = []
    if expect and kind != expect:
        need = "text 欄位" if expect == "text" else "messages 欄位"
        errors.append(f"這個資料夾需要 {need}")
        return errors

    if kind == "text":
        text = rec.get("text")
        if not isinstance(text, str) or not text.strip():
            errors.append("text 必須是非空字串")
    else:
        msgs = rec.get("messages")
        if not isinstance(msgs, list) or not msgs:
            return ["messages 必須是非空陣列"]
        for i, m in enumerate(msgs):
            if not isinstance(m, dict):
                errors.append(f"messages[{i}] 必須是物件")
                continue
            if m.get("role") not in VALID_ROLES:
                errors.append(f"messages[{i}].role 必須是 system / user / assistant")
            c = m.get("content")
            if not isinstance(c, str) or not c.strip():
                errors.append(f"messages[{i}].content 必須是非空字串")
            if m.get("role") == "system" and i != 0:
                errors.append("system 訊息只能放在第一則")
        roles = [m.get("role") for m in msgs if isinstance(m, dict)]
        if "user" not in roles:
            errors.append("至少要有一則 user 訊息")
        if not roles or roles[-1] != "assistant":
            errors.append("最後一則訊息必須是 assistant")

    for key in ("id", "source", "lang", "license"):
        if key in rec and not isinstance(rec[key], str):
            errors.append(f"{key} 必須是字串")
    if "tags" in rec and not (
        isinstance(rec["tags"], list) and all(isinstance(t, str) for t in rec["tags"])
    ):
        errors.append("tags 必須是字串陣列")
    return errors


def iter_records(path: str | Path) -> Iterator[dict]:
    """讀一個檔案或整個資料夾，只回傳格式正確的資料。

    只讀符合資料夾用途的格式（見 nexux/formats.py），放錯的檔案會略過並提醒。
    """
    files, rejected = scan_files(path)
    if rejected:
        print(f"  ⚠ {path}：略過 {len(rejected)} 個不符合資料夾用途的檔案"
              f"（執行 scripts/validate_corpus.py 查看）", file=sys.stderr)
    for file in files:
        for _, rec in read_file(file):
            if isinstance(rec, dict) and not validate_record(rec):
                yield rec


class JsonlWriter:
    """寫 JSONL，自動補 id 並去除重複資料。"""

    def __init__(self, path: str | Path, append: bool = False, dedupe: bool = True):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.seen: set[str] = set()
        self.dedupe = dedupe
        if append and self.path.exists():
            for rec in iter_records(self.path):
                self.seen.add(make_id(record_content(rec)))
        self.f = open(self.path, "a" if append else "w", encoding="utf-8")
        self.written = 0
        self.skipped = 0

    def write(self, rec: dict) -> bool:
        errors = validate_record(rec)
        if errors:
            self.skipped += 1
            return False
        key = make_id(record_content(rec))
        if self.dedupe and key in self.seen:
            self.skipped += 1
            return False
        self.seen.add(key)
        rec.setdefault("id", key)
        self.f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.written += 1
        return True

    def write_all(self, recs: Iterable[dict]) -> None:
        for r in recs:
            self.write(r)

    def close(self) -> None:
        self.f.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
