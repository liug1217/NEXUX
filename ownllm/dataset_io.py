"""標準資料格式（docs/DATA_FORMAT.md）的讀寫與驗證。"""
from __future__ import annotations

import hashlib
import json
import shutil
import time
from pathlib import Path
from typing import Iterator

from .config import PROJECT_ROOT

STANDARD_DIR = PROJECT_ROOT / "data" / "standard"
SHARD_BYTES = 64 * 2**20
TYPES = {"chat", "code", "text"}
ALLOWED_LICENSE_WORDS = ("PSF", "MIT", "BSD", "Apache", "ISC", "0BSD", "BlueOak", "Unlicense", "CC0", "原創", "Zlib",
                         "CC BY-SA", "政府資料開放授權")  # 後兩者經使用者 2026-11-28 同意加入


def validate_record(r: dict) -> None:
    for k in ("id", "type", "lang", "source", "license"):
        if not isinstance(r.get(k), str) or not r[k]:
            raise ValueError(f"欄位 {k} 缺少或不是字串：{str(r)[:120]}")
    if r["type"] not in TYPES:
        raise ValueError(f"{r['id']}: type 必須是 {TYPES}")
    if not any(w.lower() in r["license"].lower() for w in ALLOWED_LICENSE_WORDS):
        raise ValueError(f"{r['id']}: 授權不在允許清單：{r['license']}")
    if r["type"] == "chat":
        msgs = r.get("messages")
        if not isinstance(msgs, list) or len(msgs) < 2 or msgs[0].get("role") != "user":
            raise ValueError(f"{r['id']}: messages 至少一組且必須由 user 開頭")
        for m in msgs:
            if m.get("role") not in ("user", "assistant") or not isinstance(m.get("content"), str) or not m["content"].strip():
                raise ValueError(f"{r['id']}: messages 格式錯誤")
    else:
        if not isinstance(r.get("text"), str) or not r["text"].strip():
            raise ValueError(f"{r['id']}: text 缺少或為空")
    if "tags" in r and not (isinstance(r["tags"], list) and all(isinstance(t, str) for t in r["tags"])):
        raise ValueError(f"{r['id']}: tags 必須是字串陣列")


class DatasetWriter:
    """寫入一個標準資料集：自動編號、去重、驗證、分檔、統計、資料卡。"""

    def __init__(self, name: str, card: str, root: Path = STANDARD_DIR):
        self.name = name
        self.card = card
        self.dir = root / name
        if self.dir.exists():
            shutil.rmtree(self.dir)
        self.dir.mkdir(parents=True)
        self.n = 0
        self.shard = 0
        self.f = None
        self.seen: set[str] = set()
        self.dups = 0
        self.stats = {"records": 0, "chars": 0, "by_type": {}, "by_lang": {}, "by_license": {}}
        self._open()

    def _open(self):
        if self.f:
            self.f.close()
        self.path = self.dir / f"data-{self.shard:05d}.jsonl"
        self.f = open(self.path, "w", encoding="utf-8", newline="\n")
        self.bytes = 0

    def add(self, type: str, lang: str, source: str, license: str, *, text: str | None = None,
            messages: list | None = None, tags: list | None = None) -> bool:
        body = text if type != "chat" else json.dumps(messages, ensure_ascii=False)
        h = hashlib.sha256(body.encode("utf-8")).hexdigest()
        if h in self.seen:
            self.dups += 1
            return False
        self.seen.add(h)
        self.n += 1
        r = {"id": f"{self.name}-{self.n:06d}", "type": type, "lang": lang, "source": source, "license": license}
        if tags:
            r["tags"] = tags
        if type == "chat":
            r["messages"] = messages
        else:
            r["text"] = text
        validate_record(r)
        line = json.dumps(r, ensure_ascii=False) + "\n"
        if self.bytes and self.bytes + len(line.encode("utf-8")) > SHARD_BYTES:
            self.shard += 1
            self._open()
        self.f.write(line)
        self.bytes += len(line.encode("utf-8"))
        s = self.stats
        s["records"] += 1
        s["chars"] += len(body)
        for key, val in (("by_type", type), ("by_lang", lang), ("by_license", license)):
            s[key][val] = s[key].get(val, 0) + 1
        return True

    def close(self) -> dict:
        self.f.close()
        self.stats["duplicates_skipped"] = self.dups
        self.stats["shards"] = self.shard + 1
        self.stats["built_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        (self.dir / "stats.json").write_text(json.dumps(self.stats, ensure_ascii=False, indent=2), encoding="utf-8")
        s = self.stats
        card = (f"# {self.name}\n\n{self.card.strip()}\n\n## 統計\n\n"
                f"- 筆數：{s['records']:,}\n- 字元數：{s['chars']:,}\n- 類型：{s['by_type']}\n- 語言：{s['by_lang']}\n"
                f"- 授權：{s['by_license']}\n- 去除重複：{self.dups}\n- 產生時間：{s['built_at']}\n")
        (self.dir / "dataset_card.md").write_text(card, encoding="utf-8")
        print(f"[{self.name}] {s['records']:,} 筆、{s['chars'] / 1e6:.1f}M 字元、{s['shards']} 個分檔（重複 {self.dups}）")
        return self.stats


def iter_records(dataset_dir: Path) -> Iterator[dict]:
    for p in sorted(Path(dataset_dir).glob("*.jsonl")):
        with open(p, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)
