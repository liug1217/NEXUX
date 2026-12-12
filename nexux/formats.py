"""多格式語料讀取。原則：每種格式有自己的用途，只放在對應的資料夾。

格式用途（完整說明見 docs/DATA_SPEC.md）：
  .jsonl     標準格式：一行一筆、可串流、可附加 → 所有語料資料夾
  .parquet   大型資料集：欄式壓縮、讀取快 → pretrain/、code/（下載的公開大型語料）
  .txt       長篇純文字：書籍、文章 → pretrain/
  .md        結構化文件：技術文件、教學（標題、列表、程式碼區塊）→ pretrain/
  程式碼檔   原始程式碼（.py .js …）：保留完整檔案 → code/
  .csv .tsv  表格：團隊用試算表撰寫的問答 → sft/
  .gz        壓縮：大型 .jsonl / .txt / .md 省空間 → 同原格式的資料夾
  .json      不當語料：用於設定與中繼資料；要當語料請放 data/raw/ 再轉成 JSONL
  .yaml      設定檔（configs/、data/identity/profile.yaml）

放錯資料夾的檔案不會被訓練讀取，validate_corpus.py 會列出來。
data/raw/ 不受限制，可以放任何格式，用 convert_to_jsonl.py 轉成 JSONL。
"""

from __future__ import annotations

import csv
import gzip
import io
import json
from pathlib import Path
from typing import Iterator

TEXT_EXT = {".txt", ".md"}
CODE_EXT = {
    ".py": "python", ".js": "javascript", ".jsx": "javascript", ".ts": "typescript",
    ".tsx": "typescript", ".java": "java", ".c": "c", ".h": "c", ".cpp": "cpp",
    ".hpp": "cpp", ".cc": "cpp", ".cs": "csharp", ".go": "go", ".rs": "rust",
    ".rb": "ruby", ".php": "php", ".swift": "swift", ".kt": "kotlin", ".scala": "scala",
    ".sh": "shell", ".ps1": "powershell", ".sql": "sql", ".html": "html", ".css": "css",
    ".lua": "lua", ".dart": "dart", ".vue": "vue", ".r": "r",
}
DATA_EXT = {".jsonl", ".json", ".csv", ".tsv", ".parquet"}
SUPPORTED_EXT = TEXT_EXT | set(CODE_EXT) | DATA_EXT  # 讀取程式看得懂的全部格式（raw/ 轉檔用）

# 每個語料資料夾只收符合用途的格式
FOLDER_FORMATS = {
    "pretrain": {".jsonl", ".parquet", ".txt", ".md"},
    "code": {".jsonl", ".parquet"} | set(CODE_EXT),
    "sft": {".jsonl", ".csv", ".tsv"},
    "identity": {".jsonl"},  # 由 build_identity.py 從 profile.yaml 產生
}
GZ_OK = {".jsonl", ".txt", ".md"}  # 只有這些格式需要 .gz 壓縮

SKIP_DIRS = {"__pycache__", ".git", "node_modules", ".venv", "venv", ".ipynb_checkpoints"}
SKIP_FILES = {"README.md", ".gitkeep", ".DS_Store", "Thumbs.db"}

TEXT_FIELDS = ["text", "content", "body", "article"]
QA_PAIRS = [("question", "answer"), ("instruction", "output"), ("prompt", "response"),
            ("query", "response"), ("input", "output"), ("問題", "答案"), ("問", "答")]
ROLE_MAP = {"human": "user", "user": "user", "gpt": "assistant", "assistant": "assistant",
            "bot": "assistant", "system": "system"}


def file_ext(path: Path) -> tuple[str, bool]:
    """回傳 (真正的副檔名, 是否 gzip 壓縮)。data.jsonl.gz → (".jsonl", True)。"""
    suffixes = [s.lower() for s in path.suffixes]
    if suffixes and suffixes[-1] == ".gz":
        return (suffixes[-2] if len(suffixes) >= 2 else ""), True
    return (suffixes[-1] if suffixes else ""), False


def folder_kind(path: Path) -> str | None:
    """檔案位在哪個語料資料夾：data/corpus/<pretrain|code|sft|identity>/...；其他位置回傳 None。"""
    parts = Path(path).resolve().parts
    for i in range(len(parts) - 1):
        if parts[i] == "corpus" and parts[i + 1] in FOLDER_FORMATS:
            return parts[i + 1]
    return None


def check_format(path: Path) -> str | None:
    """檢查檔案格式是否符合所在資料夾的用途。可用回傳 None，否則回傳原因。"""
    ext, gz = file_ext(path)
    if ext not in SUPPORTED_EXT:
        return f"不支援的格式（{ext or '無副檔名'}）"
    if gz and ext not in GZ_OK:
        return f"{ext} 不需要 .gz 壓縮（只有 .jsonl、.txt、.md 用 .gz）"
    kind = folder_kind(path)
    if kind and ext not in FOLDER_FORMATS[kind]:
        allowed = sorted(FOLDER_FORMATS[kind] - set(CODE_EXT))
        if kind == "code":
            allowed.append("程式碼檔")
        hint = "；.json 請放 data/raw/ 再轉成 JSONL" if ext == ".json" else ""
        return f"{ext} 不是 {kind}/ 的用途格式（這裡用：{'、'.join(allowed)}）{hint}"
    return None


def scan_files(path: str | Path) -> tuple[list[Path], list[tuple[Path, str]]]:
    """掃描檔案或資料夾，回傳 (可用的檔案, [(不適用的檔案, 原因)])。"""
    p = Path(path)
    if p.is_file():
        candidates = [p]
    elif p.is_dir():
        candidates = sorted(f for f in p.rglob("*") if f.is_file()
                            and not SKIP_DIRS.intersection(f.relative_to(p).parts))
    else:
        return [], []
    ok, rejected = [], []
    for f in candidates:
        if f.name in SKIP_FILES:
            continue
        reason = check_format(f)
        if reason:
            rejected.append((f, reason))
        else:
            ok.append(f)
    return ok, rejected


def corpus_files(path: str | Path) -> list[Path]:
    """可用的語料檔（符合所在資料夾用途的格式）。"""
    return scan_files(path)[0]


def read_text_file(path: Path) -> str:
    """依序嘗試 UTF-8、Big5（繁中常見）、GB18030（簡中常見）。支援 .gz。"""
    raw = path.read_bytes()
    if file_ext(path)[1]:
        raw = gzip.decompress(raw)
    for enc in ("utf-8-sig", "cp950", "gb18030"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def chunk_text(text: str, max_chars: int = 20000) -> list[str]:
    """長文依段落切成不超過 max_chars 的區塊。"""
    text = text.replace("\r\n", "\n").strip()
    if len(text) <= max_chars:
        return [text] if text else []
    chunks, buf = [], ""
    for para in text.split("\n\n"):
        if buf and len(buf) + len(para) + 2 > max_chars:
            chunks.append(buf.strip())
            buf = ""
        while len(para) > max_chars:
            chunks.append(para[:max_chars])
            para = para[max_chars:]
        buf += para + "\n\n"
    if buf.strip():
        chunks.append(buf.strip())
    return chunks


def iter_rows(path: Path) -> Iterator[tuple[int, object]]:
    """結構化檔案逐筆讀出 (位置, 資料)。JSONL 壞掉的行回傳 (行號, JSONDecodeError)。"""
    ext, _ = file_ext(path)
    if ext == ".jsonl":
        # 只用 \n 切行：splitlines() 會把文章裡的 U+2028 等字元也當成換行，把一筆資料切壞
        for lineno, line in enumerate(read_text_file(path).split("\n"), 1):
            line = line.strip()
            if line:
                try:
                    yield lineno, json.loads(line)
                except json.JSONDecodeError as e:
                    yield lineno, e
    elif ext == ".json":
        try:
            data = json.loads(read_text_file(path))
        except json.JSONDecodeError as e:
            yield 1, e
            return
        if isinstance(data, dict):
            data = data["data"] if isinstance(data.get("data"), list) else [data]
        for i, row in enumerate(data if isinstance(data, list) else [data], 1):
            yield i, row
    elif ext in (".csv", ".tsv"):
        reader = csv.DictReader(io.StringIO(read_text_file(path), newline=""),
                                delimiter="\t" if ext == ".tsv" else ",")
        for i, row in enumerate(reader, 2):  # 第 1 行是欄位名稱
            yield i, row
    elif ext == ".parquet":
        try:
            import pyarrow.parquet as pq
        except ImportError as e:
            raise ImportError(f"讀 {path.name} 需要 pyarrow：pip install pyarrow") from e
        i = 0
        for batch in pq.ParquetFile(path).iter_batches(batch_size=1000):
            for row in batch.to_pylist():
                i += 1
                yield i, row


def normalize_messages(msgs) -> list[dict] | None:
    out = []
    for m in msgs:
        if not isinstance(m, dict):
            return None
        role = ROLE_MAP.get(str(m.get("role", m.get("from", ""))).lower())
        content = m.get("content", m.get("value"))
        if role is None or not isinstance(content, str):
            return None
        out.append({"role": role, "content": content.strip()})
    return out


def row_to_record(row: dict, text_field: str = "", q_field: str = "", a_field: str = "") -> dict | None:
    """把一筆結構化資料轉成 NEXUX 標準資料；認不出來就回傳 None。"""
    if not isinstance(row, dict):
        return None
    keep = {k: row[k] for k in ("id", "source", "lang", "license", "tags") if k in row}

    if isinstance(row.get("messages"), list) and not (q_field or text_field):
        return {**row}  # 已經是標準對話格式，原樣保留讓檢查工具指出問題
    if isinstance(row.get("conversations"), list):
        msgs = normalize_messages(row["conversations"])
        return {"messages": msgs, **keep} if msgs else None

    pairs = [(q_field, a_field)] if q_field and a_field else QA_PAIRS
    for qf, af in pairs:
        q, a = row.get(qf), row.get(af)
        if isinstance(q, str) and isinstance(a, str) and q.strip() and a.strip():
            if qf == "instruction" and isinstance(row.get("input"), str) and row["input"].strip():
                q = q.strip() + "\n\n" + row["input"].strip()
            return {"messages": [{"role": "user", "content": q.strip()},
                                 {"role": "assistant", "content": a.strip()}], **keep}

    if "text" in row and not text_field:
        return {**row}  # 標準文字格式
    for tf in ([text_field] if text_field else TEXT_FIELDS):
        if isinstance(row.get(tf), str) and row[tf].strip():
            return {"text": row[tf].strip(), **keep}
    return None


def read_file(path: str | Path, text_field: str = "", q_field: str = "", a_field: str = "",
              chunk_chars: int = 20000) -> Iterator[tuple[int, object]]:
    """讀任何支援格式的檔案，回傳 (位置, 標準資料 dict / 錯誤)。

    錯誤以 Exception 物件回傳（不中斷），由呼叫端決定略過或回報。
    """
    path = Path(path)
    ext, _ = file_ext(path)
    if ext in CODE_EXT:
        code = read_text_file(path)
        if code.strip():
            yield 1, {"text": code, "lang": CODE_EXT[ext], "source": path.stem, "path": path.name}
    elif ext in TEXT_EXT:
        for i, chunk in enumerate(chunk_text(read_text_file(path), chunk_chars), 1):
            yield i, {"text": chunk, "source": path.stem}
    elif ext in DATA_EXT:
        for pos, row in iter_rows(path):
            if isinstance(row, Exception):
                yield pos, row
                continue
            rec = row_to_record(row, text_field, q_field, a_field)
            yield pos, rec if rec is not None else ValueError("認不出欄位（需要 text 或 messages 或問答欄位）")
