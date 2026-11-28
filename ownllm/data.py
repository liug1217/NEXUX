"""資料讀取、清理、對話格式化、切分、token 化與 Dataset。

原始資料放在 data/raw/ 底下（可多層子資料夾）：
  *.txt                     ：一般文字，以「空白行」分段，每段視為一份文件
  *.jsonl                   ：標準格式（docs/DATA_FORMAT.md）或舊對話格式 {"messages": [...]}
  *.py *.js *.html *.htm *.css：程式碼，整個檔案視為一份文件
data/raw/ 下第一層子資料夾名稱 = 資料群組，可在設定檔 data.repeat 指定訓練時重複幾次（加權）。
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import unicodedata
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .tokenizer import ASSISTANT, END, USER, OwnTokenizer

_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f​﻿]")
TEXT_EXTS = {".txt"}
DIALOGUE_EXTS = {".jsonl"}
CODE_EXTS = {".py", ".js", ".html", ".htm", ".css"}


def clean_text(s: str) -> str:
    """NFC 正規化、統一換行、移除控制字元與行尾空白、壓縮多餘空行。
    不用 NFKC，避免把中文全形標點（，。？）轉成半形。"""
    s = unicodedata.normalize("NFC", s)
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = _CTRL.sub("", s)
    s = "\n".join(line.rstrip() for line in s.split("\n"))
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def clean_code(s: str) -> str:
    """程式碼只做最小清理：統一換行、移除控制字元（tab 保留）與行尾空白，不改縮排。"""
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = _CTRL.sub("", s)
    s = "\n".join(line.rstrip() for line in s.split("\n"))
    s = re.sub(r"\n{4,}", "\n\n\n", s)
    return s.strip("\n") + "\n"


def format_dialogue(messages: list[dict], add_generation_prompt: bool = False) -> str:
    """對話 → 模型看到的文字。訓練與推論共用同一個格式。
    內容只做輕度清理（保留程式碼縮排與空行）。"""
    parts = []
    for m in messages:
        tag = USER if m["role"] == "user" else ASSISTANT
        content = clean_code(m["content"]).strip("\n")
        parts.append(f"{tag}{content}{END}")
    if add_generation_prompt:
        parts.append(ASSISTANT)
    return "".join(parts)


def load_documents(raw_dir: str | Path, with_groups: bool = False):
    """回傳 (文件列表, 來源檔案列表[, 每份文件所屬群組])。排序後讀取，保證可重複。"""
    raw_dir = Path(raw_dir)
    docs: list[str] = []
    groups: list[str] = []
    exts = TEXT_EXTS | DIALOGUE_EXTS | CODE_EXTS
    files = sorted(p for p in raw_dir.rglob("*") if p.is_file() and p.suffix.lower() in exts)
    for p in files:
        rel = p.relative_to(raw_dir)
        group = rel.parts[0] if len(rel.parts) > 1 else "_root"
        text = p.read_text(encoding="utf-8")
        ext = p.suffix.lower()
        if ext in TEXT_EXTS:
            new = [para.strip() for para in re.split(r"\n\s*\n", clean_text(text)) if para.strip()]
        elif ext in CODE_EXTS:
            new = [clean_code(text)] if text.strip() else []
        else:
            new = []
            # 只依 \n 切行：splitlines() 會把 JSON 字串內的 U+2028 等字元也當換行，切壞紀錄
            for ln, line in enumerate(text.split("\n"), 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    if "messages" in obj:   # 對話（標準格式 type=chat 或舊格式）
                        msgs = obj["messages"]
                        assert all(m["role"] in ("user", "assistant") for m in msgs)
                        new.append(format_dialogue(msgs))
                    else:                   # 標準格式 type=code / text：一筆就是一份文件
                        t = obj["text"]
                        new.append(clean_code(t) if obj.get("type") == "code" else clean_text(t))
                except Exception as e:  # noqa: BLE001
                    raise ValueError(f"{p}:{ln} 格式錯誤：{e}") from e
        docs.extend(new)
        groups.extend([group] * len(new))
    if with_groups:
        return docs, [str(p) for p in files], groups
    return docs, [str(p) for p in files]


def weighted_docs(docs: list[str], groups: list[str], repeat: dict | None):
    """依群組權重產生（可重複的）文件序列，用於 tokenizer 訓練。"""
    repeat = repeat or {}
    for d, g in zip(docs, groups):
        for _ in range(max(1, int(repeat.get(g, 1)))):
            yield d


def prepare_dataset(raw_dir, tokenizer: OwnTokenizer, out_dir, val_ratio: float, seed: int,
                    repeat: dict | None = None) -> dict:
    """以文件為單位切分訓練/驗證（先切分再加權，避免驗證資料洩漏到訓練集），
    token 化後存成 uint16 .bin。"""
    docs, files, groups = load_documents(raw_dir, with_groups=True)
    if len(docs) < 2:
        raise ValueError("文件數不足（至少需要 2 份才能切分訓練/驗證）")
    if tokenizer.vocab_size >= 65535:
        raise ValueError("vocab 過大，uint16 存不下")
    repeat = repeat or {}
    rng = random.Random(seed)
    order = list(range(len(docs)))
    rng.shuffle(order)
    n_val = max(1, int(round(len(docs) * val_ratio)))
    val_idx, train_idx = order[:n_val], order[n_val:]

    eot = np.array([tokenizer.eot_id], dtype=np.uint16)
    group_tokens: dict[str, int] = {}

    def encode(idxs, weighted: bool):
        cache: dict[int, np.ndarray] = {}
        bs = 512
        for k in range(0, len(idxs), bs):
            chunk = idxs[k:k + bs]
            for i, ids in zip(chunk, tokenizer.encode_batch([docs[i] for i in chunk])):
                cache[i] = np.concatenate([np.asarray(ids, dtype=np.uint16), eot])
        seq = []
        for i in idxs:
            times = max(1, int(repeat.get(groups[i], 1))) if weighted else 1
            seq.extend([i] * times)
            if weighted:
                group_tokens[groups[i]] = group_tokens.get(groups[i], 0) + cache[i].size * times
        if weighted:
            rng.shuffle(seq)  # 加權後整體打散，避免同一份文件的副本連在一起
        return np.concatenate([eot] + [cache[i] for i in seq])  # 每份文件前面都有 EOT（含第一份）

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_ids, val_ids = encode(train_idx, True), encode(val_idx, False)
    train_ids.tofile(out_dir / "train.bin")
    val_ids.tofile(out_dir / "val.bin")

    h = hashlib.sha256()
    for d in docs:
        h.update(d.encode("utf-8"))
    count = {}
    for g in groups:
        count[g] = count.get(g, 0) + 1
    meta = {
        "source_file_count": len(files),
        "num_docs": len(docs),
        "docs_per_group": count,
        "repeat": repeat,
        "train_tokens_per_group": group_tokens,
        "num_train_docs": len(train_idx),
        "num_val_docs": len(val_idx),
        "train_tokens": int(train_ids.size),
        "val_tokens": int(val_ids.size),
        "vocab_size": tokenizer.vocab_size,
        "docs_sha256": h.hexdigest(),
        "seed": seed,
        "val_ratio": val_ratio,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


class TokenWindowDataset(Dataset):
    """從 token 串流切出長度 block_size+1 的視窗；x = 前 T 個，y = 後 T 個（右移一位）。

    random_offset=True（訓練用）：每次取樣都隨機選起點，讓同一段文字出現在各種位置，
    避免模型把內容和「固定的絕對位置」綁在一起。len() 仍以 stride 計算，代表一個 epoch 的樣本數。
    random_offset=False（驗證用）：固定起點，結果可重現。"""

    def __init__(self, bin_path: str | Path, block_size: int, stride: int, random_offset: bool = False):
        self.data = np.memmap(bin_path, dtype=np.uint16, mode="r")
        self.block_size = block_size
        self.stride = max(1, stride)
        self.random_offset = random_offset
        if self.data.size < block_size + 1:
            raise ValueError(
                f"{bin_path} 只有 {self.data.size} 個 token，少於 block_size+1={block_size + 1}；"
                "請增加資料或調小 block_size"
            )

    def __len__(self) -> int:
        return (self.data.size - self.block_size - 1) // self.stride + 1

    def __getitem__(self, i: int):
        if self.random_offset:
            s = int(torch.randint(0, self.data.size - self.block_size, (1,)))
        else:
            s = i * self.stride
        chunk = torch.from_numpy(self.data[s : s + self.block_size + 1].astype(np.int64))
        return chunk[:-1], chunk[1:]
