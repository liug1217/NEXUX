"""訓練資料載入：預訓練用 memmap 的 .bin，對話微調直接讀 JSONL。"""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch

from .corpus import iter_records
from .tokenizer import IGNORE, NexuxTokenizer


class PretrainData:
    """從 prepare_data.py 產生的 train.bin / val.bin 隨機切出長度 block_size 的片段。"""

    def __init__(self, data_dir: str, block_size: int, device: str):
        self.dir = Path(data_dir)
        self.block_size = block_size
        self.device = device
        meta_path = self.dir / "meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"找不到 {meta_path}，請先執行 scripts/prepare_data.py")
        self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
        for split in ("train", "val"):
            n = len(self._load(split))
            if n <= block_size + 1:
                raise ValueError(f"{split}.bin 只有 {n} 個 token，比 block_size 還少，語料不夠")

    def _load(self, split: str):
        # 每次重新開 memmap，避免長時間訓練時記憶體一直長大
        return np.memmap(self.dir / f"{split}.bin", dtype=np.uint16, mode="r")

    def get_batch(self, split: str, batch_size: int):
        data = self._load(split)
        ix = torch.randint(len(data) - self.block_size - 1, (batch_size,))
        x = torch.stack([torch.from_numpy(data[i:i + self.block_size].astype(np.int64)) for i in ix])
        y = torch.stack([torch.from_numpy(data[i + 1:i + 1 + self.block_size].astype(np.int64))
                         for i in ix])
        if "cuda" in self.device:
            return x.pin_memory().to(self.device, non_blocking=True), \
                y.pin_memory().to(self.device, non_blocking=True)
        return x.to(self.device), y.to(self.device)


class SFTData:
    """對話微調資料。files: [{"path": 檔案或資料夾, "repeat": 重複次數}]。"""

    def __init__(self, files: list, tokenizer: NexuxTokenizer, block_size: int, device: str,
                 val_ratio: float = 0.02, seed: int = 1337, sample_seed: int | None = None):
        self.tok = tokenizer
        self.device = device
        examples = []
        for spec in files:
            spec = {"path": spec} if isinstance(spec, str) else spec
            loaded = []
            for rec in iter_records(spec["path"]):
                if "messages" not in rec:
                    continue
                ids, labels = tokenizer.encode_chat(rec["messages"])
                ids, labels = ids[:block_size + 1], labels[:block_size + 1]
                if any(l != IGNORE for l in labels[1:]):  # 截斷後還有要學的內容
                    loaded.append((ids, labels))
            examples.append((loaded, int(spec.get("repeat", 1))))
            print(f"  SFT 載入 {spec['path']}：{len(loaded)} 筆 × {spec.get('repeat', 1)}")

        rng = random.Random(seed)
        self.train, self.val = [], []
        for loaded, repeat in examples:
            loaded = loaded[:]
            rng.shuffle(loaded)
            n_val = int(len(loaded) * val_ratio) if len(loaded) >= 50 else 0
            self.val += loaded[:n_val]
            self.train += loaded[n_val:] * repeat
        if not self.train:
            raise ValueError("沒有任何 SFT 資料，請確認 sft_files 的路徑")
        if not self.val:  # 資料太少時用一小部分訓練資料當驗證
            self.val = self.train[: max(1, len(self.train) // 50)]
        # 切分用固定 seed（每張 GPU 一致），抽樣用各自的 seed（每張 GPU 拿不同資料）
        self.rng = random.Random(seed if sample_seed is None else sample_seed)

    def get_batch(self, split: str, batch_size: int):
        pool = self.train if split == "train" else self.val
        batch = [pool[self.rng.randrange(len(pool))] for _ in range(batch_size)]
        T = max(len(ids) for ids, _ in batch) - 1
        x = torch.full((batch_size, T), self.tok.pad_id, dtype=torch.long)
        y = torch.full((batch_size, T), IGNORE, dtype=torch.long)
        for i, (ids, labels) in enumerate(batch):
            n = len(ids) - 1
            x[i, :n] = torch.tensor(ids[:-1])
            y[i, :n] = torch.tensor(labels[1:])
        return x.to(self.device), y.to(self.device)
