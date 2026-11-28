"""Byte-level BPE tokenizer：在我們自己的資料上從零訓練（不下載任何現成詞表）。"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

EOT = "<|endoftext|>"
PAD = "<|pad|>"
USER = "<|user|>"
ASSISTANT = "<|assistant|>"
END = "<|end|>"
SPECIAL_TOKENS = [EOT, PAD, USER, ASSISTANT, END]


class OwnTokenizer:
    def __init__(self, tk: Tokenizer):
        self.tk = tk
        for t in SPECIAL_TOKENS:
            if tk.token_to_id(t) is None:
                raise ValueError(f"tokenizer 缺少特殊 token {t}")
        self.eot_id = tk.token_to_id(EOT)
        self.pad_id = tk.token_to_id(PAD)
        self.user_id = tk.token_to_id(USER)
        self.assistant_id = tk.token_to_id(ASSISTANT)
        self.end_id = tk.token_to_id(END)

    # ---------- 訓練 ----------
    @classmethod
    def train(cls, texts: Iterable[str], vocab_size: int, min_frequency: int = 2) -> "OwnTokenizer":
        tk = Tokenizer(models.BPE())
        tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tk.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=SPECIAL_TOKENS,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),  # 256 個 byte 全部收錄
            show_progress=False,
        )
        tk.train_from_iterator(texts, trainer=trainer)
        return cls(tk)

    # ---------- 存取 ----------
    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.tk.save(str(path))

    @classmethod
    def load(cls, path: str | Path) -> "OwnTokenizer":
        return cls(Tokenizer.from_file(str(path)))

    def to_str(self) -> str:
        return self.tk.to_str()

    @classmethod
    def from_str(cls, s: str) -> "OwnTokenizer":
        return cls(Tokenizer.from_str(s))

    # ---------- 編碼 / 解碼 ----------
    @property
    def vocab_size(self) -> int:
        return self.tk.get_vocab_size()

    def encode(self, text: str) -> list[int]:
        return self.tk.encode(text).ids

    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        return [e.ids for e in self.tk.encode_batch(texts)]

    def decode(self, ids: list[int], skip_special: bool = True) -> str:
        return self.tk.decode(ids, skip_special_tokens=skip_special)
