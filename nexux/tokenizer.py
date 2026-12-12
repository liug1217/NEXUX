"""NEXUX 斷詞器：自己訓練的 byte-level BPE，加上對話用的特殊 token。

對話格式（每則訊息）：
  <|system|>內容<|end|><|user|>內容<|end|><|assistant|>內容<|end|>
訓練時只計算 assistant 內容與結尾 <|end|> 的 loss，模型才會學「怎麼回答」而不是「怎麼提問」。
"""

from __future__ import annotations

from tokenizers import Tokenizer

EOT = "<|endoftext|>"
PAD = "<|pad|>"
SYSTEM = "<|system|>"
USER = "<|user|>"
ASSISTANT = "<|assistant|>"
END = "<|end|>"
SPECIAL_TOKENS = [EOT, PAD, SYSTEM, USER, ASSISTANT, END]

IGNORE = -100


class NexuxTokenizer:
    def __init__(self, path: str):
        self.tk = Tokenizer.from_file(str(path))
        ids = {t: self.tk.token_to_id(t) for t in SPECIAL_TOKENS}
        missing = [t for t, i in ids.items() if i is None]
        if missing:
            raise ValueError(f"斷詞器缺少特殊 token：{missing}")
        self.eot_id = ids[EOT]
        self.pad_id = ids[PAD]
        self.end_id = ids[END]
        self.assistant_id = ids[ASSISTANT]
        self.role_ids = {"system": ids[SYSTEM], "user": ids[USER], "assistant": ids[ASSISTANT]}

    @property
    def vocab_size(self) -> int:
        return self.tk.get_vocab_size()

    def encode(self, text: str) -> list[int]:
        return self.tk.encode(text, add_special_tokens=False).ids

    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        return [e.ids for e in self.tk.encode_batch(texts, add_special_tokens=False)]

    def decode(self, ids, skip_special: bool = True) -> str:
        return self.tk.decode(list(ids), skip_special_tokens=skip_special)

    def encode_chat(self, messages: list[dict], add_generation_prompt: bool = False):
        """回傳 (ids, labels)。labels 與 ids 對齊，不需要學的位置是 -100。"""
        ids, labels = [], []
        for m in messages:
            content = self.encode(m["content"]) + [self.end_id]
            ids.append(self.role_ids[m["role"]])
            labels.append(IGNORE)
            ids += content
            labels += content if m["role"] == "assistant" else [IGNORE] * len(content)
        if add_generation_prompt:
            ids.append(self.assistant_id)
            labels.append(IGNORE)
        return ids, labels
