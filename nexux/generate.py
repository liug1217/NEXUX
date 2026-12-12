"""載入訓練好的 NEXUX-1，進行文字接續或對話。"""

from __future__ import annotations

import torch

from .config import ModelConfig
from .model import NexuxLM
from .tokenizer import NexuxTokenizer


def load_model(ckpt_path: str, device: str = "auto", tokenizer_path: str = ""):
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = NexuxLM(ModelConfig(**ckpt["model_config"]))
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    tok = NexuxTokenizer(tokenizer_path or ckpt.get("tokenizer_path", "tokenizer/nexux_tokenizer.json"))
    return model, tok, device


class Chat:
    """多輪對話。歷史太長時會從最舊的對話開始捨棄（保留系統提示詞）。"""

    def __init__(self, model: NexuxLM, tok: NexuxTokenizer, device: str, system_prompt: str = "",
                 max_new_tokens: int = 256, **gen_kwargs):
        self.model, self.tok, self.device = model, tok, device
        self.system_prompt = system_prompt
        self.max_new_tokens = max_new_tokens
        self.gen_kwargs = gen_kwargs
        self.history: list[dict] = []

    def reset(self):
        self.history = []

    def _prompt_ids(self) -> list[int]:
        budget = self.model.cfg.max_seq_len - self.max_new_tokens
        turns = self.history[:]
        while True:
            msgs = ([{"role": "system", "content": self.system_prompt}] if self.system_prompt else [])
            ids, _ = self.tok.encode_chat(msgs + turns, add_generation_prompt=True)
            if len(ids) <= budget or len(turns) <= 1:
                return ids[-budget:]
            turns = turns[2:]  # 丟掉最舊的一問一答

    def ask(self, user_text: str) -> str:
        self.history.append({"role": "user", "content": user_text})
        ids = self._prompt_ids()
        idx = torch.tensor([ids], dtype=torch.long, device=self.device)
        out = self.model.generate(idx, self.max_new_tokens,
                                  stop_ids=(self.tok.end_id, self.tok.eot_id), **self.gen_kwargs)
        reply = self.tok.decode(out[0, len(ids):].tolist()).strip()
        self.history.append({"role": "assistant", "content": reply})
        return reply


def complete(model: NexuxLM, tok: NexuxTokenizer, device: str, text: str,
             max_new_tokens: int = 200, **gen_kwargs) -> str:
    """純文字接續（測試預訓練模型用）。"""
    ids = tok.encode(text)[-(model.cfg.max_seq_len - max_new_tokens):]
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    out = model.generate(idx, max_new_tokens, stop_ids=(tok.eot_id,), **gen_kwargs)
    return tok.decode(out[0].tolist())
