"""文字生成（推論）。與訓練完全分離：model.eval() + torch.no_grad()。"""
from __future__ import annotations

import torch

from .data import format_dialogue
from .model import GPT
from .tokenizer import OwnTokenizer


@torch.no_grad()
def generate_ids(
    model: GPT,
    ids: list[int],
    max_new_tokens: int = 100,
    temperature: float = 0.8,
    top_k: int | None = 50,
    top_p: float | None = 0.95,
    repetition_penalty: float = 1.1,
    stop_ids: set[int] | None = None,
    seed: int | None = None,
) -> list[int]:
    """自回歸生成；temperature<=0 時為 greedy。回傳新生成的 token（不含 prompt）。"""
    model.eval()
    device = next(model.parameters()).device
    gen = None
    if seed is not None:
        gen = torch.Generator(device=device).manual_seed(seed)
    block = model.cfg.block_size
    seq = list(ids)
    out: list[int] = []
    for _ in range(max_new_tokens):
        ctx = torch.tensor([seq[-block:]], dtype=torch.long, device=device)
        logits, _ = model(ctx)
        logits = logits[0, -1].float()
        if repetition_penalty != 1.0 and out:
            prev = torch.tensor(sorted(set(out)), device=device)
            vals = logits[prev]
            logits[prev] = torch.where(vals > 0, vals / repetition_penalty, vals * repetition_penalty)
        if temperature <= 0:
            nxt = int(torch.argmax(logits))
        else:
            logits = logits / temperature
            if top_k:
                kth = torch.topk(logits, min(top_k, logits.numel())).values[-1]
                logits[logits < kth] = float("-inf")
            probs = torch.softmax(logits, dim=-1)
            if top_p and top_p < 1.0:
                sp, si = torch.sort(probs, descending=True)
                cum = torch.cumsum(sp, dim=-1)
                sp[cum - sp > top_p] = 0.0
                probs = torch.zeros_like(probs).scatter(0, si, sp)
                probs = probs / probs.sum()
            nxt = int(torch.multinomial(probs, 1, generator=gen))
        if stop_ids and nxt in stop_ids:
            break
        seq.append(nxt)
        out.append(nxt)
    return out


def complete(model: GPT, tok: OwnTokenizer, prompt: str, **kw) -> str:
    """一般文字續寫。開頭加 <|endoftext|>，與訓練時「每份文件前面都是 EOT」一致。"""
    ids = [tok.eot_id] + tok.encode(prompt)
    new = generate_ids(model, ids, stop_ids={tok.eot_id}, **kw)
    return tok.decode(new)


def chat_reply(model: GPT, tok: OwnTokenizer, history: list[dict], max_new_tokens: int = 150, **kw) -> str:
    """多輪對話：把歷史組成提示，生成到 <|end|> 為止。歷史太長時從最舊的輪次開始捨棄。"""
    budget = model.cfg.block_size - min(max_new_tokens, model.cfg.block_size // 2)
    h = list(history)
    while True:
        ids = [tok.eot_id] + tok.encode(format_dialogue(h, add_generation_prompt=True))
        if len(ids) <= budget or len(h) <= 1:
            break
        h = h[2:] if len(h) > 2 else h[1:]
    ids = ids[-budget:]
    new = generate_ids(
        model, ids, max_new_tokens=max_new_tokens,
        stop_ids={tok.end_id, tok.eot_id, tok.user_id}, **kw,
    )
    return tok.decode(new).strip()
