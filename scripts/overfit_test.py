"""小資料過度擬合測試：確認模型「真的能從資料學習」。
用 3 句話訓練一個小模型，要求 loss 降到接近 0，且 greedy 生成能逐字重現訓練句子。
python scripts/overfit_test.py [--device cpu]"""
import _bootstrap  # noqa: F401
import argparse
import sys
import time

import torch

from ownllm.config import ModelConfig
from ownllm.generate import generate_ids
from ownllm.model import GPT
from ownllm.tokenizer import OwnTokenizer
from ownllm.utils import get_device, set_seed

SENTENCES = [
    "<|user|>你好<|end|><|assistant|>你好！我是我們自行訓練的 AI。<|end|>",
    "<|user|>今天天氣如何？<|end|><|assistant|>我沒有連網，無法查詢天氣喔。<|end|>",
    "台北一〇一曾經是世界最高的建築物。",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto")
    ap.add_argument("--steps", type=int, default=300)
    a = ap.parse_args()
    set_seed(0)
    device = get_device(a.device)
    tok = OwnTokenizer.train(SENTENCES * 3, vocab_size=400, min_frequency=1)
    seqs = [tok.encode(s) + [tok.eot_id] for s in SENTENCES]
    T = max(map(len, seqs))
    x = torch.full((len(seqs), T), tok.pad_id)
    y = torch.full((len(seqs), T), -100)
    for i, s in enumerate(seqs):
        x[i, : len(s) - 1] = torch.tensor(s[:-1])
        y[i, : len(s) - 1] = torch.tensor(s[1:])
    x, y = x.to(device), y.to(device)

    model = GPT(ModelConfig(vocab_size=tok.vocab_size, block_size=T, n_layer=2, n_head=2, n_embd=64, dropout=0.0)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    t0 = time.time()
    first = None
    for step in range(1, a.steps + 1):
        _, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        first = first if first is not None else loss.item()
        if step in (1, 50, 100, 200) or step == a.steps:
            print(f"step {step:4d}  loss {loss.item():.4f}")
    final = loss.item()
    print(f"初始 loss {first:.4f} → 最終 loss {final:.4f}（{time.time() - t0:.1f}s, {device}）")

    # loss 無法到 0：兩句都以 <|user|> 開頭，下一個 token 是「你」或「今」本質上不可預測，
    # 這個位置的最低 loss 為 ln2，平均到所有位置約 0.05~0.06。
    ok = final < 0.1
    for s, ids in zip(SENTENCES, seqs):
        n_prompt = 3
        out = generate_ids(model, ids[:n_prompt], max_new_tokens=len(ids), temperature=0, repetition_penalty=1.0,
                           stop_ids={tok.eot_id})
        got = tok.decode(ids[:n_prompt] + out, skip_special=False)
        match = got == s
        ok &= match
        print(f"{'✓' if match else '✗'} 重現：{got}")
    print("過度擬合測試：", "通過" if ok else "失敗")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
