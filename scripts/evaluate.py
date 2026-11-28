"""模型評估：驗證 loss / perplexity + 固定 prompt 生成樣本。
python scripts/evaluate.py --ckpt runs/small_v1/ckpt_best.pt"""
import _bootstrap  # noqa: F401
import argparse
import json
import math

import torch
from torch.utils.data import DataLoader

from ownllm.checkpoint import load_for_inference
from ownllm.data import TokenWindowDataset
from ownllm.generate import chat_reply, complete
from ownllm.trainer import evaluate_loss
from ownllm.utils import get_device

PROMPTS = ["台灣", "人工智慧"]
CHATS = ["你好", "你是誰？"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    device = get_device(a.device)
    model, tok, cfg, st = load_for_inference(a.ckpt, device)
    proc = cfg.resolve(cfg.data.processed_dir)
    amp = torch.float16 if device.type == "cuda" else None
    res = {"ckpt": a.ckpt, "step": st["step"]}
    for split in ("train", "val"):
        ds = TokenWindowDataset(proc / f"{split}.bin", cfg.model.block_size, cfg.model.block_size)
        loss = evaluate_loss(model, DataLoader(ds, batch_size=8), device, amp, None)
        res[f"{split}_loss"] = round(loss, 4)
        res[f"{split}_ppl"] = round(math.exp(loss), 2)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    print("\n--- 續寫樣本（temperature=0.8, seed=0）---")
    for p in PROMPTS:
        print(f"[{p}] → {complete(model, tok, p, max_new_tokens=60, seed=0)}")
    print("\n--- 對話樣本（greedy）---")
    for q in CHATS:
        print(f"使用者：{q}\n模型：{chat_reply(model, tok, [{'role': 'user', 'content': q}], temperature=0)}")


if __name__ == "__main__":
    main()
