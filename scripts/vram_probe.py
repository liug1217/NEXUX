"""實測某設定的訓練 VRAM 峰值（用隨機 token，只量記憶體，不產生模型）。
python scripts/vram_probe.py --config configs/medium.json --vocab 16000"""
import _bootstrap  # noqa: F401
import argparse
import time

import torch

from ownllm.config import Config
from ownllm.model import GPT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--vocab", type=int, required=True)
    ap.add_argument("--steps", type=int, default=5)
    a = ap.parse_args()
    cfg = Config.load(a.config)
    cfg.model.vocab_size = a.vocab
    tc = cfg.train
    dev = torch.device("cuda")
    model = GPT(cfg.model).to(dev)
    opt = model.configure_optimizer(tc.lr, tc.weight_decay, (tc.beta1, tc.beta2), "cuda")
    scaler = torch.amp.GradScaler("cuda")
    torch.cuda.reset_peak_memory_stats()
    T = cfg.model.block_size
    t0 = None
    for s in range(a.steps):
        if s == 1:
            torch.cuda.synchronize()
            t0 = time.time()
        for _ in range(tc.grad_accum_steps):
            x = torch.randint(0, a.vocab, (tc.batch_size, T + 1), device=dev)
            with torch.autocast("cuda", dtype=torch.float16):
                _, loss = model(x[:, :-1], x[:, 1:])
            scaler.scale(loss / tc.grad_accum_steps).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    dt = (time.time() - t0) / (a.steps - 1)
    tok = tc.batch_size * tc.grad_accum_steps * T
    print(f"{a.config}: 參數 {model.num_params() / 1e6:.1f}M, 峰值 VRAM {torch.cuda.max_memory_allocated() / 2**20:.0f} MB, "
          f"每步 {dt:.2f}s, 約 {tok / dt:,.0f} tokens/s")


if __name__ == "__main__":
    main()
