"""訓練主流程：AMP(FP16)、梯度累積、梯度裁剪、warmup+cosine、驗證、checkpoint、恢復訓練。"""
from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .checkpoint import load_checkpoint, restore_rng, save_checkpoint
from .config import Config
from .data import TokenWindowDataset
from .model import GPT
from .tokenizer import OwnTokenizer
from .utils import get_device, gpu_mem_mb, set_seed


def lr_at(step: int, tc) -> float:
    if step < tc.warmup_steps:
        return tc.lr * (step + 1) / tc.warmup_steps
    if step >= tc.max_steps:
        return tc.min_lr
    ratio = (step - tc.warmup_steps) / max(1, tc.max_steps - tc.warmup_steps)
    return tc.min_lr + 0.5 * (1 + math.cos(math.pi * ratio)) * (tc.lr - tc.min_lr)


@torch.no_grad()
def evaluate_loss(model, loader, device, amp_dtype, max_batches: int | None) -> float:
    model.eval()
    total, n = 0.0, 0
    for i, (x, y) in enumerate(loader):
        if max_batches and i >= max_batches:
            break
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            _, loss = model(x, y)
        total += loss.item()
        n += 1
    model.train()
    return total / max(1, n)


def _infinite(loader):
    epoch = 0
    while True:
        for batch in loader:
            yield epoch, batch
        epoch += 1


def train(cfg: Config, resume: str | None = None, device_pref: str | None = None,
          max_steps: int | None = None, quiet: bool = False, stop_at: int | None = None) -> dict:
    """stop_at：在第 N 步保存後提前停止（模擬中斷，LR 排程仍以 max_steps 計算）。"""
    tc, mc = cfg.train, cfg.model
    if max_steps is not None:
        tc.max_steps = max_steps
    device = get_device(device_pref)
    set_seed(tc.seed)

    tok = OwnTokenizer.load(cfg.resolve(cfg.data.tokenizer_path))
    mc.vocab_size = tok.vocab_size
    proc = cfg.resolve(cfg.data.processed_dir)
    stride = tc.train_stride or max(1, mc.block_size // 2)
    train_ds = TokenWindowDataset(proc / "train.bin", mc.block_size, stride, random_offset=True)
    val_ds = TokenWindowDataset(proc / "val.bin", mc.block_size, mc.block_size)

    model = GPT(mc).to(device)
    use_amp = tc.amp and device.type == "cuda"
    amp_dtype = torch.float16 if use_amp else None   # GTX 1660 無原生 BF16，用 FP16
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    run_dir = cfg.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(cfg.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    step, best_val = 0, float("inf")
    if tc.init_from and not resume:
        src = load_checkpoint(cfg.resolve(tc.init_from), map_location="cpu")
        if src["config"]["model"] != cfg.to_dict()["model"]:
            raise ValueError("init_from 的模型結構或 vocab 與目前設定不同，無法接續")
        model.load_state_dict(src["model"])
        print(f"[接續訓練] 從 {tc.init_from}（第 {src['step']} 步）的權重開始，optimizer 與學習率排程重新開始")
    if tc.lora_r > 0:   # LoRA：基礎權重凍結，只訓練外掛模組
        from .lora import inject
        n_train = inject(model, tc.lora_r, tc.lora_alpha)
        print(f"[LoRA] 基礎模型凍結，只訓練外掛模組：r={tc.lora_r}、alpha={tc.lora_alpha}、可訓練參數 {n_train / 1e6:.2f}M")
    optimizer = model.configure_optimizer(tc.lr, tc.weight_decay, (tc.beta1, tc.beta2), device.type)
    if resume:
        rp = run_dir / "ckpt_last.pt" if resume == "auto" else Path(resume)
        if rp.exists():
            st = load_checkpoint(rp, map_location=device)
            model.load_state_dict(st["model"])
            optimizer.load_state_dict(st["optimizer"])
            if st.get("scaler") and use_amp:
                scaler.load_state_dict(st["scaler"])
            step, best_val = st["step"], st["best_val"]
            restore_rng(st)
            print(f"[恢復訓練] 從 {rp} 第 {step} 步繼續（best_val={best_val:.4f}）")
        else:
            print(f"[恢復訓練] 找不到 {rp}，從頭開始")

    # 每次（含恢復）用 seed+step 決定資料順序，可重現
    g = torch.Generator().manual_seed(tc.seed + step)
    train_loader = DataLoader(train_ds, batch_size=tc.batch_size, shuffle=True, drop_last=len(train_ds) >= tc.batch_size,
                              generator=g, num_workers=tc.num_workers, pin_memory=device.type == "cuda")
    val_loader = DataLoader(val_ds, batch_size=tc.batch_size, shuffle=False, num_workers=tc.num_workers)
    batches = _infinite(train_loader)

    metrics_path = run_dir / "metrics.csv"
    new_file = not metrics_path.exists() or not resume
    mf = open(metrics_path, "w" if new_file else "a", newline="", encoding="utf-8")
    writer = csv.writer(mf)
    if new_file:
        writer.writerow(["step", "train_loss", "val_loss", "lr", "tokens_seen", "elapsed_s", "gpu_peak_mb"])

    tokens_per_step = tc.batch_size * tc.grad_accum_steps * mc.block_size
    if not quiet:
        print(f"裝置：{device}  AMP(FP16)：{use_amp}")
        print(f"參數量：{model.num_params() / 1e6:.2f}M  vocab：{mc.vocab_size}  context：{mc.block_size}")
        print(f"訓練 token：{train_ds.data.size:,}  驗證 token：{val_ds.data.size:,}  每步 token：{tokens_per_step:,}")

    model.train()
    t0 = time.time()
    history = []
    last_val = None
    import sys as _sys
    pbar = tqdm(total=tc.max_steps, initial=step, disable=quiet, dynamic_ncols=True,
                mininterval=1 if _sys.stderr.isatty() else 60)
    budget_s = tc.time_budget_min * 60
    start_step = step
    try:
        while step < tc.max_steps:
            elapsed = time.time() - t0
            # 時間預算：跑 30 步後依實測速度重新估算總步數（預留 4% 給驗證與存檔）
            if budget_s and step == start_step + 30:
                sps = elapsed / 30
                fit = start_step + int((budget_s * 0.96 - elapsed) / sps) + 30
                if fit < tc.max_steps:
                    tc.max_steps = max(step + 1, fit)
                    tc.warmup_steps = min(tc.warmup_steps, max(1, tc.max_steps // 10))
                    pbar.total = tc.max_steps
                print(f"\n[時間預算] 每步 {sps:.2f}s，{tc.time_budget_min:.0f} 分鐘內預計跑到第 {tc.max_steps} 步")
            if budget_s and elapsed > budget_s:
                print(f"\n[時間預算] 時間到，在第 {step} 步存檔結束")
                save_checkpoint(run_dir / "ckpt_last.pt", model, optimizer, scaler, step, best_val, cfg, tok)
                break
            lr = lr_at(step, tc)
            for grp in optimizer.param_groups:
                grp["lr"] = lr
            loss_acc = 0.0
            for _ in range(tc.grad_accum_steps):
                _, (x, y) = next(batches)
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                with torch.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                    _, loss = model(x, y)
                scaler.scale(loss / tc.grad_accum_steps).backward()
                loss_acc += loss.item() / tc.grad_accum_steps
            scaler.unscale_(optimizer)
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            pbar.update(1)

            val_loss = None
            if step % tc.eval_interval == 0 or step == tc.max_steps:
                val_loss = evaluate_loss(model, val_loader, device, amp_dtype, tc.eval_batches)
                last_val = val_loss
                if val_loss < best_val:
                    best_val = val_loss
                    save_checkpoint(run_dir / "ckpt_best.pt", model, optimizer, scaler, step, best_val, cfg, tok)
            if step % tc.log_interval == 0 or val_loss is not None:
                peak = gpu_mem_mb(device)[1]
                writer.writerow([step, f"{loss_acc:.5f}", "" if val_loss is None else f"{val_loss:.5f}",
                                 f"{lr:.3e}", step * tokens_per_step, f"{time.time() - t0:.1f}", f"{peak:.0f}"])
                mf.flush()
                history.append({"step": step, "train_loss": loss_acc, "val_loss": val_loss})
                pbar.set_postfix(loss=f"{loss_acc:.4f}", val="-" if last_val is None else f"{last_val:.4f}",
                                 lr=f"{lr:.1e}", gn=f"{float(gnorm):.2f}")
            if step % tc.save_interval == 0 or step == tc.max_steps or step == stop_at:
                save_checkpoint(run_dir / "ckpt_last.pt", model, optimizer, scaler, step, best_val, cfg, tok)
            if stop_at is not None and step >= stop_at:
                print(f"\n[stop_at] 已在第 {step} 步保存並停止")
                break
    except KeyboardInterrupt:
        print("\n[中斷] 保存 checkpoint 後結束，可用 --resume auto 繼續")
        save_checkpoint(run_dir / "ckpt_last.pt", model, optimizer, scaler, step, best_val, cfg, tok)
    finally:
        pbar.close()
        mf.close()

    result = {
        "step": step, "best_val": best_val, "last_val": last_val,
        "final_train_loss": history[-1]["train_loss"] if history else None,
        "elapsed_s": time.time() - t0, "gpu_peak_mb": gpu_mem_mb(device)[1],
        "device": str(device), "params_M": model.num_params() / 1e6, "run_dir": str(run_dir),
    }
    if not quiet:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    return result
