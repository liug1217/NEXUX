"""NEXUX-1 訓練主程式（預訓練與對話微調共用）。

功能：
- 混合精度（T4/P100 用 fp16 + GradScaler）
- 梯度累積、梯度裁切；學習率 wsd（持續訓練用）或 cosine
- 多 GPU（torchrun，Kaggle 的 2 張 T4）
- 自動存 checkpoint、斷點續練、時間到自動存檔停止（配合 Kaggle 12 小時限制）
- 持續訓練：checkpoint 內記錄每一輪的訓練歷史與累計看過的 token 數

checkpoint 檔案：
  ckpt_last.pt    最新狀態（含 optimizer），斷點續練用
  ckpt_best.pt    驗證 loss 最低的權重
  ckpt_stable.pt  wsd 穩定期結束時的權重，下一輪持續訓練從這裡接
"""

from __future__ import annotations

import json
import math
import os
import shutil
import time
from contextlib import nullcontext
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from .config import ModelConfig, TrainConfig
from .data import PretrainData, SFTData
from .model import NexuxLM
from .tokenizer import NexuxTokenizer


def decay_start(cfg: TrainConfig) -> int:
    """wsd 排程開始降學習率的步數（之前都是穩定期）。"""
    return max(cfg.warmup_steps, int(cfg.max_steps * (1 - cfg.decay_ratio)))


def get_lr(step: int, cfg: TrainConfig) -> float:
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    if step >= cfg.max_steps:
        return cfg.min_lr
    if cfg.lr_schedule == "wsd":
        start = decay_start(cfg)
        if step < start:
            return cfg.lr
        progress = (step - start) / max(1, cfg.max_steps - start)
        return cfg.min_lr + (cfg.lr - cfg.min_lr) * (1 - progress)
    ratio = (step - cfg.warmup_steps) / max(1, cfg.max_steps - cfg.warmup_steps)
    return cfg.min_lr + 0.5 * (1 + math.cos(math.pi * ratio)) * (cfg.lr - cfg.min_lr)


def make_optimizer(model: NexuxLM, cfg: TrainConfig, device_type: str):
    decay = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
    groups = [{"params": decay, "weight_decay": cfg.weight_decay},
              {"params": no_decay, "weight_decay": 0.0}]
    kwargs = {"lr": cfg.lr, "betas": (cfg.beta1, cfg.beta2)}
    if device_type == "cuda":
        try:
            return torch.optim.AdamW(groups, fused=True, **kwargs)
        except (TypeError, RuntimeError):
            pass
    return torch.optim.AdamW(groups, **kwargs)


def make_scaler(enabled: bool):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


def save_checkpoint(path: Path, state: dict):
    """先寫暫存檔再改名，避免存到一半被中斷時檔案壞掉。"""
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def train(model_cfg: ModelConfig, cfg: TrainConfig, resume_from: str = ""):
    # ---------- 分散式 / 裝置 ----------
    ddp = int(os.environ.get("RANK", -1)) != -1
    if ddp:
        dist.init_process_group(backend="nccl")
        rank, local_rank, world = dist.get_rank(), int(os.environ["LOCAL_RANK"]), dist.get_world_size()
        device = f"cuda:{local_rank}"
        torch.cuda.set_device(device)
    else:
        rank, world = 0, 1
        device = "cuda" if torch.cuda.is_available() else "cpu"
    master = rank == 0
    device_type = "cuda" if "cuda" in device else "cpu"
    torch.manual_seed(cfg.seed + rank)

    dtype = cfg.dtype
    if device_type == "cuda" and dtype == "bf16" and not torch.cuda.is_bf16_supported():
        print("⚠ 這張 GPU 不支援 bf16，改用 fp16")
        dtype = "fp16"
    if device_type == "cpu" and dtype == "fp16":
        dtype = "fp32"  # CPU 不做 fp16 訓練
    pt_dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[dtype]
    autocast = (nullcontext() if dtype == "fp32"
                else torch.autocast(device_type=device_type, dtype=pt_dtype))

    out_dir = Path(cfg.out_dir)
    if master:
        out_dir.mkdir(parents=True, exist_ok=True)

    # ---------- 續練 / 初始化 ----------
    ckpt = None
    last_path = out_dir / "ckpt_last.pt"
    if resume_from:
        src = Path(resume_from)
        if master and src.resolve() != last_path.resolve():
            shutil.copy(src, last_path)  # Kaggle 的 input 是唯讀，複製到工作目錄
        ckpt = torch.load(src, map_location="cpu", weights_only=False)
    elif last_path.exists():
        ckpt = torch.load(last_path, map_location="cpu", weights_only=False)
    if ckpt is not None:
        model_cfg = ModelConfig(**ckpt["model_config"])
        if master:
            print(f"從 checkpoint 續練（第 {ckpt['step']} 步）")

    init_state = None
    if ckpt is not None:
        history, tokens_seen = ckpt.get("history", []), ckpt.get("tokens_seen", 0)
    else:
        history, tokens_seen = [], 0
        if cfg.init_from:
            init = torch.load(cfg.init_from, map_location="cpu", weights_only=False)
            model_cfg = ModelConfig(**init["model_config"])
            init_state = init["model"]
            history, tokens_seen = init.get("history", []), init.get("tokens_seen", 0)
            del init
            if master:
                print(f"從 {cfg.init_from} 接續（之前已訓練 {len(history)} 輪、"
                      f"{tokens_seen / 1e9:.2f}B tokens）")
        # 新的一輪：加進訓練歷史
        history = history + [{
            "run_name": cfg.run_name or out_dir.name, "stage": cfg.stage,
            "data": cfg.data_dir if cfg.stage == "pretrain" else cfg.sft_files,
            "init_from": cfg.init_from, "max_steps": cfg.max_steps, "steps": 0, "tokens": 0,
            "started": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }]
    run = history[-1]

    tokenizer = NexuxTokenizer(cfg.tokenizer_path)
    if tokenizer.vocab_size > model_cfg.vocab_size:
        raise ValueError(f"斷詞器詞彙量 {tokenizer.vocab_size} 大於模型 vocab_size {model_cfg.vocab_size}")

    model = NexuxLM(model_cfg).to(device)
    if ckpt is not None:
        model.load_state_dict(ckpt["model"])
    elif init_state is not None:
        model.load_state_dict(init_state)
    raw_model = model
    n_params = raw_model.num_params()
    if n_params != model_cfg.param_count():
        raise RuntimeError(f"參數量不一致：實際 {n_params:,}，設定計算 {model_cfg.param_count():,}")
    if master:
        print(f"NEXUX-1 參數量：{n_params:,}（{n_params / 1e6:.2f}M）")

    optimizer = make_optimizer(raw_model, cfg, device_type)
    scaler = make_scaler(dtype == "fp16")
    step, best_val = 0, float("inf")
    if ckpt is not None:
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        if ckpt.get("scaler"):
            scaler.load_state_dict(ckpt["scaler"])
        step, best_val = ckpt["step"], ckpt.get("best_val", float("inf"))
    del ckpt, init_state

    if cfg.compile:
        model = torch.compile(model)
    if ddp:
        model = DDP(model, device_ids=[local_rank])

    # ---------- 資料 ----------
    block = model_cfg.max_seq_len
    if cfg.stage == "pretrain":
        data = PretrainData(cfg.data_dir, block, device)
    else:
        data = SFTData(cfg.sft_files, tokenizer, block, device, cfg.sft_val_ratio,
                       seed=cfg.seed, sample_seed=cfg.seed + rank)

    tokens_per_step = cfg.batch_size * cfg.grad_accum * world * block
    if master:
        print(f"每步約 {tokens_per_step:,} tokens（batch {cfg.batch_size} × 累積 {cfg.grad_accum} "
              f"× GPU {world} × 長度 {block}）")

    @torch.no_grad()
    def evaluate():
        # 用未包裝的模型評估：DDP 包裝過的模型 forward 會做跨 GPU 同步
        raw_model.eval()
        out = {}
        for split in ("train", "val"):
            losses = torch.zeros(cfg.eval_steps)
            for k in range(cfg.eval_steps):
                ex, ey = data.get_batch(split, cfg.batch_size)
                with autocast:
                    _, loss = raw_model(ex, ey)
                losses[k] = loss.item()
            out[split] = losses.mean().item()
        raw_model.train()
        return out

    def checkpoint(path: Path, full: bool = True):
        state = {"model": raw_model.state_dict(), "model_config": asdict(model_cfg),
                 "train_config": asdict(cfg), "step": step, "best_val": best_val,
                 "tokenizer_path": cfg.tokenizer_path, "history": history,
                 "tokens_seen": tokens_seen}
        if full:
            state["optimizer"] = optimizer.state_dict()
            state["scaler"] = scaler.state_dict()
        save_checkpoint(path, state)

    log_file = open(out_dir / "log.jsonl", "a", encoding="utf-8") if master else None

    def log(rec: dict):
        if master:
            log_file.write(json.dumps(rec, ensure_ascii=False) + "\n")
            log_file.flush()

    # ---------- 訓練迴圈 ----------
    t_start = t_last = time.time()
    x, y = data.get_batch("train", cfg.batch_size)
    model.train()
    stop_reason = "完成全部步數"
    while step < cfg.max_steps:
        lr = get_lr(step, cfg)
        for g in optimizer.param_groups:
            g["lr"] = lr

        if master and step > 0 and step % cfg.eval_interval == 0:
            losses = evaluate()
            print(f"[驗證] step {step}：train {losses['train']:.4f}｜val {losses['val']:.4f}")
            log({"step": step, "eval_train": losses["train"], "eval_val": losses["val"]})
            if losses["val"] < best_val:
                best_val = losses["val"]
                checkpoint(out_dir / "ckpt_best.pt", full=False)

        for micro in range(cfg.grad_accum):
            if ddp:  # 只在最後一次累積時同步梯度，省通訊時間
                model.require_backward_grad_sync = micro == cfg.grad_accum - 1
            with autocast:
                _, loss = model(x, y)
                loss = loss / cfg.grad_accum
            x, y = data.get_batch("train", cfg.batch_size)  # 先取下一批，與 GPU 計算重疊
            scaler.scale(loss).backward()

        if cfg.grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        step += 1
        tokens_seen += tokens_per_step
        run["steps"] = step
        run["tokens"] += tokens_per_step

        # wsd 穩定期結束：存下「還沒降溫」的權重，給下一輪持續訓練接續
        if (master and cfg.stage == "pretrain" and cfg.lr_schedule == "wsd"
                and step == decay_start(cfg)):
            checkpoint(out_dir / "ckpt_stable.pt")
            print(f"[持續訓練] 已存 ckpt_stable.pt（第 {step} 步，穩定期結束）")

        if master and step % cfg.log_interval == 0:
            now = time.time()
            tps = tokens_per_step * cfg.log_interval / (now - t_last)
            t_last = now
            l = loss.item() * cfg.grad_accum
            print(f"step {step:>6}/{cfg.max_steps}｜loss {l:.4f}｜lr {lr:.2e}｜"
                  f"{tps:,.0f} tok/s｜{(now - t_start) / 3600:.2f}h")
            log({"step": step, "loss": l, "lr": lr, "tok_per_s": tps})

        if master and step % cfg.save_interval == 0:
            checkpoint(last_path)

        # Kaggle 時間限制：所有 GPU 一起判斷，避免只有一張停下來
        over = torch.tensor(float(time.time() - t_start > cfg.max_hours * 3600), device=device)
        if ddp:
            dist.all_reduce(over, op=dist.ReduceOp.MAX)
        if over.item() > 0:
            stop_reason = f"已達時間上限 {cfg.max_hours} 小時"
            break

    if master:
        losses = evaluate()
        if losses["val"] < best_val:
            best_val = losses["val"]
            checkpoint(out_dir / "ckpt_best.pt", full=False)
        checkpoint(last_path)
        print(f"訓練結束（{stop_reason}）：step {step}，val loss {losses['val']:.4f}，"
              f"最佳 {best_val:.4f}")
        print(f"累計已訓練 {len(history)} 輪、{tokens_seen / 1e9:.3f}B tokens")
        print(f"checkpoint：{last_path}（續練用）、{out_dir / 'ckpt_best.pt'}（最佳模型）")
        log({"step": step, "end": stop_reason, "eval_val": losses["val"], "tokens_seen": tokens_seen})
        log_file.close()
    if ddp:
        dist.barrier()
        dist.destroy_process_group()
