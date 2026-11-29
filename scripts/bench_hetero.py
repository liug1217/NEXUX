"""NEXUXAI CPU + GPU 異質運算實驗：同一個模型、同一份資料、同一組設定，比較不同的 CPU/GPU 分工方式。

python scripts/bench_hetero.py --out experiments/hetero/local [--batch 4] [--steps 40]

測試（全部用相同的模型結構、資料、batch、梯度累積、AMP、隨機種子）：
  A  基本：DataLoader 單進程（num_workers=0）、不用 pinned memory、同步搬到 GPU
  B  多進程 DataLoader + pin_memory + non_blocking 傳輸
  C  B + prefetch（persistent workers、prefetch_factor、用另一條 CUDA stream 先把下一批搬上 GPU，CPU/GPU 工作重疊）
  D  C 但關掉混合精度（FP32）：看 AMP 的效益
  E  C + Optimizer State Offloading（AdamW 狀態與更新放在 CPU）：看 offloading 在這個模型大小是快還是慢

量測：每秒 token、每秒步數、GPU 使用率（nvidia-smi 取樣）、GPU 記憶體峰值、CPU 使用率、資料等待時間、推估 epoch 時間。
所有輸出都寫在 --out 目錄（獨立實驗目錄，不碰 models/ 與 runs/）。
"""
import _bootstrap  # noqa: F401
import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from ownllm.config import ModelConfig, PROJECT_ROOT
from ownllm.data import TokenWindowDataset
from ownllm.model import GPT

try:
    import psutil
except ImportError:  # Kaggle 有內建；本機沒有就只是少一項數據
    psutil = None


# ---------------------------------------------------------------- 環境偵測
def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f"(無法取得：{e})"


def detect_env(work: Path) -> dict:
    env = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "platform": platform.platform(), "python": sys.version.split()[0],
           "torch": torch.__version__, "cuda_available": torch.cuda.is_available(),
           "cuda_runtime": torch.version.cuda, "cudnn": torch.backends.cudnn.version() if torch.cuda.is_available() else None,
           "cpu_model": platform.processor() or "", "cpu_logical": os.cpu_count()}
    if Path("/proc/cpuinfo").exists():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                env["cpu_model"] = line.split(":", 1)[1].strip()
                break
    if psutil:
        env["cpu_physical"] = psutil.cpu_count(logical=False)
        env["ram_total_gb"] = round(psutil.virtual_memory().total / 2**30, 1)
        env["ram_available_gb"] = round(psutil.virtual_memory().available / 2**30, 1)
    du = shutil.disk_usage(work)
    env["disk_total_gb"], env["disk_free_gb"] = round(du.total / 2**30, 1), round(du.free / 2**30, 1)
    env["gpus"] = []
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        env["gpus"].append({"index": i, "name": p.name, "vram_gb": round(p.total_memory / 2**30, 2),
                            "capability": f"{p.major}.{p.minor}", "sm_count": p.multi_processor_count})
    env["nvidia_smi"] = sh("nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used --format=csv,noheader")
    env["nvidia_smi_cuda"] = next((ln.split("CUDA Version:")[1].split("|")[0].strip()
                                   for ln in sh("nvidia-smi").splitlines() if "CUDA Version" in ln), None)
    env["kaggle"] = bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE"))
    if env["kaggle"]:
        env["kaggle_run_type"] = os.environ.get("KAGGLE_KERNEL_RUN_TYPE")
        env["kaggle_session_limit"] = "官方文件：CPU/GPU 單次 12 小時、TPU 9 小時（無法從程式內讀取，以官方文件為準）"
    return env


# ---------------------------------------------------------------- 監測
class Monitor:
    """背景執行緒：每 0.25 秒取樣 GPU 使用率（nvidia-smi）與 CPU 使用率（psutil）。"""

    def __init__(self, gpu_index=0):
        self.gpu_index, self.gpu, self.cpu, self._stop = gpu_index, [], [], threading.Event()
        self.has_smi = shutil.which("nvidia-smi") is not None

    def _run(self):
        if psutil:
            psutil.cpu_percent(None)
        while not self._stop.is_set():
            if self.has_smi:
                out = sh(f"nvidia-smi -i {self.gpu_index} --query-gpu=utilization.gpu --format=csv,noheader,nounits")
                try:
                    self.gpu.append(float(out.splitlines()[0]))
                except (ValueError, IndexError):
                    pass
            if psutil:
                self.cpu.append(psutil.cpu_percent(None))
            time.sleep(0.25)

    def __enter__(self):
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()
        return self

    def __exit__(self, *a):
        self._stop.set()
        self.t.join()


def avg(x):
    return round(sum(x) / len(x), 1) if x else None


# ---------------------------------------------------------------- 資料
def build_bench_bin(path: Path, chars: int):
    """用 NEXUX-1 現有分詞器，把兩個模型的資料各取一部分 token 化，作為所有測試共用的固定資料。"""
    from ownllm.checkpoint import load_checkpoint
    from ownllm.data import load_documents
    from ownllm.tokenizer import OwnTokenizer
    st = load_checkpoint(PROJECT_ROOT / "runs/nexux1/ownllm_infer.pt", map_location="cpu")
    tok = OwnTokenizer.from_str(st["tokenizer"])
    ids = []
    for sub in ["models/nexux-1-general/datasets/raw/zh_wiki", "models/nexux-1-code/datasets/raw/zh_code_instruct_synth",
                "models/nexux-1-code/datasets/raw/code_local/requests"]:
        docs, _ = load_documents(PROJECT_ROOT / sub)
        budget = chars // 3
        for d in docs:
            if budget <= 0:
                break
            ids.extend(tok.encode(d[:budget]))
            budget -= len(d)
    arr = np.array(ids, dtype=np.uint16)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr.tofile(path)
    return arr.size, tok.vocab_size


class CudaPrefetcher:
    """用另一條 CUDA stream 先把下一批資料（pinned memory）非同步搬到 GPU，與目前這一步的計算重疊。"""

    def __init__(self, it, device):
        self.it, self.device, self.stream = it, device, torch.cuda.Stream(device)
        self.wait = 0.0
        self._load()

    def _load(self):
        t = time.perf_counter()
        x, y = next(self.it)
        self.wait += time.perf_counter() - t
        with torch.cuda.stream(self.stream):
            self.nx = x.to(self.device, non_blocking=True)
            self.ny = y.to(self.device, non_blocking=True)

    def next(self):
        torch.cuda.current_stream(self.device).wait_stream(self.stream)
        x, y = self.nx, self.ny
        x.record_stream(torch.cuda.current_stream(self.device))
        y.record_stream(torch.cuda.current_stream(self.device))
        self._load()
        return x, y


def infinite(loader):
    while True:
        yield from loader


# ---------------------------------------------------------------- 單一測試
def run_test(name, desc, mc, bin_path, a, device, workers, pin, nonblock, prefetch, amp, offload):
    torch.manual_seed(1337)
    np.random.seed(1337)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    ds = TokenWindowDataset(bin_path, mc.block_size, mc.block_size, random_offset=True)
    g = torch.Generator().manual_seed(1337)
    kw = dict(batch_size=a.batch, shuffle=True, drop_last=True, generator=g, num_workers=workers, pin_memory=pin)
    if workers > 0 and prefetch:
        kw.update(persistent_workers=True, prefetch_factor=4)
    loader = DataLoader(ds, **kw)
    model = GPT(mc).to(device)
    if offload:   # Optimizer State Offloading：AdamW 的參數副本與狀態放在 CPU，每步把梯度搬下來、更新完再搬回去
        cpu_params = [p.detach().float().cpu().pin_memory().requires_grad_(True) for p in model.parameters()]
        opt = torch.optim.AdamW(cpu_params, lr=3e-4, betas=(0.9, 0.95), weight_decay=0.1)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.1, fused=True)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    it = infinite(loader)
    pf = CudaPrefetcher(it, device) if prefetch else None
    data_wait = 0.0

    def get_batch():
        nonlocal data_wait
        if pf:
            return pf.next()
        t = time.perf_counter()
        x, y = next(it)
        data_wait += time.perf_counter() - t
        return x.to(device, non_blocking=nonblock), y.to(device, non_blocking=nonblock)

    def step():
        for _ in range(a.accum):
            x, y = get_batch()
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                _, loss = model(x, y)
            scaler.scale(loss / a.accum).backward()
        scaler.unscale_(opt) if not offload else None
        if offload:
            inv = 1.0 / scaler.get_scale() if amp else 1.0
            found_inf = False
            for gp, cp in zip(model.parameters(), cpu_params):
                gcpu = gp.grad.detach().float().cpu() * inv
                if not torch.isfinite(gcpu).all():
                    found_inf = True
                cp.grad = gcpu
            torch.nn.utils.clip_grad_norm_(cpu_params, 1.0)
            if not found_inf:
                opt.step()
                with torch.no_grad():
                    for gp, cp in zip(model.parameters(), cpu_params):
                        gp.copy_(cp, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            scaler.update(1.0 if not amp else (scaler.get_scale() / 2 if found_inf else scaler.get_scale()))
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
        model.zero_grad(set_to_none=True)
        return loss.item()

    for _ in range(a.warmup):   # 暖機（cuDNN 選演算法、workers 啟動），不計時
        step()
    torch.cuda.synchronize(device)
    data_wait = 0.0
    if pf:
        pf.wait = 0.0
    with Monitor(device.index or 0) as mon:
        t0 = time.perf_counter()
        losses = [step() for _ in range(a.steps)]
        torch.cuda.synchronize(device)
        dt = time.perf_counter() - t0
    wait = pf.wait if pf else data_wait
    tokens = a.steps * a.accum * a.batch * mc.block_size
    epoch_tokens = (ds.data.size // mc.block_size) * mc.block_size
    res = {"test": name, "desc": desc, "num_workers": workers, "pin_memory": pin, "non_blocking": nonblock,
           "prefetch": prefetch, "amp_fp16": amp, "optimizer_offload": offload,
           "steps": a.steps, "seconds": round(dt, 2), "tokens_per_s": round(tokens / dt), "steps_per_s": round(a.steps / dt, 3),
           "gpu_util_avg": avg(mon.gpu), "gpu_util_samples": len(mon.gpu), "gpu_mem_peak_mb": round(torch.cuda.max_memory_allocated(device) / 2**20),
           "cpu_util_avg": avg(mon.cpu), "data_wait_s": round(wait, 3), "data_wait_pct": round(100 * wait / dt, 2),
           "epoch_tokens": int(epoch_tokens), "epoch_minutes": round(epoch_tokens / (tokens / dt) / 60, 2),
           "loss_first": round(losses[0], 4), "loss_last": round(losses[-1], 4)}
    del model, opt, loader, it, pf
    torch.cuda.empty_cache()
    return res


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="實驗輸出目錄（獨立目錄）")
    ap.add_argument("--bin", default=None, help="共用的 token 資料；沒有就自動建立 <out>/bench_tokens.bin")
    ap.add_argument("--chars", type=int, default=6_000_000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--workers", type=int, default=None, help="多進程 DataLoader 的進程數，預設 = CPU 核心數（最多 4）")
    ap.add_argument("--tests", default="A,B,C,D,E")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--vocab", type=int, default=32000)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    env = detect_env(out)
    print(json.dumps(env, ensure_ascii=False, indent=1))
    if not torch.cuda.is_available():
        raise SystemExit("沒有 GPU，無法進行 GPU 測試")
    device = torch.device(f"cuda:{a.gpu}")
    bin_path = Path(a.bin) if a.bin else out / "bench_tokens.bin"
    if not bin_path.exists():
        n, _ = build_bench_bin(bin_path, a.chars)
        print(f"建立測試資料 {bin_path}：{n:,} tokens")
    n_tok = np.memmap(bin_path, dtype=np.uint16, mode="r").size
    mc = ModelConfig(vocab_size=a.vocab, block_size=1024, n_layer=12, n_head=8, n_embd=512, dropout=0.0, bias=False)
    workers = a.workers if a.workers is not None else min(4, os.cpu_count() or 1)
    plan = {
        "A": ("基本 DataLoader（單進程、無 pinned memory、同步傳輸）", 0, False, False, False, True, False),
        "B": (f"多進程 DataLoader（{workers} 進程）+ pin_memory + non_blocking", workers, True, True, False, True, False),
        "C": ("B + prefetch（persistent workers、prefetch_factor=4、CUDA stream 預先搬運）", workers, True, True, True, True, False),
        "D": ("C 但關閉混合精度（FP32）", workers, True, True, True, False, False),
        "E": ("C + Optimizer State Offloading（AdamW 在 CPU）", workers, True, True, True, True, True),
    }
    results = []
    for t in a.tests.split(","):
        desc, w, pin, nb, pf, amp, off = plan[t]
        print(f"\n=== 測試 {t}：{desc} ===", flush=True)
        try:
            r = run_test(t, desc, mc, bin_path, a, device, w, pin, nb, pf, amp, off)
        except torch.cuda.OutOfMemoryError as e:
            r = {"test": t, "desc": desc, "error": f"GPU 記憶體不足：{str(e)[:200]}"}
            torch.cuda.empty_cache()
        print(json.dumps(r, ensure_ascii=False), flush=True)
        results.append(r)
    rep = {"env": env, "settings": {"model": "12 層 / 寬 512 / 8 頭 / ctx 1024（與 NEXUX-1 相同）", "params_M": None,
                                     "batch": a.batch, "accum": a.accum, "tokens_per_step": a.batch * a.accum * 1024,
                                     "steps_measured": a.steps, "warmup": a.warmup, "data_tokens": int(n_tok), "seed": 1337},
           "results": results}
    rep["settings"]["params_M"] = round(sum(p.numel() for p in GPT(mc).parameters()) / 1e6, 2)
    (out / "bench_result.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n| 測試 | token/秒 | 步/秒 | GPU 使用率 | GPU 記憶體峰值 | CPU 使用率 | 資料等待 | 推估 epoch |")
    print("|---|---|---|---|---|---|---|---|")
    for r in results:
        if "error" in r:
            print(f"| {r['test']} | {r['error'][:40]} |||||||")
        else:
            print(f"| {r['test']} | {r['tokens_per_s']:,} | {r['steps_per_s']} | {r['gpu_util_avg']}% | {r['gpu_mem_peak_mb']} MB | "
                  f"{r['cpu_util_avg']}% | {r['data_wait_s']} 秒（{r['data_wait_pct']}%） | {r['epoch_minutes']} 分 |")


if __name__ == "__main__":
    main()
