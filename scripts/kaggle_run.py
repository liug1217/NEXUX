"""Kaggle 一鍵流程：建資料 → tokenizer → 資料處理 → GPU 訓練（時間預算內）→ 匯出推論模型 → 測試樣本。

若 /kaggle/input 底下有上一版的輸出（ownllm_infer.pt + tokenizer.json），會沿用同一個 tokenizer，
並以上一版權重為起點繼續訓練（接續訓練）。
所有輸出在 /kaggle/working：
  ownllm_infer.pt   推論用模型（FP16 權重 + 設定 + tokenizer），下載回本機放到 runs/ 即可用 chat.py / serve.py 載入
  tokenizer.json    本版 tokenizer（下一版接續訓練用）
  runs/<run>/       訓練 checkpoint 與 metrics.csv
  report.json / eval.txt  訓練結果與測試樣本
"""
import _bootstrap  # noqa: F401
import json
import os
import shutil
import sys
import time
from pathlib import Path

import torch

T0 = time.time()
HARD_LIMIT_MIN = float(os.environ.get("OWNLLM_HARD_LIMIT_MIN", 700))   # Kaggle GPU 單次上限 12 小時，留緩衝
WORK = Path(os.environ.get("OWNLLM_WORK", "/kaggle/working"))
MODEL = os.environ.get("OWNLLM_MODEL", "")          # general / code：雙模型模式，只練這一個模型
CONFIG = os.environ.get("OWNLLM_CONFIG") or (f"models/nexux-1-{MODEL}/config/train.json" if MODEL else "configs/kaggle_v3.json")
os.environ.setdefault("OWNLLM_MAX_CODE_MB", "200")     # 程式碼原始檔上限（字元 MB）
TOK_PER_CHAR = {"code": 0.33, "chat": 0.7, "text": 1.0}  # 本機實測：中文約 1 字 1 token，程式碼約 3 字 1 token
CODE_SIDE = ("code_local", "code_python_local", "code_js_npm", "docs_python_en", "zh_code_instruct_synth", "zh_code_concepts")
GENERAL_SIDE = ("zh_general_chat", "zh_general_sample", "zh_govtw_open", "zh_wiki")


def est_tokens(name, repeat):
    """用資料集 stats.json 的字數與類型估計 token 數（含重複次數）。"""
    from ownllm.dataset_io import STANDARD_DIR, iter_records
    d = STANDARD_DIR / name
    if not (d / "stats.json").exists():
        return 0.0
    tot = 0.0
    for r in iter_records(d):
        body = r.get("text") or "".join(m["content"] for m in r["messages"])
        tot += len(body) * TOK_PER_CHAR[r["type"]]
    return tot * max(1, int(repeat.get(name, 1)))


def log(msg):
    print(f"[{(time.time() - T0) / 60:6.1f} 分] {msg}", flush=True)


def find_previous():
    root = Path(os.environ.get("OWNLLM_INPUT", "/kaggle/input"))
    if not root.exists():
        return None, None
    ckpts = sorted(root.rglob("ownllm_infer.pt"), key=lambda p: p.stat().st_mtime)
    if MODEL:   # 只接受同一個模型的上一版；團隊成員模型第一次訓練時改用它的起點模型（base，例如 General）
        import torch as _t
        from ownllm import registry as _reg
        base = _reg.get(MODEL).get("base")
        own, from_base = [], []
        for c in ckpts:
            k = (_t.load(c, map_location="cpu", weights_only=False).get("extra") or {}).get("model_key")
            if k == MODEL:
                own.append(c)
            elif base and k == base:
                from_base.append(c)
            else:
                log(f"略過不屬於 {MODEL} 的權重：{c}（model_key={k}）")
        ckpts = own or from_base
        if not own and from_base:
            log(f"{MODEL} 沒有上一版，從起點模型 {base} 分家：{from_base[-1]}")
        elif base and not ckpts:
            raise SystemExit(f"{MODEL} 需要起點模型 {base} 的權重，請把 {base} 的輸出加進 Input")
    if not ckpts:
        return None, None
    tok = ckpts[-1].parent / "tokenizer.json"
    return ckpts[-1], (tok if tok.exists() else None)


def build_all(cfg, build_datasets, log):
    """在 Kaggle 上自行建立資料（只有沒帶資料時才用）。"""
    import subprocess
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "opencc", "mwparserfromhell"], check=True)
    import build_external
    for name, fn in build_datasets.BUILDERS.items():
        log(f"建立資料集 {name}")
        fn()
    log("建立資料集 zh_govtw_open（下載行政院開放資料）")
    build_external.build_gov()
    rep = cfg.data.repeat
    code_tok = sum(est_tokens(n, rep) for n in CODE_SIDE)
    gen_tok = sum(est_tokens(n, rep) for n in GENERAL_SIDE if n != "zh_wiki")
    wiki_chars = int(max(5e6, (code_tok - gen_tok) / TOK_PER_CHAR["text"]))
    log(f"程式碼側估計 {code_tok / 1e6:.1f}M tokens，其他一般中文 {gen_tok / 1e6:.1f}M → 維基百科取 {wiki_chars / 1e6:.0f}M 字")
    build_external.build_wiki(wiki_chars)


def main():
    sys.path.insert(0, str(Path(__file__).parent))
    from ownllm.checkpoint import load_checkpoint, load_for_inference
    from ownllm.config import Config
    from ownllm.data import load_documents, prepare_dataset, weighted_docs
    from ownllm.generate import chat_reply, complete
    from ownllm.tokenizer import OwnTokenizer
    from ownllm.trainer import train
    import build_datasets

    WORK.mkdir(parents=True, exist_ok=True)
    log(f"PyTorch {torch.__version__}，CUDA：{torch.cuda.is_available()}，"
        f"GPU：{torch.cuda.get_device_name(0) if torch.cuda.is_available() else '無'}")
    cfg = Config.load(CONFIG)
    if MODEL:
        from ownllm import registry
        registry.check_config(MODEL, cfg)
        registry.check_datasets(MODEL, cfg.resolve(cfg.data.raw_dir))
        log(f"雙模型模式：只訓練 {registry.get(MODEL)['name']}，資料 {cfg.data.raw_dir}")

    # 1. 建立標準資料集：程式碼與手寫 → 政府資料 → 依程式碼 token 數決定維基百科字數（一般中文 : 程式碼 ≈ 1 : 1）
    raw_ready = cfg.resolve(cfg.data.raw_dir)
    if MODEL:
        log(f"使用 {MODEL} 專屬資料：{raw_ready}")
    elif raw_ready.exists() and any(raw_ready.rglob("*.jsonl")):
        log(f"使用已備妥的資料（與本機相同）：{raw_ready}")
    else:
        build_all(cfg, build_datasets, log)


    # 2. tokenizer：有上一版就沿用
    prev_ckpt, prev_tok = find_previous()
    tok_path = cfg.resolve(cfg.data.tokenizer_path)
    if prev_ckpt and prev_tok:
        log(f"找到上一版：{prev_ckpt}，沿用 tokenizer 並接續訓練")
        tok_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(prev_tok, tok_path)
        prev = load_checkpoint(prev_ckpt)
        cfg.model = type(cfg.model)(**prev["config"]["model"])   # 結構必須一致
        local_init = cfg.resolve(f"models/nexux-1-{MODEL}/checkpoints/init_from.pt" if MODEL else "data/init_from.pt")
        local_init.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model": {k: v.float() for k, v in prev["model"].items()}, "config": prev["config"],
                    "step": prev["step"]}, local_init)
        cfg.train.init_from = str(local_init)
        if cfg.train.lora_r > 0:
            log(f"LoRA 外掛：凍結 {prev_ckpt.parent.name} 的權重，只訓練外掛（r={cfg.train.lora_r}）")
        cfg.run_name = cfg.run_name + "_cont"
    elif MODEL and tok_path.exists():
        log(f"使用本機預先訓練好的 {MODEL} 分詞器：{tok_path}")
    else:
        log("訓練 tokenizer")
        docs, files, groups = load_documents(cfg.resolve(cfg.data.raw_dir), with_groups=True)
        log(f"  {len(docs):,} 份文件、{sum(map(len, docs)) / 1e6:.0f}M 字元")
        tok = OwnTokenizer.train(weighted_docs(docs, groups, cfg.data.repeat), cfg.data.vocab_size, cfg.data.min_frequency)
        tok.save(tok_path)
        del docs, files, groups
        log(f"  vocab {tok.vocab_size}")
    tok = OwnTokenizer.load(tok_path)
    OUT = WORK / f"nexux-1-{MODEL}" if MODEL else WORK      # 雙模型模式：所有輸出放在自己的子資料夾
    OUT.mkdir(parents=True, exist_ok=True)
    shutil.copy(tok_path, OUT / "tokenizer.json")

    # 3. 資料處理
    import hashlib
    proc = cfg.resolve(cfg.data.processed_dir)
    tok_sha = hashlib.sha256(tok_path.read_bytes()).hexdigest()
    if MODEL and (proc / "meta.json").exists() and (proc / "tokenizer.sha256").exists()             and (proc / "tokenizer.sha256").read_text().strip() == tok_sha:
        log("使用本機 CPU 預先處理好的 token 資料（分詞器相同，略過 token 化）")
        meta = json.loads((proc / "meta.json").read_text(encoding="utf-8"))
    else:
        log("token 化與切分")
        meta = prepare_dataset(cfg.resolve(cfg.data.raw_dir), tok, proc,
                               cfg.data.val_ratio, cfg.data.seed, cfg.data.repeat)
        (proc / "tokenizer.sha256").write_text(tok_sha)
    log(f"  訓練 {meta['train_tokens'] / 1e6:.1f}M tokens、驗證 {meta['val_tokens'] / 1e6:.2f}M tokens")
    log(f"  各資料集訓練 token：{meta['train_tokens_per_group']}")
    g = meta["train_tokens_per_group"]
    c_side = sum(v for k, v in g.items() if k in CODE_SIDE)
    g_side = sum(v for k, v in g.items() if k in GENERAL_SIDE)
    if not MODEL: log(f"  實際比例：程式碼 {c_side / 1e6:.1f}M（{c_side / (c_side + g_side):.0%}）、一般中文 {g_side / 1e6:.1f}M（{g_side / (c_side + g_side):.0%}）")

    # 依資料量決定步數（與本機相同邏輯）：資料看完一遍就停；時間上限只當安全網
    import math
    tps = cfg.train.batch_size * cfg.train.grad_accum_steps * cfg.model.block_size
    cfg.train.max_steps = math.ceil(meta["train_tokens"] * float(os.environ.get("OWNLLM_EPOCHS", 1)) / tps)
    cfg.train.warmup_steps = max(50, cfg.train.max_steps // 20)
    cfg.train.eval_interval = cfg.train.save_interval = max(50, cfg.train.max_steps // 10)
    if os.environ.get("OWNLLM_LR"):
        cfg.train.lr = float(os.environ["OWNLLM_LR"])
        cfg.train.min_lr = cfg.train.lr / 10
    log(f"依資料量設定：每步 {tps:,} token，{os.environ.get('OWNLLM_EPOCHS', 1)} 遍 = {cfg.train.max_steps} 步，學習率 {cfg.train.lr}")
    # 4. 訓練（時間預算 = 剩餘時間扣掉匯出與測試的緩衝）
    remain = HARD_LIMIT_MIN - (time.time() - T0) / 60 - 25
    cfg.train.time_budget_min = max(10.0, min(cfg.train.time_budget_min or remain, remain))
    log(f"開始訓練，時間預算 {cfg.train.time_budget_min:.0f} 分鐘")
    result = train(cfg)
    log(f"訓練結束：{result}")

    # 5. 匯出推論模型
    run_dir = Path(result["run_dir"])
    best = run_dir / "ckpt_best.pt"
    src = best if best.exists() else run_dir / "ckpt_last.pt"
    st = load_checkpoint(src)
    extra = {"exported_from": src.name, "model_key": MODEL or None, "model_name": registry.get(MODEL)["name"] if MODEL else "NEXUX-1"}
    eval_ckpt = OUT / "ownllm_infer.pt"
    if cfg.train.lora_r > 0:
        # LoRA：只匯出外掛模組（幾 MB）；回答時由伺服器把外掛加回 General 本體
        from ownllm.lora import base_state, merge
        lora_sd = {k: v.half() for k, v in st["model"].items() if ".lora_A" in k or ".lora_B" in k}
        scale = cfg.train.lora_alpha / cfg.train.lora_r
        extra.update(adapter=True, base=registry.get(MODEL)["base"], lora_r=cfg.train.lora_r, lora_alpha=cfg.train.lora_alpha, lora_scale=scale,
                     base_step=prev["step"] if prev_ckpt else None)
        torch.save({"adapter": lora_sd, "config": st["config"], "tokenizer": st["tokenizer"], "step": st["step"], "best_val": st["best_val"],
                    "extra": extra}, OUT / "ownllm_infer.pt")
        # 測試用：合併成完整權重放在暫存區（不放進輸出，避免檔案變大）
        full = {k.replace(".base.", "."): v for k, v in st["model"].items() if ".lora_" not in k}
        merged = merge(full, {k: v for k, v in st["model"].items() if ".lora_" in k}, scale)
        eval_ckpt = Path("/tmp/merged_eval.pt") if Path("/tmp").exists() else OUT / "_merged_eval.pt"
        cfg_plain = dict(st["config"]); cfg_plain["train"] = dict(cfg_plain["train"], lora_r=0)
        torch.save({"model": {k: v.half() for k, v in merged.items()}, "config": cfg_plain, "tokenizer": st["tokenizer"],
                    "step": st["step"], "best_val": st["best_val"], "optimizer": None, "scaler": None, "rng": None, "extra": extra}, eval_ckpt)
        log(f"已匯出外掛模組 {OUT / 'ownllm_infer.pt'}（{(OUT / 'ownllm_infer.pt').stat().st_size / 1e6:.1f} MB，第 {st['step']} 步）")
    else:
        torch.save({"model": {k: v.half() for k, v in st["model"].items()}, "config": st["config"],
                    "tokenizer": st["tokenizer"], "step": st["step"], "best_val": st["best_val"],
                    "optimizer": None, "scaler": None, "rng": None, "extra": extra}, OUT / "ownllm_infer.pt")
        log(f"已匯出 {OUT / 'ownllm_infer.pt'}（來自 {src.name}，第 {st['step']} 步）")

    # 6. 測試樣本
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tok2, _, _ = load_for_inference(eval_ckpt, dev)
    GEN_P = ["你好", "你是誰？", "今天天氣怎樣？", "為什麼天空是藍色的？", "台灣最高的山是哪一座？", "講一個睡前故事"]
    CODE_P = ["請用 Python 寫一個函式，判斷一個整數是不是質數", "用 Python 寫一個函式 reverse_words，把句子裡的單字順序反過來",
              "做一個綠色主題的計數器網頁，有加一、減一和歸零按鈕", "list 和 tuple 差在哪裡？", "JavaScript 怎麼把陣列排序？"]
    prompts = ["你好", "你是誰？", "今天天氣怎樣？", "為什麼天空是藍色的？", "台灣最高的山是哪一座？", "講一個睡前故事", "請用 Python 寫一個函式，判斷一個整數是不是質數",
               "用 Python 寫一個函式 reverse_words，把句子裡的單字順序反過來",
               "做一個綠色主題的計數器網頁，有加一、減一和歸零按鈕",
               "資料表 students(name TEXT, class TEXT, score INTEGER)，請寫 SQL：找出分數大於 80 的學生",
               "list 和 tuple 差在哪裡？", "JavaScript 怎麼把陣列排序？"]
    if MODEL:
        MEMBER_P = {
            "coder": ["你好", "請用 Python 寫一個函式 is_prime，判斷一個整數是不是質數。", "我的程式出現 TypeError，怎麼辦？", "list 和 tuple 差在哪裡？", "你是誰？"],
            "security": ["我收到簡訊說包裹地址不完整要點連結補填，是詐騙嗎？", "怎麼設定一個安全的密碼？",
                         "這段程式有安全問題嗎？\n```python\ndef find_user(conn, name):\n    sql = \"SELECT * FROM users WHERE name = '\" + name + \"'\"\n    return conn.execute(sql).fetchall()\n```", "你是誰？"],
            "stem": ["37 加 58 等於多少？", "解方程式 3x + 5 = 20", "半徑 5 公分的圓，面積是多少？（π 取 3.14）", "為什麼天空是藍色的？", "牛頓第二運動定律是什麼？", "你是誰？"],
            "insight": ["幫我分析這份資料：\n| 月份 | 訂單數 |\n|---|---|\n| 1月 | 120 |\n| 2月 | 150 |\n| 3月 | 180 |", "TCP 和 UDP 差在哪裡？", "相關和因果有什麼不同？", "你是誰？"],
            "lingua": ["幫我改錯字：他跑的很快。", "幫我加上標點符號：今天天氣很好我們去公園散步", "把這句轉成繁體中文：我们明天再见", "翻譯成英文：謝謝你的幫忙。", "你是誰？"],
        }
        prompts = GEN_P if MODEL == "general" else CODE_P if MODEL == "code" else MEMBER_P.get(MODEL, GEN_P)
    lines = []
    for p in prompts:
        r = chat_reply(model, tok2, [{"role": "user", "content": p}], max_new_tokens=300, temperature=0)
        lines.append(f"### 使用者：{p}\n{r}\n")
    lines.append("### 續寫 def fibonacci(n):\n" + complete(model, tok2, "def fibonacci(n):", max_new_tokens=120, temperature=0))
    (OUT / "eval.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    report = {"result": result, "meta": meta, "exported_step": st["step"], "best_val": st["best_val"],
              "continued_from": str(prev_ckpt) if prev_ckpt else None, "total_minutes": (time.time() - T0) / 60}
    (OUT / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    # 7. 完整測試（與測試報告同一批 48 題，溫度 0），結果存成 report_eval.json
    import subprocess
    suite = ["--suite", registry.get(MODEL)["eval_suite"]] if MODEL else []
    log(f"執行完整測試（{MODEL or '48 題'}）")
    subprocess.run([sys.executable, str(Path(__file__).parent / "report_eval.py"), "--out", str(OUT / "report_eval.json"),
                    *suite, str(eval_ckpt)], check=False)
    if MODEL:   # 保存可續訓的 checkpoint 與訓練紀錄（不含資料）
        for f in ("ckpt_last.pt", "metrics.csv", "config.json"):
            if (run_dir / f).exists():
                shutil.copy(run_dir / f, OUT / f)
        (OUT / "MODEL.txt").write_text(f"{registry.get(MODEL)['name']}（model_key={MODEL}）" + chr(10), encoding="utf-8")
    log("全部完成")


if __name__ == "__main__":
    main()
