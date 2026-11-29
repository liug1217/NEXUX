"""NEXUX-1 雙模型登記表：每個模型的名稱、資料夾、專屬資料群組，以及「不准寫進別的模型資料夾」的路徑保護。

兩個模型共用 ownllm 的架構與訓練程式，但資料、分詞器、設定、權重、checkpoint、紀錄、評估全部分開。
"""
from __future__ import annotations

from pathlib import Path

from .config import PROJECT_ROOT

MODELS = {
    "general": {
        "name": "NEXUX-1 General",
        "dir": "models/nexux-1-general",
        # 一般中文：維基百科、行政院開放資料、原創一般對話與知識、原創範例對話
        "groups": ["zh_wiki", "zh_govtw_open", "zh_general_chat", "zh_general_sample"],
        "eval_suite": "general",
    },
    "code": {
        "name": "NEXUX-1 Code",
        "dir": "models/nexux-1-code",
        # 程式：開源原始碼、原創程式問答（執行驗證）、程式觀念、JavaScript 開源套件、Python 官方文件
        "groups": ["code_local", "zh_code_instruct_synth", "zh_code_concepts", "code_js_npm", "docs_python_en"],
        "eval_suite": "code",
    },
    # 團隊成員共用的專屬模型：都從 NEXUX-1 General 分家（base），再用各自的領域資料微調
    "security": {"name": "NEXUX-1 Security", "dir": "models/nexux-1-security", "base": "general",
                 "groups": ["domain_security", "replay_general"], "eval_suite": "general", "members": ["資安工程師", "資安顧問"]},
    "stem": {"name": "NEXUX-1 STEM", "dir": "models/nexux-1-stem", "base": "general",
             "groups": ["domain_stem", "replay_general"], "eval_suite": "general", "members": ["科學顧問", "數學顧問"]},
    "insight": {"name": "NEXUX-1 Insight", "dir": "models/nexux-1-insight", "base": "general",
                "groups": ["domain_insight", "replay_general"], "eval_suite": "general", "members": ["研究顧問", "資料分析師"]},
    "lingua": {"name": "NEXUX-1 Lingua", "dir": "models/nexux-1-lingua", "base": "general",
               "groups": ["domain_lingua", "replay_general"], "eval_suite": "general", "members": ["語言顧問"]},
}

SUBDIRS = ("config", "tokenizer", "checkpoints", "datasets", "logs", "evaluation")


def get(model: str) -> dict:
    if model not in MODELS:
        raise SystemExit(f"未知的模型 {model!r}，只能是：{', '.join(MODELS)}")
    return MODELS[model]


def model_dir(model: str, root: Path | None = None) -> Path:
    return (root or PROJECT_ROOT) / get(model)["dir"]


def check_path(model: str, path: str | Path, root: Path | None = None) -> Path:
    """路徑必須在這個模型自己的資料夾內，且不能落在另一個模型的資料夾 → 否則直接報錯。"""
    root = root or PROJECT_ROOT
    p = Path(path)
    p = (p if p.is_absolute() else root / p).resolve()
    own = model_dir(model, root).resolve()
    for other in MODELS:
        if other != model and p.is_relative_to(model_dir(other, root).resolve()):
            raise SystemExit(f"[路徑保護] {model} 模型不可寫入 {other} 模型的資料夾：{p}")
    if not p.is_relative_to(own):
        raise SystemExit(f"[路徑保護] {model} 模型的檔案必須在 {own} 內，收到：{p}")
    return p


def check_config(model: str, cfg, root: Path | None = None) -> None:
    """訓練前檢查設定檔：資料、分詞器、處理後資料、輸出位置都必須在自己的資料夾。"""
    for label, rel in [("raw_dir", cfg.data.raw_dir), ("processed_dir", cfg.data.processed_dir),
                       ("tokenizer_path", cfg.data.tokenizer_path), ("out_dir", cfg.train.out_dir)]:
        check_path(model, rel, root)
    if cfg.train.init_from:
        check_path(model, cfg.train.init_from, root)


def check_datasets(model: str, raw_dir: Path) -> None:
    """資料夾裡只能有這個模型的資料群組，混到另一個模型的資料就停止。"""
    want = set(get(model)["groups"])
    have = {p.name for p in Path(raw_dir).iterdir() if p.is_dir()}
    foreign = have - want
    if foreign:
        raise SystemExit(f"[資料保護] {model} 的資料夾出現不屬於它的資料：{sorted(foreign)}")
    missing = want - have
    if missing:
        raise SystemExit(f"[資料保護] {model} 缺少資料：{sorted(missing)}")
