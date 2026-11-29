"""把整理好的資料（預設 data/mix_v6）依模型拆成兩套獨立資料集：複製，不搬動、不刪除原始資料。

python scripts/build_model_datasets.py            # 兩個都做
python scripts/build_model_datasets.py --model code

輸出：models/<模型>/datasets/raw/<資料群組>/ 以及 models/<模型>/datasets/manifest.json（來源、授權、檔案數、字數、重複次數）
"""
import _bootstrap  # noqa: F401
import argparse
import hashlib
import json
import shutil
from pathlib import Path

from ownllm import registry
from ownllm.config import PROJECT_ROOT
from ownllm.data import load_documents

LICENSE = {
    "zh_wiki": "中文維基百科，CC BY-SA 4.0（OpenCC 轉繁體）",
    "zh_govtw_open": "行政院開放資料，政府資料開放授權條款第 1 版（已遮蔽信箱與電話）",
    "zh_general_chat": "NEXUXAI 原創一般對話與知識問答（程式產生）",
    "zh_general_sample": "NEXUXAI 原創範例對話（手寫）",
    "code_local": "開源 Python 套件原始碼（PSF / MIT / BSD / Apache-2.0，逐套件檢查授權）",
    "zh_code_instruct_synth": "NEXUXAI 原創程式問答（題庫答案全部實際執行驗證）",
    "zh_code_concepts": "NEXUXAI 原創程式觀念問答（手寫）",
    "code_js_npm": "npm 開源套件 JavaScript 原始碼（MIT / ISC / BSD）",
    "docs_python_en": "Python 官方文件（PSF License）",
}


def build(model: str, src: Path) -> dict:
    info = registry.get(model)
    raw = registry.check_path(model, f"{info['dir']}/datasets/raw")
    cfg = json.loads((registry.model_dir(model) / "config" / "train.json").read_text(encoding="utf-8"))
    raw.mkdir(parents=True, exist_ok=True)
    groups = {}
    for g in info["groups"]:
        s = src / g
        if not s.exists():
            raise SystemExit(f"找不到資料 {s}")
        d = raw / g
        if d.exists():
            shutil.rmtree(d)          # 只清掉本模型資料夾裡的舊副本；原始資料 data/ 不動
        shutil.copytree(s, d)
        docs, files = load_documents(d)
        h = hashlib.sha256()
        for f in files:
            h.update(Path(f).read_bytes())
        recs, chars = len(docs), sum(map(len, docs))
        groups[g] = {"source": str(s.relative_to(PROJECT_ROOT)).replace("\\", "/"), "license": LICENSE.get(g, "未登記"),
                     "files": len(files), "records": recs, "chars": chars, "sha256": h.hexdigest(),
                     "repeat": cfg["data"]["repeat"].get(g, 1)}
        print(f"  [{model}] {g}: {len(files)} 檔、{recs:,} 筆、{chars / 1e6:.1f}M 字（重複 {groups[g]['repeat']} 次）")
    registry.check_datasets(model, raw)
    man = {"model": info["name"], "model_key": model, "groups": groups}
    (raw.parent / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=2), encoding="utf-8")
    return man


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(registry.MODELS), default=None)
    ap.add_argument("--src", default="data/mix_v6")
    a = ap.parse_args()
    src = PROJECT_ROOT / a.src
    for m in ([a.model] if a.model else list(registry.MODELS)):
        build(m, src)


if __name__ == "__main__":
    main()
