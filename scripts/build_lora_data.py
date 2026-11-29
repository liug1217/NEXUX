"""團隊成員外掛模組（LoRA）的資料：專長資料＋角色專屬對話，不含一般聊天（一般對話能力來自 General 本體）。

python scripts/build_lora_data.py
輸出：models/nexux-1-<外掛>/datasets/lora_raw/domain_<外掛>/  與  role_<外掛>/
- security / stem / insight / lingua：專長資料沿用 gen_member_data.py 產生的 domain_<外掛>（複製，不刪原檔）
- coder：專長資料取自 NEXUX-1 Code 的原創程式問答與程式觀念題（複製）
"""
import _bootstrap  # noqa: F401
import json
import shutil

from ownllm.config import PROJECT_ROOT
from gen_role_dialogues import role_dialogues

ROLE_N = {"coder": 800, "security": 900, "stem": 800, "insight": 800, "lingua": 700}


def write_jsonl(path, recs, prefix):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for i, r in enumerate(recs, 1):
            f.write(json.dumps(dict(id=f"{prefix}-{i:06d}", source="scripts/gen_role_dialogues.py", **r), ensure_ascii=False) + "\n")


def main():
    M = PROJECT_ROOT / "models"
    for key, n in ROLE_N.items():
        root = M / f"nexux-1-{key}" / "datasets" / "lora_raw"
        dom = root / f"domain_{key}"
        if dom.exists():
            shutil.rmtree(dom)
        dom.mkdir(parents=True)
        if key == "coder":
            src = M / "nexux-1-code/datasets/raw"
            for g in ["zh_code_instruct_synth", "zh_code_concepts"]:
                for f in (src / g).glob("*.jsonl"):
                    shutil.copy(f, dom / f"{g}-{f.name}")
        else:
            shutil.copy(M / f"nexux-1-{key}/datasets/raw/domain_{key}/data-00000.jsonl", dom / "data-00000.jsonl")
        recs = role_dialogues(key, n)
        write_jsonl(root / f"role_{key}" / "data-00000.jsonl", recs, f"role_{key}")
        size = sum(f.stat().st_size for f in dom.glob("*.jsonl"))
        print(f"[{key}] 專長資料 {size / 1e6:.1f} MB、角色對話 {len(recs)} 段")


if __name__ == "__main__":
    main()
