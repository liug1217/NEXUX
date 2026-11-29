"""打包 Kaggle 上傳檔與 Notebook（每個模型各一份，互不包含對方的資料）。

python scripts/pack_kaggle.py general     → kaggle/nexux-1-general.pkg + kaggle/nexux-1-general.ipynb
python scripts/pack_kaggle.py code        → kaggle/nexux-1-code.pkg    + kaggle/nexux-1-code.ipynb
python scripts/pack_kaggle.py bench       → kaggle/nexux-hetero-bench.pkg + kaggle/nexux-hetero-bench.ipynb

.pkg = tar + lzma（Kaggle 會拒收含 __x__ 的檔名，所以打包成單一檔案）。
"""
import _bootstrap  # noqa: F401
import io
import json
import lzma
import sys
import tarfile
from pathlib import Path

from ownllm import registry
from ownllm.config import PROJECT_ROOT

EPOCHS = {"general": "4", "code": "5"}   # 從零訓練：依資料量估計各約 1.7～1.9 小時（T4，3.2 萬 token/秒）

CELL_TEMPLATE = r'''# {title}
# 這個 Notebook 只訓練 {name}，只會讀取自己的資料集 {pkg}，所有輸出在 /kaggle/working/{outdir}/
import os, sys, glob, lzma, tarfile, io, subprocess, shutil, json
MODEL = "{model}"
OTHER = {other!r}
pk = sorted(glob.glob("/kaggle/input/**/{pkg}", recursive=True))
assert pk, "找不到 {pkg}：請在 Add Input 加入資料集 {dataset}"
bad = [p for p in glob.glob("/kaggle/input/**/*.pkg", recursive=True) if any(o in os.path.basename(p) for o in OTHER)]
assert not bad, f"偵測到其他模型的資料 {{bad}}，為避免混用請移除該 Input"
# 環境偵測（不假設每次硬體相同）
print(subprocess.run("nvidia-smi; nproc; free -g; df -h /kaggle/working | tail -1", shell=True, capture_output=True, text=True).stdout)
SRC = "/tmp/nexux"
shutil.rmtree(SRC, ignore_errors=True); os.makedirs(SRC)
with tarfile.open(fileobj=io.BytesIO(lzma.decompress(open(pk[0], "rb").read()))) as t:
    t.extractall(SRC)
os.chdir(SRC)
os.environ.update(OWNLLM_MODEL=MODEL, OWNLLM_EPOCHS="{epochs}", OWNLLM_WORK="/kaggle/working", CUDA_VISIBLE_DEVICES="0")
# 若要接續上一版：把「這個模型」上一版 Notebook 的輸出加進 Input，程式只會採用 model_key 相同的權重
subprocess.run([sys.executable, "scripts/kaggle_run.py"], check=True)
print(open("/kaggle/working/{outdir}/MODEL.txt", encoding="utf-8").read())
'''

BENCH_CELL = r'''# NEXUXAI CPU + GPU 異質運算實驗（獨立實驗目錄 /kaggle/working/hetero，不訓練、不碰任何模型）
import os, sys, glob, lzma, tarfile, io, subprocess, shutil
pk = sorted(glob.glob("/kaggle/input/**/nexux-hetero-bench.pkg", recursive=True))
assert pk, "找不到 nexux-hetero-bench.pkg"
SRC = "/tmp/nexux"
shutil.rmtree(SRC, ignore_errors=True); os.makedirs(SRC)
with tarfile.open(fileobj=io.BytesIO(lzma.decompress(open(pk[0], "rb").read()))) as t:
    t.extractall(SRC)
os.chdir(SRC)
subprocess.run([sys.executable, "scripts/bench_hetero.py", "--out", "/kaggle/working/hetero", "--bin", "experiments/bench_tokens.bin",
                "--batch", "16", "--accum", "4", "--steps", "30", "--warmup", "5"], check=True)
'''


def notebook(src: str) -> dict:
    return {"cells": [{"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                       "source": src.splitlines(keepends=True)}],
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}, "kaggle": {"accelerator": "nvidiaTeslaT4", "isGpuEnabled": True}},
            "nbformat": 4, "nbformat_minor": 4}


def pack(files: list[tuple[Path, str]], out: Path):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as t:
        for p, arc in files:
            t.add(p, arc)
    out.write_bytes(lzma.compress(buf.getvalue(), preset=6))
    print(f"{out}：{len(files)} 檔、{out.stat().st_size / 2**20:.1f} MB")


def code_files():
    return [(p, p.relative_to(PROJECT_ROOT).as_posix()) for pat in ["ownllm/*.py", "scripts/*.py"]
            for p in sorted(PROJECT_ROOT.glob(pat))]


def main():
    what = sys.argv[1]
    kdir = PROJECT_ROOT / "kaggle"
    if what == "bench":
        b = PROJECT_ROOT / "experiments/hetero/local_1660s/bench_tokens.bin"
        files = code_files() + [(b, "experiments/bench_tokens.bin")]
        pack(files, kdir / "nexux-hetero-bench.pkg")
        (kdir / "nexux-hetero-bench.ipynb").write_text(json.dumps(notebook(BENCH_CELL), ensure_ascii=False, indent=1), encoding="utf-8")
        return
    info = registry.get(what)
    d = registry.model_dir(what)
    registry.check_datasets(what, d / "datasets/raw")
    files = code_files()
    for sub in ["config", "tokenizer", "datasets/raw", "datasets/processed"]:
        files += [(p, p.relative_to(PROJECT_ROOT).as_posix()) for p in sorted((d / sub).rglob("*")) if p.is_file()]
    files.append((d / "datasets/manifest.json", (d / "datasets/manifest.json").relative_to(PROJECT_ROOT).as_posix()))
    # 再確認一次：包裡沒有另一個模型的任何檔案
    others = [registry.get(o)["dir"] for o in registry.MODELS if o != what]
    assert not [a for _, a in files if any(a.startswith(o) for o in others)], "打包到另一個模型的檔案"
    name = d.name
    pack(files, kdir / f"{name}.pkg")
    src = CELL_TEMPLATE.format(title=f"{info['name']} 訓練", name=info["name"], pkg=f"{name}.pkg", dataset=f"{name}-data",
                               outdir=name, model=what, other=[registry.model_dir(o).name for o in registry.MODELS if o != what],
                               epochs=EPOCHS[what])
    (kdir / f"{name}.ipynb").write_text(json.dumps(notebook(src), ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Notebook：{kdir / (name + '.ipynb')}")


if __name__ == "__main__":
    main()
