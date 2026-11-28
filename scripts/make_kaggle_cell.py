"""把專案打包成「一個 Kaggle cell」：程式碼 + 手寫資料壓成 zip → base64 → 一段可直接貼上的 Python。
python scripts/make_kaggle_cell.py   → 產生 kaggle/kaggle_cell.py（以及 kaggle/own_llm_bundle.zip）"""
import _bootstrap  # noqa: F401
import base64
import io
import zipfile

from ownllm.config import PROJECT_ROOT

INCLUDE = ["ownllm/*.py", "scripts/_bootstrap.py", "scripts/build_datasets.py", "scripts/gen_code_dialogues.py",
           "scripts/kaggle_run.py", "configs/kaggle_t4.json", "data/raw/sample/*.jsonl", "data/raw/sample/*.txt",
           "data/raw/handwritten/*.jsonl", "docs/DATA_FORMAT.md"]


def main():
    buf = io.BytesIO()
    files = []
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for pat in INCLUDE:
            for p in sorted(PROJECT_ROOT.glob(pat)):
                rel = p.relative_to(PROJECT_ROOT).as_posix()
                z.write(p, rel)
                files.append(rel)
    data = buf.getvalue()
    out = PROJECT_ROOT / "kaggle"
    out.mkdir(exist_ok=True)
    (out / "own_llm_bundle.zip").write_bytes(data)
    b64 = base64.b64encode(data).decode()
    cell = (
        "import base64, io, zipfile, os, sys, subprocess\n"
        f"B = \"{b64}\"\n"
        "zipfile.ZipFile(io.BytesIO(base64.b64decode(B))).extractall('/tmp/own_llm')\n"
        "os.chdir('/tmp/own_llm')\n"
        "subprocess.run([sys.executable, 'scripts/kaggle_run.py'], check=True)\n"
    )
    (out / "kaggle_cell.py").write_text(cell, encoding="utf-8")
    print(f"打包 {len(files)} 個檔案，zip {len(data) / 1024:.0f} KB，cell {len(cell) / 1024:.0f} KB → {out / 'kaggle_cell.py'}")


if __name__ == "__main__":
    main()
