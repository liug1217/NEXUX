"""產生「可以用鍵盤輸入」的 Kaggle cell：專案用 lzma 壓縮 + base85 編碼，切成固定長度的行，
每行附 CRC32 檢查碼，Kaggle 端逐行驗證，哪一行打錯會直接指出行號。
python scripts/make_kaggle_typed.py → kaggle/typed_cell.py"""
import _bootstrap  # noqa: F401
import base64
import io
import lzma
import tarfile
import zlib

from ownllm.config import PROJECT_ROOT

INCLUDE = ["ownllm/*.py", "scripts/_bootstrap.py", "scripts/build_datasets.py", "scripts/gen_code_dialogues.py",
           "scripts/kaggle_run.py", "configs/kaggle_t4.json", "data/raw/sample/*.jsonl", "data/raw/sample/*.txt",
           "data/raw/handwritten/*.jsonl"]
WIDTH = 120


def main():
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for pat in INCLUDE:
            for p in sorted(PROJECT_ROOT.glob(pat)):
                tar.add(p, arcname=p.relative_to(PROJECT_ROOT).as_posix())
    raw = buf.getvalue()
    comp = lzma.compress(raw, preset=9 | lzma.PRESET_EXTREME)
    enc = base64.b85encode(comp).decode()
    lines = [enc[i:i + WIDTH] for i in range(0, len(enc), WIDTH)]
    body = "\n".join(f"{zlib.crc32(l.encode()) & 0xffff:04x}{l}" for l in lines)
    cell = (
        "import base64,lzma,io,tarfile,zlib,os,sys,subprocess\n"
        "D='''\n" + body + "\n'''\n"
        "L=[x for x in D.split() if x]\n"
        "bad=[i+1 for i,x in enumerate(L) if '%04x'%(zlib.crc32(x[4:].encode())&0xffff)!=x[:4]]\n"
        "assert not bad,'這些行打錯了：%s'%bad\n"
        "tarfile.open(fileobj=io.BytesIO(lzma.decompress(base64.b85decode(''.join(x[4:] for x in L))))).extractall('/tmp/own_llm')\n"
        "os.chdir('/tmp/own_llm');print('解壓縮完成',len(L),'行')\n"
        "subprocess.run([sys.executable,'scripts/kaggle_run.py'],check=True)\n"
    )
    out = PROJECT_ROOT / "kaggle"
    out.mkdir(exist_ok=True)
    (out / "typed_cell.py").write_text(cell, encoding="utf-8")
    print(f"tar {len(raw) / 1024:.0f} KB → lzma {len(comp) / 1024:.0f} KB → base85 {len(enc) / 1024:.0f} KB，"
          f"{len(lines)} 行，cell 共 {len(cell) / 1024:.0f} KB")


if __name__ == "__main__":
    main()
