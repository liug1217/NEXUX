"""從本機已安裝的 Python（不上網）收集「寬鬆授權」的程式碼當訓練語料。

來源：
  1. Python 標準函式庫原始碼（PSF License）
  2. site-packages 中，授權屬於允許清單（MIT/BSD/Apache/PSF/ISC）且列在 PACKAGES 的套件
規則：逐一讀取套件 metadata 判斷授權；不符合或不明者排除。去重複、跳過過大/非 UTF-8/疑似壓縮檔。
輸出：data/raw/code_local/<來源>/<相對路徑>，並寫 SOURCES.md（授權清單）與 manifest.json。

python scripts/collect_code_corpus.py
"""
import _bootstrap  # noqa: F401
import hashlib
import json
import re
import shutil
import sysconfig
from importlib import metadata
from pathlib import Path

from ownllm.config import PROJECT_ROOT

OUT = PROJECT_ROOT / "data" / "raw" / "code_local"
EXTS = {".py", ".js", ".html", ".htm", ".css"}
MAX_BYTES = 300_000
# 第一版選擇的套件（通用工程程式碼為主）；之後可再擴充
PACKAGES = [
    "torch", "numpy", "networkx", "pip", "Pygments", "setuptools", "pydantic", "pytest", "rich",
    "Werkzeug", "Flask", "Jinja2", "click", "requests", "urllib3", "packaging", "fsspec", "anyio",
    "filelock", "typer", "idna", "PyYAML", "markdown-it-py", "pluggy", "h11", "colorama",
    "charset-normalizer", "einops", "itsdangerous", "blinker", "python-dotenv", "MarkupSafe",
    "iniconfig", "mdurl", "typing_extensions", "pypdf", "pillow",
]
ALLOW = re.compile(r"\b(MIT|BSD|Apache|PSF|Python Software Foundation|ISC|0BSD|MIT-CMU)\b", re.I)
DENY = re.compile(r"\b(GPL|LGPL|AGPL|MPL|Mozilla|Proprietary|LicenseRef)\b", re.I)


def license_of(dist) -> str:
    md = dist.metadata
    parts = [md.get("License-Expression") or "", (md.get("License") or "").split("\n")[0][:80]]
    parts += [c.split("::")[-1].strip() for c in (md.get_all("Classifier") or []) if c.startswith("License")]
    return " | ".join(p for p in parts if p)


def ok_text(b: bytes) -> str | None:
    if len(b) > MAX_BYTES or b"\x00" in b:
        return None
    try:
        s = b.decode("utf-8")
    except UnicodeDecodeError:
        return None
    lines = s.splitlines() or [""]
    if sum(map(len, lines)) / len(lines) > 200:   # 疑似壓縮 / 自動產生的資料檔
        return None
    if len(s.strip()) < 50:
        return None
    return s


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    seen: set[str] = set()
    manifest = {"sources": [], "files": 0, "bytes": 0, "skipped": 0, "duplicates": 0}

    def take(src_root: Path, files, label: str, lic: str):
        n = nb = 0
        for f in files:
            if f.suffix.lower() not in EXTS or not f.is_file():
                continue
            if "__pycache__" in f.parts or "site-packages" in f.relative_to(src_root).parts:
                continue
            s = ok_text(f.read_bytes())
            if s is None:
                manifest["skipped"] += 1
                continue
            h = hashlib.sha256(s.encode()).hexdigest()
            if h in seen:
                manifest["duplicates"] += 1
                continue
            seen.add(h)
            dst = OUT / label / f.relative_to(src_root)
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(s, encoding="utf-8", newline="\n")
            n += 1
            nb += len(s.encode())
        manifest["sources"].append({"name": label, "license": lic, "files": n, "bytes": nb})
        manifest["files"] += n
        manifest["bytes"] += nb
        print(f"  {label:<22} {n:5d} 檔  {nb / 2**20:6.1f} MB  [{lic}]")

    stdlib = Path(sysconfig.get_paths()["stdlib"])
    print("收集中：")
    take(stdlib, stdlib.rglob("*"), "python_stdlib", "PSF-2.0（Python 標準函式庫）")

    excluded = []
    for name in PACKAGES:
        try:
            dist = metadata.distribution(name)
        except metadata.PackageNotFoundError:
            excluded.append((name, "未安裝"))
            continue
        lic = license_of(dist)
        if not ALLOW.search(lic) or DENY.search(lic):
            excluded.append((name, f"授權不在允許清單：{lic or '不明'}"))
            continue
        files = [Path(dist.locate_file(f)) for f in (dist.files or [])]
        root = Path(dist.locate_file(""))
        take(root, files, name, lic)

    for n, why in excluded:
        print(f"  排除 {n}：{why}")
    manifest["excluded"] = [{"name": n, "reason": w} for n, w in excluded]
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# 本機程式碼語料來源與授權", "",
             "由 `scripts/collect_code_corpus.py` 從本機已安裝的 Python 環境複製，未從網路下載。", "",
             "| 來源 | 授權 | 檔案數 | 大小 |", "|---|---|---|---|"]
    for s in manifest["sources"]:
        lines.append(f"| {s['name']} | {s['license']} | {s['files']} | {s['bytes'] / 2**20:.1f} MB |")
    lines += ["", "排除：", *[f"- {n}：{w}" for n, w in excluded]]
    (OUT / "SOURCES.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"合計 {manifest['files']} 檔、{manifest['bytes'] / 2**20:.1f} MB；"
          f"跳過 {manifest['skipped']}、重複 {manifest['duplicates']}")


if __name__ == "__main__":
    main()
