"""產生 / 重建所有標準格式資料集（docs/DATA_FORMAT.md），全部來自本機，不連網路。

python scripts/build_datasets.py            # 全部
python scripts/build_datasets.py docs_python_en code_js_npm   # 只建指定的

資料集：
  zh_general_sample      手寫中文一般對話與短文（原創）
  zh_code_concepts       手寫中文程式觀念問答（原創，data/raw/handwritten/*.jsonl）
  zh_code_instruct_synth 程式產生並實際執行驗證的中文程式問答（原創模板）
  code_python_local      本機 Python 標準函式庫 + 寬鬆授權套件原始碼
  code_js_npm            本機 Node.js 內附 npm 依賴套件的 JavaScript（寬鬆授權）
  docs_python_en         本機 Python 官方文件 HTML 轉純文字（PSF-2.0）
"""
import _bootstrap  # noqa: F401
import json
import os
import re
import shutil
import sys
import sysconfig
from html.parser import HTMLParser
from importlib import metadata
from pathlib import Path

from ownllm.config import PROJECT_ROOT
from ownllm.dataset_io import DatasetWriter

RAW = PROJECT_ROOT / "data" / "raw"
ALLOW = re.compile(r"\b(MIT|BSD|Apache|PSF|Python Software Foundation|ISC|0BSD|MIT-CMU|MIT-0|BlueOak|Unlicense|CC0|Zlib)\b", re.I)
DENY = re.compile(r"\b(GPL|LGPL|AGPL|MPL|Mozilla|Proprietary|LicenseRef|Artistic)\b", re.I)
MAX_BYTES = 300_000


def ok_code(b: bytes) -> str | None:
    if len(b) > MAX_BYTES or b"\x00" in b:
        return None
    try:
        s = b.decode("utf-8")
    except UnicodeDecodeError:
        return None
    lines = s.splitlines() or [""]
    if sum(map(len, lines)) / len(lines) > 200 or len(s.strip()) < 50:   # 壓縮檔 / 資料檔 / 太短
        return None
    return s


# ---------------------------------------------------------------- 手寫一般對話
def build_zh_general_sample():
    w = DatasetWriter("zh_general_sample", """
手寫的原創繁體中文一般對話與短文（專案建立時撰寫）。
- 用途：讓模型學會基本中文對話格式與自我介紹。資料量很小，主要是格式示範。
- 授權：原創（專案自有）。""")
    for line in (RAW / "sample" / "dialogues.jsonl").read_text(encoding="utf-8").split("\n"):
        if line.strip():
            w.add("chat", "zh-Hant", "data/raw/sample/dialogues.jsonl（原創手寫）", "原創（專案自有）",
                  messages=json.loads(line)["messages"], tags=["一般對話"])
    text = (RAW / "sample" / "text.txt").read_text(encoding="utf-8")
    for para in re.split(r"\n\s*\n", text):
        if para.strip():
            w.add("text", "zh-Hant", "data/raw/sample/text.txt（原創手寫）", "原創（專案自有）", text=para.strip(), tags=["短文"])
    w.close()


# ---------------------------------------------------------------- 一般對話（原創題庫組合 + 程式計算題）
def build_zh_general_chat():
    from gen_general import TEXTS, generate
    w = DatasetWriter("zh_general_chat", """
原創繁體中文一般對話：打招呼、自我介紹、情緒回應、日常閒聊、一般常識（自然、台灣、地理、健康、語文、交通、公民）、
多輪對話，以及由程式計算並驗算答案的算數、單位換算、日期題；另含原創短文。
- 來源：scripts/general_bank_chat.py、general_bank_knowledge.py、general_bank_knowledge2.py（專案手寫），由 scripts/gen_general.py 組合。
- 用途：讓模型學會一般中文對話，避免只會程式。
- 授權：原創（專案自有）。""")
    for msgs, tags in generate():
        w.add("chat", "zh-Hant", "scripts/gen_general.py（原創題庫組合）", "原創（專案自有）", messages=msgs, tags=tags)
    for t in TEXTS:
        w.add("text", "zh-Hant", "scripts/general_bank_knowledge2.py（原創短文）", "原創（專案自有）", text=t, tags=["短文"])
    w.close()


# ---------------------------------------------------------------- 手寫程式觀念
def build_zh_code_concepts():
    w = DatasetWriter("zh_code_concepts", """
手寫的原創繁體中文程式觀念問答（Python、JavaScript、HTML/CSS、Git、資料結構、演算法、除錯習慣等）。
- 來源：`data/raw/handwritten/*.jsonl`，由專案撰寫，內容為原創解說。
- 用途：讓模型學會用中文解釋程式觀念。
- 授權：原創（專案自有）。""")
    for p in sorted((RAW / "handwritten").glob("*.jsonl")):
        for ln, line in enumerate(p.read_text(encoding="utf-8").split("\n"), 1):
            if not line.strip():
                continue
            obj = json.loads(line)
            w.add("chat", "zh-Hant", f"data/raw/handwritten/{p.name}:{ln}（原創手寫）", "原創（專案自有）",
                  messages=obj["messages"], tags=obj.get("tags", ["程式觀念"]))
    w.close()


# ---------------------------------------------------------------- 合成程式問答
def build_zh_code_instruct_synth():
    sys.path.insert(0, str(Path(__file__).parent))
    import gen_code_dialogues as g
    w = DatasetWriter("zh_code_instruct_synth", """
用 `scripts/gen_code_dialogues.py` 以原創模板自動組合的中文程式問答。
- 題型：寫函式、解釋程式、找錯修正、多輪追問、物件導向、檔案/常用函式庫寫法、JavaScript、HTML/CSS 網頁、SQL。
- 品質保證：每題 Python 解答實際執行測試；錯誤版本必須能被測試抓到；JavaScript 用本機 Node.js 執行測試；
  SQL 用 sqlite3 實際執行比對結果；HTML 檢查標籤成對。
- 限制：模板組合的句型多樣性有限，屬於格式與基礎能力訓練資料。
- 授權：原創（專案自有）。""")
    for msgs, tags in g.generate(n=g.DEFAULT_N, seed=2026):
        w.add("chat", "zh-Hant", "scripts/gen_code_dialogues.py（原創模板）", "原創（專案自有）", messages=msgs, tags=tags)
    w.close()


# ---------------------------------------------------------------- 本機 Python 程式碼
PY_PACKAGES = [
    # 通用工程
    "torch", "numpy", "networkx", "pip", "Pygments", "setuptools", "pydantic", "pytest", "rich", "Werkzeug",
    "Flask", "Jinja2", "click", "requests", "urllib3", "packaging", "fsspec", "anyio", "filelock", "typer",
    "idna", "PyYAML", "markdown-it-py", "pluggy", "h11", "charset-normalizer", "einops", "itsdangerous",
    "blinker", "python-dotenv", "MarkupSafe", "iniconfig", "mdurl", "typing_extensions", "pypdf", "pillow",
    # 第二批：科學計算 / 機器學習工具 / 其他
    "sympy", "scipy", "mpmath", "transformers", "huggingface_hub", "onnxruntime", "protobuf", "shapely",
    "pyproj", "pycparser", "cffi", "torchaudio", "av", "httpx2", "httpcore2", "ctranslate2", "demucs",
    "pypinyin", "faster-whisper", "safetensors", "tokenizers", "julius", "annotated-types", "shellingham",
    "truststore", "typing-inspection", "soundfile", "pycryptodome",
    # 第三批：Kaggle 等環境常見的資料科學 / 網頁框架套件（本機沒裝的會自動略過）
    "pandas", "scikit-learn", "matplotlib", "seaborn", "statsmodels", "xgboost", "lightgbm", "catboost",
    "keras", "jax", "flax", "optax", "Django", "fastapi", "starlette", "SQLAlchemy", "bokeh", "plotly",
    "nltk", "spacy", "joblib", "dask", "pyarrow", "lxml", "beautifulsoup4", "ipython", "tornado",
    "aiohttp", "attrs", "python-dateutil", "pytz", "datasets", "accelerate", "optuna", "albumentations",
    "timm", "torchvision", "torchmetrics", "lightning", "pytorch-lightning", "gradio", "streamlit",
    "altair", "sentencepiece", "peft", "trl", "imageio", "scikit-image", "openpyxl", "xarray", "numba",
    "sqlparse", "toolz", "cloudpickle", "pydot", "graphviz", "sympy",
]
PER_PACKAGE_MAX = 40 * 2**20     # 單一套件最多收 40MB，避免少數巨大套件佔滿
TOTAL_MAX = int(os.environ.get("OWNLLM_MAX_CODE_MB", 450)) * 2**20   # 整個資料集上限（可用環境變數調整）


def license_of(dist) -> str:
    md = dist.metadata
    parts = [md.get("License-Expression") or "", (md.get("License") or "").split("\n")[0][:80]]
    parts += [c.split("::")[-1].strip() for c in (md.get_all("Classifier") or []) if c.startswith("License")]
    return " | ".join(p for p in parts if p)


def build_code_python_local():
    w = DatasetWriter("code_python_local", """
本機已安裝 Python 3.11 的原始碼（從磁碟讀取，未從網路下載）。
- 來源：Python 標準函式庫（PSF-2.0）＋ site-packages 中授權屬於允許清單（MIT/BSD/Apache/PSF/ISC 等）的套件。
- 每個套件讀取其 metadata 判斷授權，含 GPL/LGPL/MPL/專有/不明者一律排除；每筆紀錄的 license 欄位記錄該套件授權。
- 過濾：超過 300KB、非 UTF-8、疑似壓縮或資料檔、內容過短的檔案不收；內容完全相同者去重。""")
    stdlib = Path(sysconfig.get_paths()["stdlib"])
    for f in sorted(stdlib.rglob("*.py")):
        rel = f.relative_to(stdlib)
        if "site-packages" in rel.parts or "__pycache__" in rel.parts:
            continue
        s = ok_code(f.read_bytes())
        if s:
            w.add("code", "python", f"python_stdlib/{rel.as_posix()}", "PSF-2.0", text=s, tags=["python_stdlib"])
    excluded = []
    for name in dict.fromkeys(PY_PACKAGES):
        if w.stats["chars"] > TOTAL_MAX:
            excluded.append(f"{name}（已達資料集總量上限）")
            continue
        try:
            dist = metadata.distribution(name)
        except metadata.PackageNotFoundError:
            excluded.append(f"{name}（未安裝）")
            continue
        lic = license_of(dist)
        if not ALLOW.search(lic) or DENY.search(lic):
            excluded.append(f"{name}（授權：{lic or '不明'}）")
            continue
        root = Path(dist.locate_file(""))
        pkg_chars = 0
        for rel in sorted(str(x) for x in (dist.files or [])):
            if not rel.endswith(".py") or "__pycache__" in rel:
                continue
            if pkg_chars > PER_PACKAGE_MAX:
                break
            f = root / rel
            if f.is_file() and (s := ok_code(f.read_bytes())):
                if w.add("code", "python", f"{name}/{Path(rel).as_posix()}", lic.split(" | ")[0], text=s, tags=[name]):
                    pkg_chars += len(s)
    if excluded:
        w.card += "\n\n排除的套件：\n" + "\n".join(f"- {e}" for e in excluded)
    w.close()


# ---------------------------------------------------------------- 本機 npm JavaScript
def build_code_js_npm():
    w = DatasetWriter("code_js_npm", """
本機 Node.js 安裝內附的 npm 依賴套件 JavaScript 原始碼（從磁碟讀取，未從網路下載）。
- 每個套件讀取自己的 package.json 判斷授權，只收 MIT/ISC/BSD/Apache/BlueOak/0BSD 等寬鬆授權。
- npm 本體為 Artistic-2.0，保守起見不收。
- 過濾規則同 code_python_local（排除 .min.js 與壓縮檔）。""")
    node = shutil.which("node")
    if not node:
        print("找不到 Node.js，略過 code_js_npm")
        w.close()
        return
    nm = Path(node).parent / "node_modules"
    def is_pkg_dir(d: Path) -> bool:   # node_modules/<pkg> 或 node_modules/@scope/<pkg>
        return d.parent.name == "node_modules" or (d.parent.name.startswith("@") and d.parent.parent.name == "node_modules")

    pkgs = [p.parent for p in nm.rglob("package.json") if is_pkg_dir(p.parent)]
    taken = 0
    for pkg in sorted(set(pkgs)):
        try:
            meta = json.loads((pkg / "package.json").read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        lic = meta.get("license") or ""
        if isinstance(lic, dict):
            lic = lic.get("type", "")
        name = meta.get("name") or pkg.name
        if not lic or not ALLOW.search(lic) or DENY.search(lic):
            continue
        for f in sorted(pkg.rglob("*")):
            if f.suffix not in (".js", ".mjs", ".cjs") or f.name.endswith(".min.js"):
                continue
            # 不重複收錄巢狀 node_modules（它們會以自己的套件身分被處理）
            if "node_modules" in f.relative_to(pkg).parts:
                continue
            if (s := ok_code(f.read_bytes())):
                taken += w.add("code", "javascript", f"npm/{name}/{f.relative_to(pkg).as_posix()}", lic, text=s, tags=[name])
    w.close()


# ---------------------------------------------------------------- 本機 Python 文件
class _DocText(HTMLParser):
    BLOCK = {"p", "div", "li", "dt", "dd", "tr", "br", "section", "table", "ul", "ol", "dl", "blockquote"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.depth = 0          # 位於 role=main 內的 div 深度
        self.skip = 0
        self.pre = 0
        self.out: list[str] = []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if self.depth == 0:
            if tag == "div" and a.get("role") == "main":
                self.depth = 1
            return
        if tag == "div":
            self.depth += 1
        if tag == "a" and "headerlink" in (a.get("class") or ""):
            self.skip += 1
        if tag in ("script", "style"):
            self.skip += 1
        if tag == "pre":
            self.pre += 1
            self.out.append("\n```\n")
        elif tag in ("h1", "h2", "h3", "h4"):
            self.out.append("\n\n" + "#" * int(tag[1]) + " ")
        elif tag in self.BLOCK:
            self.out.append("\n")
        elif tag == "li":
            self.out.append("\n- ")

    def handle_endtag(self, tag):
        if self.depth == 0:
            return
        if tag == "div":
            self.depth -= 1
        if tag == "a" and self.skip:
            self.skip -= 1
        if tag in ("script", "style") and self.skip:
            self.skip -= 1
        if tag == "pre":
            self.pre -= 1
            self.out.append("\n```\n")
        elif tag in ("h1", "h2", "h3", "h4", "p") or tag in self.BLOCK:
            self.out.append("\n")

    def handle_data(self, data):
        if self.depth == 0 or self.skip:
            return
        self.out.append(data if self.pre else re.sub(r"\s+", " ", data))

    def text(self) -> str:
        t = "".join(self.out)
        t = re.sub(r"[ \t]+\n", "\n", t)
        t = re.sub(r"\n{3,}", "\n\n", t)
        return t.strip()


def build_docs_python_en():
    w = DatasetWriter("docs_python_en", """
本機 Python 3.11 安裝內附的官方文件（Doc/html），轉成純文字，程式範例以 ``` 標示。
- 授權：Python 文件依 PSF License Agreement 授權；文件中的範例程式另以 Zero-Clause BSD 雙授權（見 Doc/html/license.html）。
- 只擷取每頁的主要內容區（role=main），去除導覽列與 ¶ 連結。""")
    doc = Path(sysconfig.get_paths()["stdlib"]).parent / "Doc" / "html"
    if not doc.exists():
        print("找不到 Python 文件，略過 docs_python_en")
        w.close()
        return
    for f in sorted(doc.rglob("*.html")):
        rel = f.relative_to(doc).as_posix()
        if rel.startswith(("_", "genindex", "search", "py-modindex")):
            continue
        p = _DocText()
        p.feed(f.read_text(encoding="utf-8", errors="replace"))
        t = p.text()
        if len(t) < 200:
            continue
        # 很長的頁面切成多段（以二級標題為界，每段最多約 20000 字元）
        parts, cur = [], ""
        for sec in re.split(r"(?=\n## )", t):
            if cur and len(cur) + len(sec) > 20000:
                parts.append(cur)
                cur = ""
            cur += sec
        parts.append(cur)
        for i, part in enumerate(parts):
            if part.strip():
                w.add("text", "en", f"python-docs/{rel}#{i}", "PSF-2.0", text=part.strip(), tags=["python_docs"])
    w.close()


BUILDERS = {
    "zh_general_sample": build_zh_general_sample,
    "zh_general_chat": build_zh_general_chat,
    "zh_code_concepts": build_zh_code_concepts,
    "zh_code_instruct_synth": build_zh_code_instruct_synth,
    "code_python_local": build_code_python_local,
    "code_js_npm": build_code_js_npm,
    "docs_python_en": build_docs_python_en,
}


def main():
    names = sys.argv[1:] or list(BUILDERS)
    for n in names:
        if n not in BUILDERS:
            raise SystemExit(f"未知資料集 {n}，可用：{list(BUILDERS)}")
        BUILDERS[n]()


if __name__ == "__main__":
    main()
