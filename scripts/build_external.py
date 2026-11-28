"""把外部授權資料轉成標準格式：
- zh_wiki：中文維基百科（CC BY-SA 4.0），去除維基語法、轉台灣繁體（OpenCC s2twp），一條目一份文件。
- zh_govtw_open：行政院開放資料（政府資料開放授權條款-第1版），新聞稿、院會決議、記者會說明等內文。
python scripts/build_external.py zh_wiki --max-chars 45000000
python scripts/build_external.py zh_govtw_open"""
import _bootstrap  # noqa: F401
import argparse
import bz2
import glob
import html
import json
import re
import sys
import xml.etree.ElementTree as ET

import urllib.request

from ownllm.config import PROJECT_ROOT
from ownllm.dataset_io import DatasetWriter

EXT = PROJECT_ROOT / "data" / "external"
WIKI_BASE = "https://dumps.wikimedia.org/zhwiki/latest/"
WIKI_PARTS = ["zhwiki-latest-pages-articles1.xml-p1p187712.bz2", "zhwiki-latest-pages-articles2.xml-p187713p630160.bz2",
              "zhwiki-latest-pages-articles3.xml-p630161p1389648.bz2"]
GOV_IDS = [34, 40, 50, 51, 60, 74, 86, 88, 89, 132, 133, 149, 152, 153, 154, 156, 177, 178, 180, 181, 185, 189, 190,
           192, 193, 198, 199]
_CC = None


def cc(text):
    global _CC
    if _CC is None:
        import opencc
        _CC = opencc.OpenCC("s2twp")
    return _CC.convert(text)


def download(url, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "own-llm-data-builder/1.0"})
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    tmp.replace(dest)


def download_gov():
    for i in GOV_IDS:
        dest = EXT / "govtw" / f"ey_{i}.json"
        if not dest.exists():
            try:
                download(f"https://www.ey.gov.tw/NewOpenData/JSON/{i}", dest)
            except Exception as e:  # noqa: BLE001
                print(f"  政府資料 {i} 下載失敗：{e}", flush=True)
CUT_SECTIONS = re.compile(r"\n=+\s*(參考文獻|参考文献|參考資料|参考资料|外部連結|外部链接|參見|参见|注釋|注释|腳註|脚注|延伸閱讀|延伸阅读|參考|参考|相關條目|相关条目)\s*=+.*", re.S)
CONV = re.compile(r"-\{(.*?)\}-", re.S)


def pick_variant(m):
    s = m.group(1)
    if ":" not in s and "：" not in s:
        return s.split("|")[-1]
    parts = dict()
    for seg in s.split(";"):
        if ":" in seg:
            k, v = seg.split(":", 1)
            parts[k.strip()] = v.strip()
    for k in ("zh-tw", "zh-hant", "zh-hk", "zh-hans", "zh-cn", "zh"):
        if k in parts:
            return parts[k]
    return next(iter(parts.values()), "")


def clean_wiki(raw: str) -> str:
    raw = CUT_SECTIONS.sub("", raw)
    raw = re.sub(r"<ref[^>]*/>", "", raw)
    raw = re.sub(r"<ref.*?</ref>", "", raw, flags=re.S)
    raw = re.sub(r"<!--.*?-->", "", raw, flags=re.S)
    raw = CONV.sub(pick_variant, raw)
    import mwparserfromhell
    try:
        text = mwparserfromhell.parse(raw).strip_code(normalize=True, collapse=True)
    except Exception:  # noqa: BLE001
        return ""
    text = re.sub(r"<[^>]{0,80}>", "", text)
    out = []
    for line in text.split("\n"):
        line = re.sub(r"(?:^|\s)(?:\w+\|)*(?:thumb|right|left|center|upright|frameless|\d+px)\|[^\s]*", " ", line).strip()
        if "px|" in line or line.startswith(("thumb", "right|", "left|")):
            continue
        if not line or line.startswith(("{", "|", "!", "*", "#", ":", ";")) or "File:" in line or "Image:" in line:
            continue
        if re.match(r"^=+.*=+$", line):
            t = line.strip("= ").strip()
            if t:
                out.append(t)
            continue
        if len(line) < 15:
            continue
        out.append(line)
    text = cc("\n".join(out))
    text = re.sub(r"[（(]\s*[，、;；]?\s*[）)]", "", text)
    return text.strip()


def build_wiki(max_chars: int):
    w = DatasetWriter("zh_wiki", """
中文維基百科條目（https://zh.wikipedia.org），取自官方備份檔 dumps.wikimedia.org 的 zhwiki-latest-pages-articles1 分檔。
- 分檔：依序使用 articles1、2、3，達到字數上限即停止。
- 處理：只取主條目（namespace 0），略過重新導向；移除模板、參考資料、表格與維基語法；以 OpenCC s2twp 轉成台灣繁體。
- 用途：提供大量一般中文知識性文字，讓一般中文與程式碼資料各占約一半。
- 授權：CC BY-SA 4.0（維基百科內容授權；作者為維基百科貢獻者）。使用本資料訓練出的模型與衍生資料，請註明出處並遵守相同方式分享條款。""")
    total = n = 0
    for part in WIKI_PARTS:
        path = EXT / "zhwiki" / part
        if not path.exists():
            print(f"  下載 {part}", flush=True)
            download(WIKI_BASE + part, path)
        with bz2.open(path, "rb") as f:
            for _, el in ET.iterparse(f, events=("end",)):
                if not el.tag.endswith("}page"):
                    continue
                ns = el.find("{*}ns")
                title = el.find("{*}title")
                rev = el.find("{*}revision/{*}text")
                redirect = el.find("{*}redirect")
                if ns is not None and ns.text == "0" and redirect is None and rev is not None and rev.text:
                    body = clean_wiki(rev.text)
                    if len(body) >= 300:
                        t = cc(title.text or "")
                        w.add("text", "zh-Hant", f"zh.wikipedia.org/wiki/{title.text}", "CC BY-SA 4.0（維基百科貢獻者）",
                              text=f"{t}\n{body}", tags=["維基百科"])
                        total += len(body)
                        n += 1
                        if n % 2000 == 0:
                            print(f"  {n} 條、{total / 1e6:.1f}M 字", flush=True)
                el.clear()
                if total >= max_chars:
                    break
        if total >= max_chars:
            break
    w.close()


def build_gov():
    download_gov()
    w = DatasetWriter("zh_govtw_open", """
行政院開放資料（https://www.ey.gov.tw/NewOpenData/JSON/<編號>），包括行政院新聞稿、院會決議、院會後記者會說明、
各聯合服務中心新聞、消費者保護新聞與定型化契約規範等內文。
- 授權：政府資料開放授權條款-第1版（https://data.gov.tw/license），可自由利用與改作，需註明出處：行政院。""")
    for f in sorted(glob.glob(str(EXT / "govtw" / "*.json"))):
        num = re.search(r"(\d+)", f.rsplit("\\", 1)[-1].rsplit("/", 1)[-1]).group(1)
        for r in json.load(open(f, encoding="utf-8-sig")):
            title = str(r.get("標題", "")).strip()
            body = "\n".join(str(r.get(k, "")).strip() for k in ("說明", "內容") if str(r.get(k, "")).strip())
            body = re.sub(r"[ \t　]+", " ", body)
            body = re.sub(r"\n\s*\n+", "\n", body).strip()
            title, body = html.unescape(title), html.unescape(body)
            body = re.sub(r"[\w.+-]+@[\w-]+(\.[\w-]+)+", "（信箱已移除）", body)
            body = re.sub(r"(?<!\d)(\+?886[- ]?|0)\d{1,4}[- )]?\d{3,4}[- ]?\d{3,4}(?!\d)", "（電話已移除）", body)
            if len(body) < 80:
                continue
            w.add("text", "zh-Hant", f"https://www.ey.gov.tw/NewOpenData/JSON/{num}", "政府資料開放授權條款-第1版（行政院）",
                  text=(title + "\n" + body) if title else body, tags=["政府開放資料"])
    w.close()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("name", choices=["zh_wiki", "zh_govtw_open"])
    ap.add_argument("--max-chars", type=int, default=45_000_000)
    a = ap.parse_args()
    build_wiki(a.max_chars) if a.name == "zh_wiki" else build_gov()
