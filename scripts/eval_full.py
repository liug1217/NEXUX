"""完整程式能力實測：Python、JavaScript（Node 實跑）、HTML（標籤與功能關鍵字檢查）、觀念題（記錄原文，人工判讀）。
python scripts/eval_full.py --ckpt runs/code_small_v1/ckpt_best.pt --out docs/eval_full_code_small_v1"""
import _bootstrap  # noqa: F401
import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from html.parser import HTMLParser
from pathlib import Path

from eval_code import TASKS as PY_TASKS, run_tests as run_py
from ownllm.checkpoint import load_for_inference
from ownllm.generate import chat_reply
from ownllm.utils import get_device

# (組別, 問題, 函式名, [(參數 JS 字面值, 預期 JSON)])
JS_TASKS = [
    ("見過", "用 JavaScript 寫一個函式 isPrime，判斷數字是不是質數", "isPrime", [("7", "true"), ("9", "false"), ("1", "false")]),
    ("見過", "請用 JavaScript 寫一個函式 sumArray，計算陣列中所有數字的總和。", "sumArray", [("[1, 2, 3]", "6"), ("[]", "0")]),
    ("見過", "JavaScript：寫一個 getEvens 函式，篩選出陣列中的偶數", "getEvens", [("[1, 2, 3, 4]", "[2,4]")]),
    ("見過", "用 JavaScript 寫一個函式 average，計算陣列的平均值", "average", [("[1, 2, 3]", "2")]),
    ("沒見過", "用 JavaScript 寫一個函式 countWords，計算一個英文句子有幾個單字（以空白分隔）", "countWords", [('"hello big world"', "3")]),
    ("沒見過", "用 JavaScript 寫一個函式 capitalize，把字串第一個字母改成大寫", "capitalize", [('"hello"', '"Hello"')]),
    ("沒見過", "用 JavaScript 寫一個函式 minOf，找出陣列中的最小值", "minOf", [("[3, 9, 2]", "2")]),
]

# (組別, 問題, 必須出現的關鍵字)
HTML_TASKS = [
    ("見過", "做一個紅色主題的計數器網頁，有加一、減一和歸零按鈕", ["button", "addEventListener"]),
    ("見過", "幫我做一個橘色的待辦清單網頁，可以新增、刪除和標記完成", ["input", "button"]),
    ("見過", "用 HTML 做一個導覽列，背景用深藍色", ["nav", "a"]),
    ("沒見過", "做一個顯示今天天氣的網頁，有城市名稱和溫度", ["溫度"]),
    ("沒見過", "寫一個網頁，上面有一張圖片和一段自我介紹", ["img"]),
    ("沒見過", "做一個猜數字遊戲網頁，輸入數字後告訴我太大還是太小", ["input", "太大"]),
]

CONCEPT = [
    "Python 的 list 和 tuple 有什麼差別？",
    "什麼是遞迴？",
    "JavaScript 的 let 和 const 有什麼不同？",
    "for 迴圈和 while 迴圈什麼時候用哪一個？",
]

VOID = {"meta", "br", "img", "input", "hr", "link", "source"}


class TagCheck(HTMLParser):
    def __init__(self):
        super().__init__()
        self.stack, self.err, self.tags = [], None, set()

    def handle_starttag(self, t, a):
        self.tags.add(t)
        if t not in VOID:
            self.stack.append(t)

    def handle_endtag(self, t):
        if not self.stack or self.stack.pop() != t:
            self.err = self.err or f"</{t}> 不成對"


def block(reply, langs):
    m = re.findall(r"```(?:" + langs + r")?\s*\n(.*?)(?:```|$)", reply, re.S)
    return max(m, key=len) if m else None


def run_js(code, fn, tests):
    node = shutil.which("node")
    if not node:
        return False, "找不到 Node"
    prog = code + "\nconst _r = [];\n"
    for arg, want in tests:
        prog += f"try {{ _r.push(JSON.stringify({fn}({arg})) === JSON.stringify({want})); }} catch (e) {{ _r.push(String(e)); }}\n"
    prog += "console.log(JSON.stringify(_r));\n"
    with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as f:
        f.write(prog)
        p = f.name
    try:
        r = subprocess.run([node, p], capture_output=True, text=True, timeout=5, encoding="utf-8", errors="replace")
        if r.returncode != 0:
            err = [x for x in r.stderr.strip().splitlines() if "Error" in x] or r.stderr.strip().splitlines() or ["執行失敗"]
            return False, err[0][:120]
        res = json.loads(r.stdout.strip().splitlines()[-1])
        ok = all(x is True for x in res)
        return ok, "全部通過" if ok else f"結果 {res}"
    except subprocess.TimeoutExpired:
        return False, "逾時"
    except Exception as e:  # noqa: BLE001
        return False, f"{type(e).__name__}: {e}"[:120]
    finally:
        Path(p).unlink(missing_ok=True)


def check_html(html, keys):
    c = TagCheck()
    try:
        c.feed(html)
    except Exception as e:  # noqa: BLE001
        return False, f"解析失敗 {e}"
    if c.err:
        return False, "標籤不成對：" + c.err
    if c.stack:
        return False, f"標籤沒關閉：{c.stack[-3:]}"
    if "</html>" not in html:
        return False, "網頁沒寫完（沒有 </html>）"
    miss = [k for k in keys if k not in c.tags and k not in html]
    return (not miss), "標籤完整、需求關鍵字都有" if not miss else f"標籤完整，但缺少需求要的 {miss}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True, help="輸出資料夾")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model, tok, cfg, st = load_for_inference(a.ckpt, get_device(a.device))

    def ask(q, n=400):
        return chat_reply(model, tok, [{"role": "user", "content": q}], max_new_tokens=n, temperature=0)

    t0 = time.time()
    score = {}
    body = []

    def rec(cat, group, q, ok, why, reply):
        score.setdefault((cat, group), [0, 0])
        score[(cat, group)][1] += 1
        score[(cat, group)][0] += int(ok)
        print(f"[{cat}][{group}][{'通過' if ok else '失敗'}] {q} → {why}", flush=True)
        body.extend([f"### {'✅' if ok else '❌'} [{cat}・{group}] {q}", f"判定：{why}", "", "模型原始回答：", "", "`````", reply, "`````", ""])

    for group, q, fn, tests in PY_TASKS:
        r = ask(q, 300)
        code = block(r, "python|py")
        ok, why = run_py(code, fn, tests) if code else (False, "回答中沒有程式碼區塊")
        rec("Python", group, q, ok, why, r)
    for group, q, fn, tests in JS_TASKS:
        r = ask(q, 300)
        code = block(r, "javascript|js")
        ok, why = run_js(code, fn, tests) if code else (False, "回答中沒有 JavaScript 程式碼區塊")
        rec("JavaScript", group, q, ok, why, r)
    for i, (group, q, keys) in enumerate(HTML_TASKS, 1):
        r = ask(q, 800)
        html = block(r, "html")
        if html:
            (out / f"html_{i}.html").write_text(html, encoding="utf-8")
            ok, why = check_html(html, keys)
            why += f"（存成 html_{i}.html）"
        else:
            ok, why = False, "回答中沒有 HTML 程式碼區塊"
        rec("HTML", group, q, ok, why, r)
    concept = []
    for q in CONCEPT:
        r = ask(q, 250)
        print(f"[觀念] {q} → {r[:60]!r}", flush=True)
        concept.extend([f"### [觀念] {q}", "", "`````", r, "`````", ""])

    tot_p = sum(v[0] for v in score.values())
    tot_n = sum(v[1] for v in score.values())
    head = [f"# 完整程式能力實測：{a.ckpt}（第 {st['step']} 步）", "",
            f"自動判定：**{tot_p}/{tot_n} 通過**，耗時 {time.time() - t0:.0f} 秒，溫度 0（每次答案固定）。", "",
            "| 類別 | 見過的題型 | 沒見過的題型 |", "|---|---|---|"]
    for cat in ("Python", "JavaScript", "HTML"):
        s = [score.get((cat, g), [0, 0]) for g in ("見過", "沒見過")]
        head.append(f"| {cat} | {s[0][0]}/{s[0][1]} | {s[1][0]}/{s[1][1]} |")
    head += ["", "「見過」是訓練資料裡有的需求（問法不同）；「沒見過」是訓練資料完全沒有的需求。",
             "Python 與 JavaScript 都是把程式拿去實際執行測試；HTML 檢查標籤是否成對、需求關鍵字是否出現。", "",
             "## 逐題結果", ""]
    (out / "報告.md").write_text("\n".join(head + body + ["## 觀念題（不自動判分）", ""] + concept), encoding="utf-8")
    print(f"總分 {tot_p}/{tot_n}；報告：{out / '報告.md'}")
    print(json.dumps({f"{k[0]}-{k[1]}": v for k, v in score.items()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
