"""程式能力實測：讓模型回答程式題，擷取 ```python 區塊，在子程序中實際執行測試（逾時 5 秒）。
分兩組：「見過的題型」（訓練模板裡有的需求，但用新的問法）與「沒見過的題型」。
python scripts/eval_code.py --ckpt runs/code_small_v1/ckpt_best.pt [--out docs/eval_xxx.md]"""
import _bootstrap  # noqa: F401
import argparse
import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from ownllm.checkpoint import load_for_inference
from ownllm.generate import chat_reply
from ownllm.utils import get_device

# (組別, 問題, 函式名, 測試 [(參數, 預期)])
TASKS = [
    ("見過", "請用 Python 寫一個函式 is_prime，判斷一個整數是不是質數。", "is_prime", [((7,), True), ((1,), False), ((9,), False), ((2,), True)]),
    ("見過", "用 Python 寫一個可以把字串反轉的函式 reverse_string", "reverse_string", [(("abc",), "cba"), (("",), "")]),
    ("見過", "請用 Python 寫一個函式 factorial，計算 n 的階乘。", "factorial", [((5,), 120), ((0,), 1)]),
    ("見過", "寫一個 fibonacci 函式，產生前 n 個費氏數列", "fibonacci", [((5,), [0, 1, 1, 2, 3]), ((1,), [0])]),
    ("見過", "Python：判斷某一年是不是閏年，函式名稱 is_leap_year", "is_leap_year", [((2000,), True), ((1900,), False), ((2024,), True)]),
    ("見過", "請用 Python 寫一個函式 gcd，計算兩個整數的最大公因數。", "gcd", [((12, 18), 6), ((7, 5), 1)]),
    ("見過", "用 Python 寫一個函式 remove_duplicates，移除串列中重複的元素並保留順序", "remove_duplicates", [(([1, 2, 1, 3],), [1, 2, 3])]),
    ("見過", "請用 Python 寫一個函式 count_vowels，計算英文字串中母音的數量。", "count_vowels", [(("Hello",), 2), (("xyz",), 0)]),
    ("沒見過", "請用 Python 寫一個函式 is_even，判斷整數是不是偶數。", "is_even", [((4,), True), ((7,), False), ((0,), True)]),
    ("沒見過", "請用 Python 寫一個函式 max_min_diff，回傳串列中最大值和最小值的差。", "max_min_diff", [(([3, 9, 2],), 7), (([5],), 0)]),
    ("沒見過", "用 Python 寫一個函式 count_char，計算字元 c 在字串 s 中出現幾次，參數是 s 和 c", "count_char", [(("banana", "a"), 3), (("abc", "z"), 0)]),
    ("沒見過", "請用 Python 寫一個函式 product，計算串列中所有數字的乘積。", "product", [(([2, 3, 4],), 24), (([],), 1)]),
    ("沒見過", "請用 Python 寫一個函式 to_upper，把字串轉成大寫。", "to_upper", [(("abc",), "ABC")]),
    ("沒見過", "寫一個 Python 函式 sum_of_squares，計算 1 到 n 每個數平方的總和", "sum_of_squares", [((3,), 14), ((1,), 1)]),
]


def extract_code(reply: str) -> str | None:
    m = re.findall(r"```(?:python|py)?\s*\n(.*?)(?:```|$)", reply, re.S)
    return max(m, key=len) if m else None


def run_tests(code: str, fn: str, tests) -> tuple[bool, str]:
    prog = code + "\n\nimport json\n_res = []\n"
    for args, want in tests:
        prog += f"try:\n    _res.append({fn}(*{args!r}) == {want!r})\nexcept Exception as e:\n    _res.append(repr(e))\n"
    prog += "print(json.dumps(_res))\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(prog)
        path = f.name
    try:
        r = subprocess.run([sys.executable, "-I", path], capture_output=True, text=True, timeout=5, encoding="utf-8", errors="replace")
        if r.returncode != 0:
            return False, (r.stderr.strip().splitlines() or ["執行失敗"])[-1][:120]
        res = json.loads(r.stdout.strip().splitlines()[-1])
        ok = all(x is True for x in res)
        return ok, "全部通過" if ok else f"結果 {res}"
    except subprocess.TimeoutExpired:
        return False, "逾時"
    except Exception as e:  # noqa: BLE001
        return False, f"{type(e).__name__}: {e}"[:120]
    finally:
        Path(path).unlink(missing_ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    model, tok, cfg, st = load_for_inference(a.ckpt, get_device(a.device))
    rows, lines = [], [f"# 程式能力實測：{a.ckpt}（第 {st['step']} 步）", ""]
    t0 = time.time()
    for group, q, fn, tests in TASKS:
        reply = chat_reply(model, tok, [{"role": "user", "content": q}], max_new_tokens=300, temperature=0)
        code = extract_code(reply)
        ok, why = run_tests(code, fn, tests) if code else (False, "回答中沒有程式碼區塊")
        rows.append((group, ok))
        print(f"[{'通過' if ok else '失敗'}][{group}] {q} → {why}")
        lines += [f"## [{'通過' if ok else '失敗'}][{group}] {q}", f"測試：{why}", "", "模型回答：", "", reply, ""]
    summary = {}
    for g in ("見過", "沒見過"):
        n = sum(1 for x, _ in rows if x == g)
        p = sum(1 for x, ok in rows if x == g and ok)
        summary[g] = f"{p}/{n}"
    msg = f"結果：見過的題型 {summary['見過']}，沒見過的題型 {summary['沒見過']}（{time.time() - t0:.0f} 秒）"
    print(msg)
    lines.insert(1, msg)
    if a.out:
        Path(a.out).write_text("\n".join(lines), encoding="utf-8")
        print(f"詳細結果：{a.out}")


if __name__ == "__main__":
    main()
