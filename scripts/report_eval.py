"""測試報告用：同一批題目讓多個模型回答（溫度 0，答案固定可重現），程式題實際執行判定，存成 JSON。
python scripts/report_eval.py --out docs/report_eval.json runs/code_small_v1/ckpt_best.pt runs/mix_small_v2/ckpt_best.pt"""
import _bootstrap  # noqa: F401
import argparse
import json
import re
import sys
import time
from pathlib import Path

from eval_code import run_tests as run_py
from ownllm.checkpoint import load_for_inference
from ownllm.generate import chat_reply
from ownllm.utils import get_device

# (類別, 是否在訓練資料中出現過, 問題, 自動判定) ；判定：None=人工、("py", 函式, 測試)、("has", [關鍵字...])
P = [
    ("打招呼", "有", "你好", None),
    ("打招呼", "有", "早安", None),
    ("打招呼", "有", "晚安", None),
    ("打招呼", "沒有", "嗨，好久不見", None),
    ("自我介紹", "有", "你是誰？", None),
    ("自我介紹", "有", "你會做什麼？", None),
    ("自我介紹", "有", "你可以上網嗎？", None),
    ("自我介紹", "沒有", "你是用什麼做出來的？", None),
    ("情緒", "有", "我好累", None),
    ("情緒", "有", "我心情不好", None),
    ("情緒", "沒有", "我今天被老闆罵了", None),
    ("即時資訊", "有", "今天天氣怎樣？", ("has", ["沒辦法", "無法"])),
    ("即時資訊", "沒有", "現在美元匯率多少？", ("has", ["沒辦法", "無法", "不能"])),
    ("自然知識", "有", "為什麼天空是藍色的？", ("has", ["散射"])),
    ("自然知識", "有", "為什麼會打雷？", ("has", ["電荷"])),
    ("自然知識", "有", "太陽系有幾顆行星？", ("has", ["八"])),
    ("自然知識", "沒有", "為什麼冬天比較冷？", None),
    ("台灣", "有", "台灣最高的山是哪一座？", ("has", ["玉山"])),
    ("台灣", "有", "端午節要做什麼？", ("has", ["粽"])),
    ("台灣", "沒有", "台南有什麼好吃的？", None),
    ("地理", "有", "日本的首都是哪裡？", ("has", ["東京"])),
    ("地理", "有", "澳洲的首都是哪裡？", ("has", ["坎培拉"])),
    ("地理", "沒有", "西班牙的首都是哪裡？", ("has", ["馬德里"])),
    ("生活建議", "有", "怎麼專心讀書？", None),
    ("生活建議", "有", "地震時該怎麼做？", ("has", ["趴"])),
    ("生活建議", "沒有", "怎麼跟室友相處？", None),
    ("語文", "有", "「畫蛇添足」是什麼意思？", ("has", ["多餘"])),
    ("語文", "沒有", "「對症下藥」是什麼意思？", None),
    ("算數", "有（同類題）", "37 加 58 等於多少？", ("has", ["95"])),
    ("算數", "有（同類題）", "12 乘以 13 等於多少？", ("has", ["156"])),
    ("算數", "有（同類題）", "一件衣服 600 元打八折是多少？", ("has", ["480"])),
    ("算數", "有（同類題）", "2024 年是閏年嗎？", ("has", ["是閏年"])),
    ("單位換算", "有（同類題）", "3 公尺是幾公分？", ("has", ["300"])),
    ("創作", "沒有", "寫一首關於秋天的短詩", None),
    ("創作", "沒有", "講一個關於小狗的故事", None),
    ("Python", "有", "請用 Python 寫一個函式 is_prime，判斷一個整數是不是質數。", ("py", "is_prime", [((7,), True), ((1,), False), ((9,), False), ((2,), True)])),
    ("Python", "有", "用 Python 寫一個可以把字串反轉的函式 reverse_string", ("py", "reverse_string", [(("abc",), "cba"), (("",), "")])),
    ("Python", "有", "請用 Python 寫一個函式 factorial，計算 n 的階乘。", ("py", "factorial", [((5,), 120), ((0,), 1)])),
    ("Python", "有", "用 Python 寫一個函式 average，計算串列的平均值", ("py", "average", [(([1, 2, 3],), 2)])),
    ("Python", "沒有", "請用 Python 寫一個函式 is_even，判斷整數是不是偶數。", ("py", "is_even", [((4,), True), ((7,), False)])),
    ("Python", "沒有", "請用 Python 寫一個函式 product，計算串列中所有數字的乘積。", ("py", "product", [(([2, 3, 4],), 24)])),
    ("JavaScript", "有", "用 JavaScript 寫一個函式 isPrime，判斷數字是不是質數", ("has", ["function isPrime"])),
    ("JavaScript", "沒有", "用 JavaScript 寫一個函式 capitalize，把字串第一個字母改成大寫", ("has", ["toUpperCase"])),
    ("HTML", "有", "做一個藍色主題的計數器網頁，有加一、減一和歸零按鈕", ("has", ["<button", "</html>"])),
    ("HTML", "沒有", "做一個顯示今天天氣的網頁，有城市名稱和溫度", ("has", ["</html>", "溫度"])),
    ("SQL", "有", "資料表 students(name TEXT, class TEXT, score INTEGER)，請寫 SQL：找出分數大於 80 的學生", ("has", ["SELECT", "80"])),
    ("程式觀念", "有", "list 和 tuple 差在哪裡？", ("has", ["不可", "修改"])),
    ("程式觀念", "沒有", "什麼是遞迴？", ("has", ["自己"])),
]


CODE_CATS = {"Python", "JavaScript", "HTML", "SQL", "程式觀念"}


def suite(name):
    """general：一般聊天、知識、推理（35 題）；code：程式（13 題）；all：全部 48 題。"""
    if name == "general":
        return [x for x in P if x[0] not in CODE_CATS]
    if name == "code":
        return [x for x in P if x[0] in CODE_CATS]
    return P


def judge(reply, rule):
    if rule is None:
        return None, "人工判讀"
    if rule[0] == "has":
        miss = [k for k in rule[1] if k not in reply]
        return (not miss), ("關鍵內容都有" if not miss else f"缺少：{'、'.join(miss)}")
    m = re.findall(r"```(?:python|py)?\s*\n(.*?)(?:```|$)", reply, re.S)
    if not m:
        return False, "沒有程式碼"
    ok, why = run_py(max(m, key=len), rule[1], rule[2])
    return ok, ("實際執行測試全部通過" if ok else f"執行測試失敗：{why}")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--suite", choices=["all", "general", "code"], default="all")
    a = ap.parse_args()
    PS = suite(a.suite)
    dev = get_device("auto")
    result = {"suite": a.suite, "prompts": [dict(cat=c, seen=s, q=q) for c, s, q, _ in PS], "models": []}
    for ck in a.ckpts:
        model, tok, cfg, st = load_for_inference(ck, dev)
        rows, t0 = [], time.time()
        for c, s, q, rule in PS:
            r = chat_reply(model, tok, [{"role": "user", "content": q}], max_new_tokens=400, temperature=0)
            ok, why = judge(r, rule)
            rows.append(dict(reply=r, ok=ok, why=why))
            print(f"[{Path(ck).parent.name}] {q[:20]} → {'—' if ok is None else ('通過' if ok else '失敗')} {r[:40]!r}", flush=True)
        m = cfg.model
        result["models"].append(dict(ckpt=ck, name=Path(ck).parent.name, step=st["step"], best_val=st["best_val"],
                                     params=sum(p.numel() for p in model.parameters()), layers=m.n_layer, d=m.n_embd,
                                     ctx=m.block_size, vocab=m.vocab_size, seconds=time.time() - t0, rows=rows))
        del model
    Path(a.out).write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
