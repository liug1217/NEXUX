"""產生一般（非程式）中文對話：手寫題庫交叉組合 + 程式計算的算數、單位換算、日期題（答案都由 Python 算出並驗算）。
python scripts/gen_general.py            # 只印統計與範例
被 build_datasets.py 的 zh_general_chat 呼叫。"""
import _bootstrap  # noqa: F401
import datetime as dt
import random
from fractions import Fraction

from general_bank_chat import CHAT_GROUPS, MULTI_CLOSERS, MULTI_MIDDLE, MULTI_OPENERS
from general_bank_knowledge import KNOWLEDGE as _K1
from general_bank_knowledge2 import KNOWLEDGE2, TEXTS  # noqa: F401

from general_bank_knowledge3 import KNOWLEDGE3
from general_bank_multi import DIALOGUES
from general_bank_knowledge4 import CAPITAL_A, CAPITAL_Q, CAPITALS, KNOWLEDGE4, POEM_Q, POEMS, STORIES, STORY_Q
from general_bank_knowledge5 import KNOWLEDGE5, POEMS2, STORIES2

KNOWLEDGE = _K1 + KNOWLEDGE2 + KNOWLEDGE3 + KNOWLEDGE4 + KNOWLEDGE5

WEEK = "一二三四五六日"
Q_PREFIX = ["", "", "請問", "我想問", "可以告訴我", "你知道", "問一下，", "想請教"]


def fmt(x):
    """數字格式：整數不帶小數點，其餘最多兩位小數。"""
    if isinstance(x, Fraction):
        x = float(x)
    if abs(x - round(x)) < 1e-9:
        return str(int(round(x)))
    return f"{x:.2f}".rstrip("0").rstrip(".")


def u(q, a):
    return [{"role": "user", "content": q}, {"role": "assistant", "content": a}]


# ------------------------------------------------------------------ 對話與知識
def gen_chat(rng):
    out = []
    for qs, ans in CHAT_GROUPS:
        for q in qs:
            for a in rng.sample(ans, min(len(ans), 3)):
                out.append((u(q, a), ["一般對話"]))
    return out


def gen_knowledge(rng):
    out = []
    for qs, a in KNOWLEDGE:
        qs = [qs] if isinstance(qs, str) else qs
        for q in qs:
            for p in rng.sample(Q_PREFIX, 4):
                qq = p + q if not p or p.endswith("，") else p + q
                out.append((u(qq, a), ["一般知識"]))
    return out


def gen_multi(rng, n):
    out = []
    know = [(q if isinstance(q, str) else q[0], a) for q, a in KNOWLEDGE]
    for _ in range(n):
        msgs = list(u(*rng.choice(MULTI_OPENERS)))
        used = set()
        for _ in range(rng.randint(1, 2)):
            pair = rng.choice(MULTI_MIDDLE) if rng.random() < 0.6 else rng.choice(know)
            if pair[0] in used:
                continue
            used.add(pair[0])
            msgs += u(*pair)
        if rng.random() < 0.8:
            msgs += u(*rng.choice(MULTI_CLOSERS))
        out.append((msgs, ["一般對話", "多輪"]))
    return out


def gen_creative():
    """首都表格問答、短詩、小故事（每題多種問法）。"""
    out = []
    for c, k in CAPITALS:
        for q in CAPITAL_Q:
            out.append((u(q.format(c=c), CAPITAL_A[len(c + q) % len(CAPITAL_A)].format(c=c, k=k)), ["一般知識", "地理"]))
    for t, poem in POEMS + POEMS2:
        for q in POEM_Q:
            out.append((u(q.format(t=t), poem), ["一般對話", "創作"]))
    for t, story in STORIES + STORIES2:
        for q in STORY_Q:
            out.append((u(q.format(t=t), story), ["一般對話", "創作"]))
    return out


def gen_dialogues():
    """手寫的連貫多輪對話：完整版 + 每個前綴（前 k 輪）。"""
    out = []
    for d in DIALOGUES:
        for k in range(1, len(d) + 1):
            msgs = []
            for q, a in d[:k]:
                msgs += u(q, a)
            out.append((msgs, ["一般對話", "多輪"]))
    return out


# ------------------------------------------------------------------ 算數
def gen_math(rng, n):
    out = []
    names = ["小明", "小華", "阿美", "小傑", "媽媽", "爸爸", "老師", "小芳"]
    things = [("蘋果", "顆"), ("鉛筆", "枝"), ("餅乾", "片"), ("糖果", "顆"), ("書", "本"), ("貼紙", "張")]
    for _ in range(n):
        k = rng.randrange(10)
        if k == 0:
            a, b = rng.randint(2, 999), rng.randint(2, 999)
            q = rng.choice([f"{a} 加 {b} 等於多少？", f"{a}+{b}=?", f"幫我算 {a} + {b}"])
            ans = f"{a} + {b} = {a + b}。"
            assert eval(f"{a}+{b}") == a + b
        elif k == 1:
            a, b = sorted((rng.randint(2, 999), rng.randint(2, 999)), reverse=True)
            q = rng.choice([f"{a} 減 {b} 等於多少？", f"{a}-{b}=?", f"幫我算 {a} - {b}"])
            ans = f"{a} - {b} = {a - b}。"
        elif k == 2:
            a, b = rng.randint(2, 99), rng.randint(2, 99)
            q = rng.choice([f"{a} 乘以 {b} 等於多少？", f"{a}×{b}=?", f"{a} 乘 {b} 是多少？"])
            ans = f"{a} × {b} = {a * b}。"
        elif k == 3:
            b, c = rng.randint(2, 30), rng.randint(2, 40)
            r = rng.randint(0, b - 1)
            a = b * c + r
            q = rng.choice([f"{a} 除以 {b} 等於多少？", f"{a}÷{b}=?"])
            assert a // b == c and a % b == r
            ans = f"{a} ÷ {b} = {c}。" if r == 0 else f"{a} ÷ {b} = {c} 餘 {r}，如果用小數表示大約是 {fmt(a / b)}。"
        elif k == 4:
            nm, (t, unit) = rng.choice(names), rng.choice(things)
            a, b = rng.randint(5, 50), rng.randint(1, 4)
            b = min(b * rng.randint(1, 5), a)
            q = f"{nm}有 {a} {unit}{t}，吃掉或送給別人 {b} {unit}，還剩幾{unit}？"
            ans = f"原本有 {a} {unit}，少了 {b} {unit}，所以剩下 {a} - {b} = {a - b} {unit}。"
        elif k == 5:
            price, cnt = rng.choice([10, 15, 20, 25, 30, 35, 45, 50, 60, 80]), rng.randint(2, 9)
            pay = ((price * cnt) // 100 + 1) * 100
            t = rng.choice(["飲料", "麵包", "筆記本", "便當", "雞蛋糕"])
            q = f"一個{t} {price} 元，買 {cnt} 個，付 {pay} 元，要找多少錢？"
            total = price * cnt
            ans = f"先算總價：{price} × {cnt} = {total} 元。再算找零：{pay} - {total} = {pay - total} 元。所以要找 {pay - total} 元。"
        elif k == 6:
            price = rng.choice([200, 350, 480, 500, 800, 990, 1200, 1500, 2000])
            off = rng.choice([9, 8, 7, 85, 75, 6, 5])
            rate = off / 10 if off < 10 else off / 100
            q = f"{price} 元的東西打{['', '一', '二', '三', '四', '五', '六', '七', '八', '九'][off] if off < 10 else str(off)}折，是多少錢？"
            ans = f"打 {off} 折就是乘以 {fmt(rate)}，所以 {price} × {fmt(rate)} = {fmt(price * rate)} 元。"
        elif k == 7:
            a, p = rng.choice([50, 80, 120, 200, 250, 400, 600, 1000]), rng.choice([10, 20, 25, 30, 40, 50, 75])
            q = rng.choice([f"{a} 的 {p}% 是多少？", f"{a} 乘上 {p}% 是多少？"])
            ans = f"{p}% 等於 {fmt(p / 100)}，所以 {a} × {fmt(p / 100)} = {fmt(a * p / 100)}。"
        elif k == 8:
            xs = [rng.randint(40, 100) for _ in range(rng.randint(3, 5))]
            s = sum(xs)
            q = f"{'、'.join(map(str, xs))} 的平均是多少？"
            ans = f"先加總：{' + '.join(map(str, xs))} = {s}，共有 {len(xs)} 個數，平均是 {s} ÷ {len(xs)} = {fmt(Fraction(s, len(xs)))}。"
        else:
            spd, h = rng.choice([4, 5, 40, 50, 60, 80, 90, 100]), rng.randint(2, 6)
            who = "走路" if spd < 10 else "開車"
            q = f"{who}時速 {spd} 公里，{h} 小時可以走多遠？"
            ans = f"距離 = 速度 × 時間 = {spd} × {h} = {spd * h} 公里。"
        out.append((u(q, ans), ["一般知識", "算數"]))
    return out


# ------------------------------------------------------------------ 單位換算
def gen_units(rng, n):
    out = []
    for _ in range(n):
        k = rng.randrange(7)
        if k == 0:
            v = rng.randint(1, 50)
            q, a = f"{v} 公尺是幾公分？", f"1 公尺 = 100 公分，所以 {v} 公尺 = {v * 100} 公分。"
        elif k == 1:
            v = rng.randint(1, 30) * 500
            q, a = f"{v} 公尺是幾公里？", f"1 公里 = 1000 公尺，所以 {v} 公尺 = {fmt(v / 1000)} 公里。"
        elif k == 2:
            v = rng.randint(1, 40) * 250
            q, a = f"{v} 公克是幾公斤？", f"1 公斤 = 1000 公克，所以 {v} 公克 = {fmt(v / 1000)} 公斤。"
        elif k == 3:
            v = rng.randint(2, 30) * 15
            h, m = divmod(v, 60)
            q = f"{v} 分鐘是幾小時？"
            a = f"1 小時 = 60 分鐘，{v} ÷ 60 = {h} 餘 {m}，所以是 {h} 小時 {m} 分鐘。" if m else f"1 小時 = 60 分鐘，所以 {v} 分鐘 = {h} 小時。"
            if h == 0:
                a = f"1 小時 = 60 分鐘，{v} 分鐘不到 1 小時，等於 {fmt(v / 60)} 小時。"
        elif k == 4:
            c = rng.choice([-10, 0, 10, 15, 20, 25, 30, 35, 37, 40, 100])
            f = c * 9 / 5 + 32
            q, a = f"攝氏 {c} 度是華氏幾度？", f"華氏 = 攝氏 × 9 ÷ 5 + 32，所以 {c} × 9 ÷ 5 + 32 = {fmt(f)}，也就是華氏 {fmt(f)} 度。"
        elif k == 5:
            v = rng.randint(1, 10)
            q, a = f"{v} 公升是幾毫升？", f"1 公升 = 1000 毫升，所以 {v} 公升 = {v * 1000} 毫升。"
        else:
            v = rng.randint(1, 7)
            q, a = f"{v} 天有幾個小時？", f"1 天有 24 小時，所以 {v} 天 = {v} × 24 = {v * 24} 小時。"
        out.append((u(q, a), ["一般知識", "單位換算"]))
    return out


# ------------------------------------------------------------------ 日期
def gen_dates(rng, n):
    out = []
    for _ in range(n):
        k = rng.randrange(3)
        if k == 0:
            d = dt.date(rng.randint(1990, 2035), rng.randint(1, 12), rng.randint(1, 28))
            q = f"{d.year} 年 {d.month} 月 {d.day} 日是星期幾？"
            a = f"{d.year} 年 {d.month} 月 {d.day} 日是星期{WEEK[d.weekday()]}。"
        elif k == 1:
            y = rng.randint(1890, 2100)
            leap = (y % 4 == 0 and y % 100 != 0) or y % 400 == 0
            assert leap == ((dt.date(y, 3, 1) - dt.date(y, 2, 1)).days == 29)
            why = ("能被 400 整除" if y % 400 == 0 else "能被 4 整除但不能被 100 整除") if leap else \
                  ("能被 100 整除但不能被 400 整除" if y % 100 == 0 else "不能被 4 整除")
            q = f"{y} 年是閏年嗎？"
            a = f"{y} 年{'是' if leap else '不是'}閏年，因為它{why}。閏年的 2 月有 29 天。"
        else:
            d1 = dt.date(2026, rng.randint(1, 12), rng.randint(1, 28))
            d2 = d1 + dt.timedelta(days=rng.randint(1, 120))
            q = f"從 {d1.month} 月 {d1.day} 日到 {d2.month} 月 {d2.day} 日{'（隔年）' if d2.year > d1.year else ''}隔了幾天？"
            a = f"從 {d1.month} 月 {d1.day} 日到 {d2.month} 月 {d2.day} 日一共隔了 {(d2 - d1).days} 天（不含第一天）。"
        out.append((u(q, a), ["一般知識", "日期"]))
    return out


def generate(seed=2026, n_math=1500, n_units=500, n_dates=500, n_multi=2500):
    rng = random.Random(seed)
    data = gen_chat(rng) + gen_knowledge(rng) + gen_math(rng, n_math) + gen_units(rng, n_units) + \
        gen_dates(rng, n_dates) + gen_multi(rng, n_multi) + gen_dialogues() * 3 + gen_creative()
    rng.shuffle(data)
    return data


if __name__ == "__main__":
    import collections
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    d = generate()
    c = collections.Counter(t[-1] if len(t) > 1 else t[0] for _, t in d)
    print(len(d), dict(c))
    for m, t in random.Random(1).sample(d, 8):
        print(t, " / ".join(x["content"] for x in m)[:200])
