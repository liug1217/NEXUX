"""AI 團隊成員專屬模型的領域資料（全部原創、由程式產生並驗證；科學部分另取中文維基百科理科條目，CC BY-SA 4.0）。

python scripts/gen_member_data.py            # 產生 4 個模型的資料
輸出：models/nexux-1-<模型>/datasets/raw/domain_<模型>/data-00000.jsonl
      models/nexux-1-<模型>/datasets/raw/replay_general/  （從 General 資料複製一小部分，避免微調後忘記一般能力）

模型與成員：security（資安工程師、資安顧問）、stem（科學顧問、數學顧問）、insight（研究顧問、資料分析師）、lingua（語言顧問）
"""
import _bootstrap  # noqa: F401
import json
import math
import random
import statistics
from fractions import Fraction
from pathlib import Path

from ownllm.config import PROJECT_ROOT

R = random.Random(20261129)
LIC = "原創（專案自有，程式產生並驗證）"


def chat(q, a, tags):
    return {"type": "chat", "lang": "zh-Hant", "license": LIC, "tags": tags, "messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}]}


def fmt(x):
    if isinstance(x, Fraction):
        return str(x.numerator) if x.denominator == 1 else f"{x.numerator}/{x.denominator}"
    if isinstance(x, float):
        r = round(x, 2)
        return str(int(r)) if r == int(r) else f"{r:g}"
    return str(x)


# =====================================================================
# STEM：數學（程式計算並驗算）＋科學（原創說明＋維基百科理科條目）
# =====================================================================
def math_items(n):
    out = []
    ask = ["{q}", "請算：{q}", "{q0}怎麼算？", "幫我算一下：{q}", "{q0}，請列出步驟"]
    def add(q, steps, ans, tag):
        body = "\n".join(f"{i}. {s}" for i, s in enumerate(steps, 1))
        out.append(chat(R.choice(ask).format(q=q, q0=q.rstrip("？")), f"{body}\n答：{ans}", ["數學", tag]))
    gens = []

    def g_add():
        a, b = R.randint(10, 9999), R.randint(10, 9999)
        s = a + b; assert s - b == a
        add(f"{a} 加 {b} 等於多少？", [f"直接相加：{a} + {b} = {s}", f"驗算：{s} − {b} = {a}，正確"], s, "加法")
    def g_sub():
        a, b = sorted([R.randint(10, 9999), R.randint(10, 9999)], reverse=True)
        s = a - b
        add(f"{a} 減 {b} 等於多少？", [f"{a} − {b} = {s}", f"驗算：{s} + {b} = {a}，正確"], s, "減法")
    def g_mul():
        a, b = R.randint(2, 99), R.randint(2, 99)
        s = a * b; t, o = divmod(b, 10)
        steps = [f"把 {b} 拆成 {t*10} + {o}" if t and o else f"{a} × {b}",
                 f"{a} × {t*10} = {a*t*10}，{a} × {o} = {a*o}" if t and o else f"= {s}",
                 f"相加：{a*t*10} + {a*o} = {s}" if t and o else f"驗算：{s} ÷ {b} = {a}，正確"]
        add(f"{a} 乘以 {b} 等於多少？", steps, s, "乘法")
    def g_div():
        b, q = R.randint(2, 30), R.randint(2, 300)
        a = b * q
        add(f"{a} 除以 {b} 等於多少？", [f"{a} ÷ {b} = {q}", f"驗算：{q} × {b} = {a}，正確"], q, "除法")
    def g_disc():
        p = R.choice([200, 250, 300, 450, 500, 600, 799, 800, 1000, 1200, 1500, 2000]); d = R.choice([9, 8, 85, 75, 7, 6, 5])
        rate = d / 10 if d < 10 else d / 100; name = f"{d}折"
        s = round(p * rate, 2)
        add(f"一件 {p} 元的商品打{name}，要付多少錢？", [f"{name}代表原價的 {rate:g} 倍（{int(rate*100)}%）", f"{p} × {rate:g} = {fmt(s)}", f"便宜了 {p} − {fmt(s)} = {fmt(p - s)} 元"], f"{fmt(s)} 元", "百分比")
    def g_pct():
        a = R.randint(1, 99); b = R.choice([20, 40, 50, 80, 120, 200, 250, 400, 500])
        s = a * b / 100
        add(f"{b} 的 {a}% 是多少？", [f"{a}% = {a}/100", f"{b} × {a} ÷ 100 = {fmt(s)}"], fmt(s), "百分比")
    def g_lin():
        a = R.choice([2, 3, 4, 5, 6, 7, 8, 9, -2, -3]); x = R.randint(-20, 20); b = R.randint(-30, 30); c = a * x + b
        bs = f"+ {b}" if b >= 0 else f"− {-b}"
        add(f"解方程式 {a}x {bs} = {c}", [f"兩邊同時{'減' if b >= 0 else '加'} {abs(b)}：{a}x = {c - b}", f"兩邊同除以 {a}：x = {(c - b)} ÷ {a} = {x}",
                                       f"驗算：{a} × ({x}) {bs} = {a*x+b}，等於右邊 {c}，正確"], f"x = {x}", "代數")
    def g_quad():
        r1, r2 = R.randint(-9, 9), R.randint(-9, 9)
        b, c = -(r1 + r2), r1 * r2
        def term(v, s):
            return "" if v == 0 else (f" + {v}{s}" if v > 0 else f" − {-v}{s}")
        eq = f"x²{term(b, 'x')}{term(c, '')} = 0"
        f1 = f"(x {'−' if r1 >= 0 else '+'} {abs(r1)})"; f2 = f"(x {'−' if r2 >= 0 else '+'} {abs(r2)})"
        roots = sorted({r1, r2})
        add(f"解 {eq}", [f"找兩個數，相乘等於 {c}、相加等於 {-b}：是 {r1} 和 {r2}", f"因式分解：{f1}{f2} = 0", f"所以 x = {r1} 或 x = {r2}",
                        f"驗算：把 x = {r1} 代回，{r1}² + ({b})×({r1}) + ({c}) = {r1*r1 + b*r1 + c}，正確"],
            " 或 ".join(f"x = {v}" for v in roots), "代數")
    def g_rect():
        w, h = R.randint(2, 50), R.randint(2, 50)
        add(f"長 {w} 公分、寬 {h} 公分的長方形，面積和周長是多少？", [f"面積 = 長 × 寬 = {w} × {h} = {w*h} 平方公分", f"周長 = (長 + 寬) × 2 = ({w} + {h}) × 2 = {(w+h)*2} 公分"],
            f"面積 {w*h} 平方公分，周長 {(w+h)*2} 公分", "幾何")
    def g_circle():
        r = R.randint(1, 30); A = math.pi * r * r; C = 2 * math.pi * r
        add(f"半徑 {r} 公分的圓，面積和圓周長是多少？（π 取 3.14）", [f"面積 = π × r² = 3.14 × {r}² = 3.14 × {r*r} = {fmt(3.14*r*r)} 平方公分",
                                                               f"圓周長 = 2 × π × r = 2 × 3.14 × {r} = {fmt(2*3.14*r)} 公分",
                                                               f"若用精確的 π，面積約 {A:.2f}、周長約 {C:.2f}"], f"面積約 {fmt(3.14*r*r)} 平方公分，周長約 {fmt(2*3.14*r)} 公分", "幾何")
    def g_pyth():
        m, n = R.randint(2, 9), R.randint(1, 8)
        if n >= m: m, n = n + 1, m
        k = R.randint(1, 3); a, b, c = k * (m*m - n*n), k * 2*m*n, k * (m*m + n*n)
        assert a*a + b*b == c*c
        add(f"直角三角形兩股是 {a} 和 {b}，斜邊是多少？", [f"畢氏定理：斜邊² = {a}² + {b}² = {a*a} + {b*b} = {c*c}", f"斜邊 = √{c*c} = {c}"], c, "幾何")
    def g_trig():
        ang = R.choice([0, 30, 45, 60, 90]); fn = R.choice(["sin", "cos", "tan"])
        tbl = {("sin", 0): "0", ("sin", 30): "1/2", ("sin", 45): "√2/2", ("sin", 60): "√3/2", ("sin", 90): "1",
               ("cos", 0): "1", ("cos", 30): "√3/2", ("cos", 45): "√2/2", ("cos", 60): "1/2", ("cos", 90): "0",
               ("tan", 0): "0", ("tan", 30): "√3/3", ("tan", 45): "1", ("tan", 60): "√3", ("tan", 90): "不存在（cos 90° = 0，不能當分母）"}
        v = tbl[(fn, ang)]
        num = {"sin": math.sin, "cos": math.cos, "tan": math.tan}[fn](math.radians(ang))
        steps = [f"{ang}° 是特殊角，{fn} {ang}° = {v}"] + ([f"換成小數約 {num:.4f}"] if not (fn == "tan" and ang == 90) else [])
        add(f"{fn} {ang}° 等於多少？", steps, v, "三角函數")
    def g_stats():
        xs = [R.randint(40, 100) for _ in range(R.randint(5, 9))]
        mean = statistics.mean(xs); med = statistics.median(xs)
        add(f"這組分數：{'、'.join(map(str, xs))}，平均數和中位數是多少？",
            [f"總和 = {' + '.join(map(str, xs))} = {sum(xs)}", f"平均數 = {sum(xs)} ÷ {len(xs)} = {fmt(mean)}",
             f"由小到大排列：{'、'.join(map(str, sorted(xs)))}", f"{'正中間' if len(xs) % 2 else '中間兩個數的平均'}是中位數 = {fmt(med)}"],
            f"平均數 {fmt(mean)}，中位數 {fmt(med)}", "統計")
    def g_prob():
        kind = R.choice(["dice", "coin", "two_dice"])
        if kind == "dice":
            t = R.choice(["偶數", "大於 4", "3 的倍數", "質數"]); ok = {"偶數": [2, 4, 6], "大於 4": [5, 6], "3 的倍數": [3, 6], "質數": [2, 3, 5]}[t]
            p = Fraction(len(ok), 6)
            add(f"丟一顆公正的骰子，出現{t}的機率是多少？", [f"所有可能：1～6，共 6 種", f"符合的有：{'、'.join(map(str, ok))}，共 {len(ok)} 種", f"機率 = {len(ok)}/6 = {fmt(p)}"], fmt(p), "機率")
        elif kind == "coin":
            n = R.randint(2, 5); p = Fraction(1, 2 ** n)
            add(f"連續丟 {n} 次硬幣，全部都是正面的機率是多少？", [f"每次正面的機率是 1/2，每次互不影響", f"全部正面 = (1/2)^{n} = {fmt(p)}"], fmt(p), "機率")
        else:
            s = R.randint(2, 12); ways = [(a, b) for a in range(1, 7) for b in range(1, 7) if a + b == s]; p = Fraction(len(ways), 36)
            add(f"丟兩顆骰子，點數和是 {s} 的機率是多少？", [f"兩顆骰子共有 6 × 6 = 36 種結果", f"和為 {s} 的組合：{'、'.join(f'({a},{b})' for a, b in ways)}，共 {len(ways)} 種", f"機率 = {len(ways)}/36 = {fmt(p)}"], fmt(p), "機率")
    def g_speed():
        v, t = R.randint(3, 120), R.randint(1, 8)
        add(f"以時速 {v} 公里前進 {t} 小時，會走多遠？", [f"距離 = 速度 × 時間", f"= {v} × {t} = {v*t} 公里"], f"{v*t} 公里", "應用題")
    def g_unit():
        u = R.choice([("公尺", "公分", 100), ("公里", "公尺", 1000), ("公斤", "公克", 1000), ("公升", "毫升", 1000), ("小時", "分鐘", 60)])
        x = R.randint(1, 50)
        add(f"{x} {u[0]}是幾{u[1]}？", [f"1 {u[0]} = {u[2]} {u[1]}", f"{x} × {u[2]} = {x*u[2]}"], f"{x*u[2]} {u[1]}", "單位換算")
    def g_frac():
        a, b = Fraction(R.randint(1, 9), R.randint(2, 9)), Fraction(R.randint(1, 9), R.randint(2, 9)); op = R.choice(["+", "−", "×"])
        s = a + b if op == "+" else a - b if op == "−" else a * b
        steps = ([f"通分：分母取 {a.denominator} 和 {b.denominator} 的最小公倍數 {math.lcm(a.denominator, b.denominator)}"] if op != "×" else [f"分子乘分子、分母乘分母"]) + [f"{fmt(a)} {op} {fmt(b)} = {fmt(s)}（已約分）"]
        add(f"{fmt(a)} {op} {fmt(b)} 等於多少？", steps, fmt(s), "分數")
    def g_interest():
        P = R.choice([10000, 20000, 50000, 100000]); r = R.choice([1, 1.5, 2, 2.5, 3]); y = R.randint(1, 5)
        I = P * r / 100 * y
        add(f"本金 {P} 元，年利率 {r}%，單利存 {y} 年，利息是多少？", [f"單利利息 = 本金 × 年利率 × 年數", f"= {P} × {r}% × {y} = {fmt(I)} 元", f"本利和 = {P} + {fmt(I)} = {fmt(P + I)} 元"], f"利息 {fmt(I)} 元", "應用題")
    gens = [g_add, g_sub, g_mul, g_div, g_disc, g_pct, g_lin, g_quad, g_rect, g_circle, g_pyth, g_trig, g_stats, g_prob, g_speed, g_unit, g_frac, g_interest]
    for i in range(n):
        gens[i % len(gens)]()
    return out


SCIENCE = [
    ("為什麼天空是藍色的？", "因為瑞利散射。陽光包含各種顏色的光，進入大氣時會被空氣分子散射；散射強度和波長的四次方成反比，波長短的藍光被散射得最多，所以從各個方向看天空都是藍色。日出日落時陽光穿過的大氣比較厚，藍光在途中被散射掉，剩下紅橙色光，所以天空偏紅。"),
    ("為什麼會打雷？", "雷雨雲裡的冰晶和水滴互相碰撞，讓雲的上下部分累積了大量正負電荷。電位差大到空氣無法絕緣時，就會放電形成閃電。閃電瞬間把空氣加熱到約 3 萬度，空氣急速膨脹產生震波，就是雷聲。因為光速比聲速快很多，所以總是先看到閃電、後聽到雷聲。"),
    ("為什麼冬天比較冷？", "主要原因是地球自轉軸傾斜約 23.5 度。冬天時，所在的半球偏離太陽，陽光照射角度比較斜，同樣的能量分散在較大的面積上；白天也比較短，接收到的總熱量變少。地球和太陽的距離變化不是主要原因，北半球的冬天時地球反而比較接近太陽。"),
    ("水為什麼在 100°C 沸騰？", "在一大氣壓下，水溫到 100°C 時，水的飽和蒸氣壓剛好等於外界大氣壓，液體內部也能形成氣泡，所以開始沸騰。氣壓降低時沸點也會降低，例如在高山上，水不到 100°C 就會沸騰。"),
    ("什麼是光合作用？", "光合作用是植物利用光能，把二氧化碳和水轉變成葡萄糖和氧氣的過程，主要在葉綠體中進行。總反應式可以寫成：6CO₂ + 6H₂O → C₆H₁₂O₆ + 6O₂（需要光能）。它是地球上大多數生物能量與氧氣的來源。"),
    ("牛頓第一運動定律是什麼？", "又稱慣性定律：物體在不受外力或受力平衡時，靜止的會保持靜止，運動的會保持等速直線運動。例如公車突然煞車，乘客會往前傾，就是因為身體想維持原本的運動狀態。"),
    ("牛頓第二運動定律是什麼？", "物體的加速度和所受的淨力成正比、和質量成反比，公式是 F = m × a（F：淨力，單位牛頓 N；m：質量，公斤 kg；a：加速度，m/s²）。例如 2 公斤的物體受 10 牛頓的力，加速度是 10 ÷ 2 = 5 m/s²。"),
    ("什麼是原子？", "原子是組成物質的基本單位，中心是帶正電的原子核（由質子和中子組成），外面是帶負電的電子。質子數決定它是哪一種元素，例如質子數 1 是氫、6 是碳、8 是氧。"),
    ("酸和鹼有什麼不同？", "酸在水中會釋出氫離子（H⁺），pH 小於 7，例如醋、檸檬汁；鹼在水中會產生氫氧根離子（OH⁻），pH 大於 7，例如肥皂水。pH 7 是中性，像純水。酸鹼混合會發生中和反應，產生鹽和水。"),
    ("月亮為什麼會有圓缺？", "月亮本身不發光，是反射太陽光。月亮繞地球公轉時，太陽、地球、月亮的相對位置改變，我們看到月球被照亮那一面的比例也跟著變化，於是出現新月、上弦月、滿月、下弦月，大約 29.5 天循環一次。"),
    ("為什麼會有四季？", "因為地球自轉軸傾斜約 23.5 度，地球繞太陽公轉時，南北半球輪流比較朝向太陽。朝向太陽的半球陽光較直射、白天較長，就是夏天；另一個半球則是冬天。"),
    ("地震是怎麼發生的？", "地球表面由多塊板塊組成，板塊彼此擠壓、拉張或錯動，岩層累積的應力超過岩石能承受的強度時突然破裂、錯動，釋放的能量以地震波傳出去，就是地震。台灣位在歐亞板塊和菲律賓海板塊交界，所以地震很多。"),
    ("火山為什麼會噴發？", "地底的岩漿比周圍岩石輕，會往上移動並聚集在岩漿庫。岩漿裡溶有水蒸氣、二氧化碳等氣體，壓力累積到超過上方岩層能承受的程度時，岩漿和氣體就會衝出地表，形成火山噴發。"),
    ("什麼是 DNA？", "DNA（去氧核糖核酸）是儲存遺傳資訊的分子，形狀是雙股螺旋，由四種鹼基 A、T、C、G 排列組成，A 和 T 配對、C 和 G 配對。鹼基的排列順序就像密碼，決定生物要合成哪些蛋白質。"),
    ("細胞是什麼？", "細胞是生物體構造和功能的基本單位。動物細胞有細胞膜、細胞質和細胞核；植物細胞另外有細胞壁、葉綠體和大型液泡。有些生物只有一個細胞（例如細菌），人體則由數十兆個細胞組成。"),
    ("什麼是重力？", "重力是有質量的物體之間互相吸引的力。地球對物體的吸引讓東西往下掉，地表附近的重力加速度約 9.8 m/s²。月球的重力約是地球的六分之一，所以在月球上同一個人的重量會變輕，但質量不變。"),
    ("光速是多少？", "光在真空中的速度約為每秒 299,792 公里（約 3 × 10⁸ m/s），是宇宙中資訊傳遞速度的上限。陽光從太陽到地球大約需要 8 分 20 秒。"),
    ("為什麼冰會浮在水上？", "水結冰時，水分子以氫鍵排成有空隙的六角形結構，體積變大、密度變小（冰約 0.92 g/cm³，液態水約 1 g/cm³）。密度比水小的東西會浮起來，所以冰浮在水面上。這讓湖面結冰時，底下的水仍能保持液態，魚得以過冬。"),
    ("什麼是黑洞？", "黑洞是質量極大、體積極小的天體，重力強到連光都無法逃脫。大質量恆星在生命末期核心塌縮，可能形成黑洞。我們無法直接看到黑洞，但可以透過周圍物質被吸入時發出的輻射、以及對附近恆星運動的影響來觀測。"),
    ("太陽為什麼會發光？", "太陽核心溫度約 1,500 萬度、壓力極大，氫原子核在這裡發生核融合，變成氦，過程中一小部分質量轉換成大量能量（E = mc²），以光和熱的形式向外輻射。"),
    ("什麼是溫室效應？", "大氣中的二氧化碳、甲烷、水蒸氣等溫室氣體，會吸收地表發出的紅外線再向四周輻射，讓熱量留在大氣中，使地球保持適合生物生存的溫度。人類大量排放溫室氣體會讓這個效應增強，造成全球暖化。"),
    ("聲音是怎麼傳播的？", "聲音是物體振動產生的波，需要介質（空氣、水、固體）才能傳播，真空中無法傳聲。在 20°C 的空氣中，聲速約每秒 343 公尺；在水中更快，約每秒 1,480 公尺。"),
    ("什麼是電流？", "電流是電荷的定向移動，單位是安培（A）。在電路中，電壓（伏特 V）推動電荷流動，電阻（歐姆 Ω）阻礙流動，三者關係是歐姆定律：V = I × R。例如 12 伏特接上 4 歐姆的電阻，電流是 12 ÷ 4 = 3 安培。"),
    ("為什麼鐵會生鏽？", "鐵和空氣中的氧氣、水同時接觸時，會發生氧化反應生成氧化鐵（鐵鏽）。鹽分會加速這個反應，所以海邊的鐵器特別容易生鏽。塗油漆、鍍鋅或保持乾燥都能減緩生鏽。"),
    ("潮汐是怎麼形成的？", "潮汐主要是月球（其次是太陽）的引力造成的。地球面向月球的一側海水被吸引隆起，背對月球的一側因慣性也隆起，所以大多數地方一天會有兩次漲潮、兩次退潮。太陽、月球、地球排成一直線時（新月、滿月）潮差最大，稱為大潮。"),
]
SCI_ASK = ["{q}", "請問{q}", "可以解釋一下{q}", "{q}用簡單的方式說明", "我一直不懂，{q}"]
SCI_KEYS = ["物理", "化學", "元素", "原子", "分子", "化合物", "行星", "恆星", "星系", "天文", "細胞", "基因", "蛋白質", "演化", "生物學", "地質", "板塊",
            "火山", "地震", "大氣", "氣候", "能量", "電磁", "光學", "力學", "熱力學", "量子", "相對論", "酸", "鹼", "反應", "礦物", "氣象", "海洋"]


def science_items(wiki_dir, n_wiki_chars):
    out = [chat(t.format(q=q.rstrip("？") + "？" if not t.endswith("{q}") else q), a, ["科學", "原創"]) for q, a in SCIENCE for t in SCI_ASK]
    taken = 0
    for f in sorted(Path(wiki_dir).glob("*.jsonl")):
        for line in f.read_text(encoding="utf-8").split("\n"):
            if not line.strip() or taken >= n_wiki_chars:
                continue
            r = json.loads(line)
            head = r["text"][:400]
            if sum(k in head for k in SCI_KEYS) >= 2:
                out.append({"type": "text", "lang": "zh-Hant", "license": r.get("license", "CC BY-SA 4.0"), "source": r.get("source", ""), "tags": ["科學", "維基百科"], "text": r["text"][:6000]})
                taken += min(len(r["text"]), 6000)
    return out


# =====================================================================
# Security：資安工程師（漏洞 → 修正，Python 修正版實際編譯檢查）＋資安顧問（詐騙、密碼、隱私、政策）
# =====================================================================
VULNS = [
    ("SQL 注入", "python",
     'def find_user(conn, {v}):\n    sql = "SELECT * FROM {t} WHERE name = \'" + {v} + "\'"\n    return conn.execute(sql).fetchall()',
     'def find_user(conn, {v}):\n    sql = "SELECT * FROM {t} WHERE name = ?"\n    return conn.execute(sql, ({v},)).fetchall()',
     "把使用者輸入直接接進 SQL 字串，攻擊者輸入 `' OR '1'='1` 就能改變查詢條件，讀出或刪除整張表。", "改用參數化查詢（? 佔位符），資料庫會把輸入當成資料而不是 SQL 指令。"),
    ("命令注入", "python",
     'import os\n\ndef ping(host):\n    os.system("ping -c 1 " + host)',
     'import subprocess\n\ndef ping(host):\n    if not host.replace(".", "").replace("-", "").isalnum():\n        raise ValueError("主機名稱格式不正確")\n    subprocess.run(["ping", "-c", "1", host], check=False)',
     "輸入 `8.8.8.8; rm -rf ~` 時，分號後面的指令也會被執行，等於讓攻擊者在伺服器上執行任意命令。", "不要經過 shell；用 subprocess 傳入參數清單，並先驗證輸入格式。"),
    ("路徑穿越", "python",
     'def read_file({v}):\n    with open("uploads/" + {v}, encoding="utf-8") as f:\n        return f.read()',
     'from pathlib import Path\n\nBASE = Path("uploads").resolve()\n\ndef read_file({v}):\n    p = (BASE / {v}).resolve()\n    if not p.is_relative_to(BASE):\n        raise PermissionError("不允許讀取上傳資料夾以外的檔案")\n    return p.read_text(encoding="utf-8")',
     "輸入 `../../etc/passwd` 這類路徑，就能讀到上傳資料夾以外的系統檔案。", "把路徑正規化（resolve）後，確認仍在允許的資料夾內。"),
    ("不安全的 eval", "python",
     'def parse_config({v}):\n    return eval({v})',
     'import ast\n\ndef parse_config({v}):\n    return ast.literal_eval({v})',
     "eval 會執行任何 Python 程式碼，輸入 `__import__(\"os\").system(\"...\")` 就能控制伺服器。", "只需要解析資料時，改用 ast.literal_eval（只接受字串、數字、串列、字典等字面值），或使用 json.loads。"),
    ("寫死在程式裡的金鑰", "python",
     'API_KEY = "sk-live-1234567890abcdef"\n\ndef headers():\n    return {{"Authorization": "Bearer " + API_KEY}}',
     'import os\n\ndef headers():\n    key = os.environ.get("API_KEY")\n    if not key:\n        raise RuntimeError("請設定環境變數 API_KEY")\n    return {{"Authorization": "Bearer " + key}}',
     "金鑰寫在程式碼裡，只要程式碼被上傳到 GitHub 或外流，任何人都能拿去使用。", "金鑰放在環境變數或密鑰管理服務，程式碼裡不出現實際金鑰；已外流的金鑰要立刻撤銷並重新產生。"),
    ("用 MD5 存密碼", "python",
     'import hashlib\n\ndef hash_password(pw):\n    return hashlib.md5(pw.encode()).hexdigest()',
     'import hashlib, os\n\ndef hash_password(pw):\n    salt = os.urandom(16)\n    dk = hashlib.pbkdf2_hmac("sha256", pw.encode(), salt, 600_000)\n    return salt.hex() + ":" + dk.hex()\n\ndef verify_password(pw, stored):\n    salt_hex, dk_hex = stored.split(":")\n    dk = hashlib.pbkdf2_hmac("sha256", pw.encode(), bytes.fromhex(salt_hex), 600_000)\n    return dk.hex() == dk_hex',
     "MD5 速度太快又沒有加鹽，資料庫外洩時，攻擊者可以用彩虹表或暴力破解很快還原大部分密碼。", "使用專門的密碼雜湊（PBKDF2、bcrypt、Argon2），每個密碼加上隨機鹽，並設定足夠的迭代次數。"),
    ("XSS 跨站腳本", "javascript",
     'function showComment({v}) {{\n  document.getElementById("box").innerHTML = {v};\n}}',
     'function showComment({v}) {{\n  document.getElementById("box").textContent = {v};\n}}',
     "把使用者輸入用 innerHTML 插進頁面，輸入 `<img src=x onerror=alert(document.cookie)>` 就會執行惡意腳本，偷走其他使用者的登入資訊。", "顯示純文字時用 textContent；真的需要 HTML 時，先用可信的消毒函式庫處理。"),
    ("不安全的 Cookie 設定", "python",
     'resp.set_cookie("session", token)',
     'resp.set_cookie("session", token, httponly=True, secure=True, samesite="Lax")',
     "沒有 HttpOnly 時 JavaScript 可以讀取 Cookie（遇到 XSS 會被偷走）；沒有 Secure 時可能在未加密的連線中被攔截；沒有 SameSite 容易遭受 CSRF。", "設定 HttpOnly、Secure、SameSite，並讓登入 Session 有合理的過期時間。"),
]
VAR = ["name", "username", "keyword", "user_input", "text", "q"]
TABLE = ["users", "members", "accounts", "customers"]
SE_ASK = ["這段程式有安全問題嗎？\n```{lang}\n{code}\n```", "幫我檢查這段程式碼的資安風險：\n```{lang}\n{code}\n```",
          "這樣寫安全嗎？要怎麼改？\n```{lang}\n{code}\n```", "請做安全審查並給修正版：\n```{lang}\n{code}\n```"]

SCAMS = [
    ("您的包裹因地址不完整無法配送，請於 24 小時內點擊連結補填資料並支付 30 元運費：{url}", "假冒物流的釣魚簡訊",
     ["要求點連結並付小額費用，是常見的釣魚手法", "網址不是物流公司的官方網域", "用「24 小時內」製造急迫感"]),
    ("【{bank}】您的帳戶異常已被凍結，請立即登入以下網址驗證身分：{url}", "假冒銀行的釣魚簡訊",
     ["銀行不會用簡訊連結要求你登入驗證", "以帳戶凍結製造恐慌", "網址和銀行官方網域不同"]),
    ("您好，我是{shop}客服，因為系統錯誤把您設定成分期付款，每個月會扣款，請依指示到 ATM 操作解除。", "假客服解除分期詐騙",
     ["ATM 只能轉帳，沒有「解除分期」的功能", "真正的客服不會要求你操作 ATM 或網路銀行", "這是台灣最常見的詐騙手法之一"]),
    ("老師帶你投資，保證每月獲利 20%，加入 LINE 群組 {line} 立即領取飆股！", "假投資詐騙",
     ["保證獲利、高報酬是詐騙最明顯的特徵", "合法投顧不會在通訊群組保證獲利", "常先讓你小賺，再要求投入更多錢"]),
    ("恭喜您抽中 iPhone！請先支付 199 元處理費並提供信用卡資料領獎：{url}", "假中獎詐騙",
     ["沒參加的抽獎卻「中獎」", "要求先付費、又要信用卡資料", "目的是騙取信用卡號"]),
    ("媽，我手機壞了換新號碼，先加我 LINE，我急需借 2 萬元周轉，晚點還你。", "假冒親友借錢",
     ["用「換新號碼」解釋陌生號碼", "急著借錢、要求轉帳", "請直接打原本的電話給本人確認"]),
]
URLS = ["http://post-tw-delivery.top/pay", "https://tw-bank-verify.xyz/login", "http://bit.ly/3xK9pQ", "https://gift-claim-2026.click"]
BANKS = ["國泰銀行", "台新銀行", "中國信託", "玉山銀行", "郵局"]
SHOPS = ["購物網", "網購平台", "書店網站", "3C 商城"]
SC_ASK = ["我收到這則訊息，是詐騙嗎？\n「{m}」", "這是真的嗎？「{m}」", "幫我看看這個訊息可不可信：{m}"]

PRIVACY = [
    ("怎麼設定一個安全的密碼？", "1. 長度至少 12 個字元，越長越安全。\n2. 用一句自己記得住、別人猜不到的句子組成「通行短語」，例如把一句話的每個詞連起來再加數字和符號。\n3. 每個網站用不同密碼，避免一個外洩、全部被盜。\n4. 使用密碼管理器記住所有密碼。\n5. 重要帳號一定要開啟兩步驟驗證。"),
    ("什麼是兩步驟驗證？要開嗎？", "兩步驟驗證是登入時除了密碼，還要再提供第二種證明，例如手機驗證 App 產生的一次性密碼、簡訊驗證碼或實體安全金鑰。就算密碼外洩，別人沒有你的第二道驗證也登不進去。重要帳號（Email、網路銀行、社群）都強烈建議開啟，驗證 App 或安全金鑰比簡訊更安全。"),
    ("帳號被盜了怎麼辦？", "1. 立刻用「忘記密碼」重設密碼，並登出所有裝置。\n2. 開啟兩步驟驗證。\n3. 檢查帳號的復原 Email、手機號碼有沒有被改掉。\n4. 其他使用相同密碼的網站也要一起改。\n5. 通知親友不要相信用你帳號發出的借錢或連結訊息。\n6. 有金錢損失時，撥打 165 反詐騙專線並報警。"),
    ("公共 Wi-Fi 安全嗎？", "公共 Wi-Fi 可能被他人監聽，或是攻擊者架設的假熱點。建議：只連有名稱可確認的熱點；避免在公共 Wi-Fi 登入網路銀行或輸入信用卡；確認網址是 https；必要時改用手機行動網路或 VPN；用完記得關閉自動連線。"),
    ("怎麼保護個人隱私？", "1. 社群帳號設為只有朋友可見，不公開生日、住址、電話。\n2. App 權限只給必要的（例如手電筒 App 不需要通訊錄）。\n3. 不在不明網站填寫身分證字號。\n4. 丟棄文件前先撕碎或塗黑個資。\n5. 定期檢查 Google、Facebook 等帳號的隱私設定與登入紀錄。"),
    ("公司要怎麼建立基本的資安規範？", "可以從以下幾項開始：\n1. 帳號管理：每人獨立帳號、強密碼與兩步驟驗證，離職立即停權。\n2. 最小權限：員工只拿到工作需要的權限。\n3. 更新與備份：系統定期更新，重要資料定期備份並離線保存一份。\n4. 員工教育：定期進行防釣魚演練與資安宣導。\n5. 事件應變：明訂發現異常時要通報誰、怎麼處理。\n6. 先盤點重要資產與風險，再依優先順序投入資源。"),
    ("什麼是釣魚郵件？怎麼分辨？", "釣魚郵件是假冒可信單位，騙你點連結、下載附件或輸入帳密的郵件。分辨方法：寄件者網域是否正確；內容是否製造急迫感（帳號將停用、包裹無法配送）；滑鼠移到連結上看實際網址；不預期的附件不要開；有疑慮時直接到官方網站或打官方電話確認。"),
    ("什麼是勒索軟體？", "勒索軟體會把電腦裡的檔案加密，要求付贖金才給解密金鑰。常透過釣魚郵件附件、破解軟體或未更新的系統漏洞入侵。最有效的防護是：定期備份並離線保存、系統與軟體保持更新、不開來路不明的附件。遭到感染時先拔網路線隔離，不建議付贖金，因為付了也不保證能拿回資料。"),
]


def password_eval(pw):
    common = ["123456", "password", "qwerty", "iloveyou", "admin", "abc123", "111111", "000000"]
    classes = [any(c.islower() for c in pw), any(c.isupper() for c in pw), any(c.isdigit() for c in pw), any(not c.isalnum() for c in pw)]
    issues = []
    if len(pw) < 12:
        issues.append(f"長度只有 {len(pw)} 個字元，建議至少 12 個")
    if sum(classes) < 3:
        issues.append(f"只用了 {sum(classes)} 種字元類型（小寫、大寫、數字、符號），建議混合使用")
    if any(c in pw.lower() for c in common):
        issues.append("包含常見的弱密碼片段，很容易被猜到")
    if len(set(pw)) <= len(pw) // 2:
        issues.append("重複的字元太多")
    level = "強" if not issues else "中等" if len(issues) == 1 and len(pw) >= 10 else "弱"
    return level, issues


def security_items():
    out = []
    for name, lang, bad, good, why, fix in VULNS:
        for _ in range(150):
            v, t = R.choice(VAR), R.choice(TABLE)
            b, g = bad.format(v=v, t=t), good.format(v=v, t=t)
            if lang == "python":
                compile(g, "<fix>", "exec")   # 修正版必須是合法的 Python
            a = (f"有風險：這段程式有「{name}」問題（嚴重程度：高）。\n\n**原因**：{why}\n\n**修正方式**：{fix}\n\n```{lang}\n{g}\n```\n\n"
                 f"**後續檢查**：搜尋專案裡其他類似的寫法一起修正，並加上會觸發這個問題的測試輸入，確認修正後不再發生。\n"
                 f"（以上只根據你提供的這段程式碼判斷，沒有掃描其他部分。）")
            out.append(chat(R.choice(SE_ASK).format(lang=lang, code=b), a, ["資安", "程式碼審查", name]))
    for tmpl, kind, reasons in SCAMS:
        for _ in range(40):
            m = tmpl.format(url=R.choice(URLS), bank=R.choice(BANKS), shop=R.choice(SHOPS), line="@" + "".join(R.choices("abcdefghjk23456789", k=7)))
            a = (f"這很可能是詐騙（{kind}）。\n\n判斷依據：\n" + "\n".join(f"- {r}" for r in reasons) +
                 "\n\n建議：\n1. 不要點連結、不要回撥訊息裡的電話、不要提供任何個資或驗證碼。\n2. 想確認的話，自己打開官方 App 或官網，或撥打官方客服電話查詢。\n"
                 "3. 如果已經付款或提供了資料，立刻聯絡銀行停卡，並撥打 165 反詐騙諮詢專線。")
            out.append(chat(R.choice(SC_ASK).format(m=m), a, ["資安", "防詐騙"]))
    for q, a in PRIVACY:
        for t in ["{q}", "請問{q}", "{q}給我具體建議", "想請教資安顧問：{q}"]:
            out.append(chat(t.format(q=q), a, ["資安", "隱私與防護"]))
    words = ["summer", "taipei", "love", "dragon", "monkey", "sunshine", "coffee", "nexux"]
    for _ in range(400):
        pw = R.choice([R.choice(words) + str(R.randint(1, 9999)), R.choice(words).capitalize() + R.choice("!@#$%") + str(R.randint(10, 99)),
                       "".join(R.choices("abcdefghijklmnopqrstuvwxyzABCDEFGHJKLMNPQRSTUVWXYZ23456789!@#$%&*", k=R.randint(8, 18))),
                       R.choice(["123456", "password", "qwerty123", "admin2026", "iloveyou88"])])
        level, issues = password_eval(pw)
        a = f"密碼強度：{level}。\n" + ("\n".join(f"- {x}" for x in issues) if issues else "- 長度足夠、混合多種字元，也沒有常見弱密碼片段") + \
            "\n\n建議：每個網站使用不同的密碼，搭配密碼管理器，重要帳號開啟兩步驟驗證。（請不要把真正在用的密碼貼到任何地方，包括這裡。）"
        out.append(chat(f"這個密碼安全嗎？{pw}", a, ["資安", "密碼"]))
    return out


# =====================================================================
# Insight：資料分析師（表格計算，全部由程式算出）＋研究顧問（事實／推論／假設、技術比較、研究方法）
# =====================================================================
METRICS = [("月營收（萬元）", "營收", 50, 500), ("網站造訪人數", "造訪人數", 1000, 30000), ("訂單數", "訂單數", 20, 900), ("App 下載量", "下載量", 100, 8000)]
MONTHS = ["1月", "2月", "3月", "4月", "5月", "6月", "7月", "8月", "9月", "10月", "11月", "12月"]


def data_items(n):
    out = []
    for _ in range(n):
        col, short, lo, hi = R.choice(METRICS)
        k = R.randint(4, 8); st = R.randint(0, 12 - k); ms = MONTHS[st:st + k]
        base = R.randint(lo, hi); trend = R.choice([1.08, 1.03, 1.0, 0.96])
        vals = [max(1, int(base * trend ** i * R.uniform(0.85, 1.15))) for i in range(k)]
        table = "| 月份 | " + col + " |\n|---|---|\n" + "\n".join(f"| {m} | {v} |" for m, v in zip(ms, vals))
        tot, avg = sum(vals), statistics.mean(vals)
        mx, mn = max(vals), min(vals)
        g = (vals[-1] - vals[0]) / vals[0] * 100
        mom = [(vals[i] - vals[i-1]) / vals[i-1] * 100 for i in range(1, k)]
        best = max(range(1, k), key=lambda i: mom[i-1])
        up = sum(1 for x in mom if x > 0)
        trend_txt = "整體呈上升趨勢" if g > 10 else "整體呈下降趨勢" if g < -10 else "整體大致持平"
        q = R.choice([f"幫我分析這份資料：\n{table}", f"這是我們的{short}，有什麼發現？\n{table}", f"請整理這張表的重點：\n{table}"])
        a = (f"**重點發現**\n1. {ms[0]}～{ms[-1]} 的{short}{trend_txt}：從 {vals[0]} 變成 {vals[-1]}，變化 {g:+.1f}%。\n"
             f"2. 最高是 {ms[vals.index(mx)]}（{mx}），最低是 {ms[vals.index(mn)]}（{mn}）。\n"
             f"3. 平均每月 {avg:.1f}，總計 {tot}。\n"
             f"4. {k-1} 次月增減中有 {up} 次成長；成長最多的是 {ms[best]}（較前月 {mom[best-1]:+.1f}%）。\n\n"
             f"**計算方式**\n- 總計 = {' + '.join(map(str, vals))} = {tot}\n- 平均 = {tot} ÷ {k} = {avg:.1f}\n"
             f"- 整體變化 = ({vals[-1]} − {vals[0]}) ÷ {vals[0]} × 100% = {g:+.1f}%\n\n"
             f"**資料限制**\n- 只有 {k} 個月的資料，無法判斷季節性。\n- 資料只顯示數字變化，不能說明原因；要找原因，需要搭配同期的活動、價格或外部因素資料，且相關不等於因果。\n\n"
             f"**建議**：補上去年同期資料做比較，並記錄每月的重要事件，方便解釋變化。")
        out.append(chat(q, a, ["資料分析"]))
    return out


COMPARE = [
    ("HTTP", "HTTPS", [("加密", "不加密，內容可能被攔截竊看", "使用 TLS 加密傳輸"), ("預設埠", "80", "443"), ("憑證", "不需要", "需要網站憑證"), ("適用", "已不建議用於任何網站", "所有網站都應使用")]),
    ("TCP", "UDP", [("連線", "需要先建立連線", "不需建立連線"), ("可靠性", "保證送達與順序", "不保證送達與順序"), ("速度", "較慢", "較快、延遲低"), ("常見用途", "網頁、Email、檔案傳輸", "直播、線上遊戲、視訊通話")]),
    ("SSD", "HDD", [("原理", "快閃記憶體，沒有機械零件", "磁碟片旋轉加讀寫頭"), ("速度", "快很多", "較慢"), ("每 GB 價格", "較高", "較低"), ("耐震", "較耐震", "怕摔、怕震動")]),
    ("CPU", "GPU", [("核心", "少量強大的核心", "大量較簡單的核心"), ("擅長", "複雜的邏輯與一般運算", "大量平行的運算"), ("常見用途", "作業系統、一般程式", "繪圖、遊戲、AI 訓練")]),
    ("SQL 資料庫", "NoSQL 資料庫", [("資料結構", "表格、固定欄位", "文件、鍵值、圖等彈性結構"), ("一致性", "強調交易一致性", "常以彈性與擴充性優先"), ("擴充方式", "通常垂直擴充", "容易水平擴充"), ("適用", "金流、訂單等關聯性強的資料", "大量、結構多變的資料")]),
    ("Python", "JavaScript", [("主要用途", "資料分析、AI、自動化、後端", "網頁前端互動、Node.js 後端"), ("執行環境", "Python 直譯器", "瀏覽器或 Node.js"), ("語法特色", "用縮排表示區塊", "用大括號表示區塊")]),
    ("RAM", "ROM", [("可否寫入", "可隨時讀寫", "主要用來讀取"), ("斷電後", "資料消失", "資料保留"), ("用途", "存放正在執行的程式與資料", "存放開機韌體等固定程式")]),
    ("雲端儲存", "本機儲存", [("存取", "有網路就能從各裝置存取", "只能在該裝置存取"), ("成本", "通常按月付費", "一次購買硬碟"), ("風險", "依賴服務商與網路", "硬碟損壞可能遺失資料"), ("建議", "重要資料兩者都備份", "重要資料兩者都備份")]),
]
CLAIMS = [
    ("某公司今年營收比去年成長 15%。", "事實", "這是可以用財報數字驗證的陳述。"),
    ("因為推出新廣告，所以營收成長了。", "推論", "營收成長和廣告同時發生，但可能還有其他原因（季節、價格、競爭對手），需要對照組或更多資料才能確認因果。"),
    ("如果明年繼續投放廣告，營收會再成長 15%。", "假設", "這是對未來的預測，尚未發生，需要用後續資料驗證。"),
    ("水在一大氣壓下 100°C 沸騰。", "事實", "這是經過大量實驗確認的科學事實。"),
    ("喝咖啡的人比較長壽，所以咖啡能延長壽命。", "推論", "觀察到的是相關性，可能受到收入、生活習慣等干擾因素影響，不能直接推論因果。"),
    ("這款新藥可能對失眠有效。", "假設", "還需要經過臨床試驗才能確認。"),
    ("台灣最高的山是玉山。", "事實", "可以由測量資料查證。"),
    ("使用者點擊率下降，可能是因為改版後按鈕變小。", "推論", "是一種合理解釋，但需要 A/B 測試才能確認。"),
]
METHODS = [
    ("想知道新教學方法有沒有比較好，要怎麼設計研究？", "1. 明確定義問題與指標，例如期末測驗分數。\n2. 把學生隨機分成實驗組（新方法）和對照組（舊方法），減少其他因素干擾。\n3. 兩組在開始前先做前測，確認程度相近。\n4. 控制其他變因：同樣的教材範圍、上課時數、測驗題目。\n5. 結束後比較兩組的後測分數，並用統計檢定判斷差異是否顯著。\n6. 報告時說明樣本數、研究限制，以及結果能不能推論到其他學校。"),
    ("什麼是自變項、依變項和控制變項？", "- 自變項：研究者刻意改變的因素，例如肥料的種類。\n- 依變項：要觀察、測量的結果，例如植物長高的公分數。\n- 控制變項：要保持一致、避免干擾結果的因素，例如陽光、澆水量、土壤。\n只改變一個自變項、其他條件相同，才能判斷結果的差異是不是由它造成。"),
    ("相關和因果有什麼不同？", "相關是兩個變數一起變化，例如冰淇淋銷量和溺水人數在夏天都會增加；因果是一個變數直接造成另一個變數改變。上面的例子兩者都是受「天氣熱」影響，彼此沒有因果關係。要證明因果，通常需要隨機對照實驗，或排除其他可能的解釋。"),
    ("怎麼判斷一篇網路文章可不可信？", "1. 作者與來源：是否有具名作者、專業背景，網站是否可靠。\n2. 證據：有沒有引用資料、研究或官方統計，引用能否查到原文。\n3. 時間：資料是否過時。\n4. 交叉比對：其他可信來源是否也這樣說。\n5. 語氣：過度誇張、標題聳動、只呈現單方說法的要特別小心。\n無法查證時，應該把它當作「未經證實的說法」。"),
]


def research_items():
    out = []
    for a_, b_, rows in COMPARE:
        tbl = f"| 項目 | {a_} | {b_} |\n|---|---|---|\n" + "\n".join(f"| {k} | {x} | {y} |" for k, x, y in rows)
        for q in [f"{a_} 和 {b_} 差在哪裡？", f"請比較 {a_} 與 {b_}", f"{a_} 跟 {b_} 要怎麼選？", f"幫我整理 {a_} vs {b_} 的優缺點"]:
            a = (f"**結論**：{a_} 和 {b_} 適合的情境不同，下面整理主要差異。\n\n{tbl}\n\n"
                 f"**怎麼選**：依照你最重視的條件（{rows[0][0]}、{rows[-1][0]}）決定。\n\n**說明**：以上是普遍成立的特性；具體產品或版本的數字（價格、速度）會變動，做決定前請查證最新的官方資料。")
            out.append(chat(q, a, ["研究", "技術比較"]))
    for c, kind, why in CLAIMS:
        for q in [f"「{c}」這句話是事實、推論還是假設？", f"請判斷這個說法的證據強度：{c}"]:
            out.append(chat(q, f"這是**{kind}**。\n{why}", ["研究", "證據評估"]))
    for q, a in METHODS:
        for t in ["{q}", "請問{q}", "{q}請用條列說明"]:
            out.append(chat(t.format(q=q), a, ["研究", "研究方法"]))
    return out


# =====================================================================
# Lingua：語言顧問（錯字校正由程式製造錯誤所以答案確定、語氣改寫、中英對照）
# =====================================================================
CORRECT_SENTS = [
    "他跑得很快，大家都追不上他。", "她開心地笑了起來。", "這是我最喜歡的一本書。", "我已經把作業寫完了。", "請你再說一次。", "我們明天再見。",
    "這件事情做得非常好。", "他慢慢地走回家。", "會議改在下午三點舉行。", "請在表格上填寫你的名字。", "他在圖書館讀書。", "她唱歌唱得很好聽。",
    "因為下雨，所以比賽延期了。", "我以為你已經出發了。", "這份報告寫得很仔細。", "老師耐心地回答每一個問題。", "我們一起合作完成了專案。", "他把房間整理得很乾淨。",
    "這個計畫需要再討論。", "謝謝你的幫忙。", "她做事一向很認真。", "請大家準時出席。", "我在等公車的時候看到了他。", "天氣變得越來越冷了。",
]
SWAPS = [("得", "的"), ("地", "的"), ("的", "得"), ("再", "在"), ("在", "再"), ("已", "以"), ("以", "已"), ("做", "作"), ("，", ","), ("。", ".")]
TONES = [
    ("明天的會議取消了，大家不用來。", "正式", "各位同仁您好：原訂於明日舉行的會議已取消，敬請知悉，造成不便敬請見諒。"),
    ("你的報告有很多錯，重寫。", "委婉", "謝謝你完成這份報告。裡面有幾個地方還需要調整，麻煩再修改一次，有問題隨時找我討論。"),
    ("我想請假三天，家裡有事。", "正式", "主管您好：因家中有事需要處理，想申請於本週請假三天，工作已安排同事協助，懇請核准，謝謝。"),
    ("東西壞了，快來修。", "禮貌", "您好，我們這邊的設備發生故障，想麻煩您安排時間協助維修，謝謝！"),
    ("活動延期，時間再通知。", "友善", "嗨大家！活動要稍微延期囉，新的時間確定後會第一時間通知大家，謝謝體諒！"),
]
EN = [
    ("謝謝你的幫忙。", "Thank you for your help."), ("我明天會寄報告給你。", "I will send you the report tomorrow."), ("會議改到下午三點。", "The meeting has been moved to 3 p.m."),
    ("請問洗手間在哪裡？", "Excuse me, where is the restroom?"), ("我對這個工作很有興趣。", "I am very interested in this position."), ("很抱歉回覆晚了。", "Sorry for the late reply."),
    ("這個價格包含運費嗎？", "Does this price include shipping?"), ("祝你有美好的一天。", "Have a nice day."), ("我們需要更多時間。", "We need more time."),
    ("請在週五前回覆。", "Please reply by Friday."), ("我住在台北。", "I live in Taipei."), ("你可以再說一次嗎？", "Could you say that again?"),
    ("這是我第一次來台灣。", "This is my first time in Taiwan."), ("附件是我的履歷。", "Please find my résumé attached."), ("期待你的回覆。", "I look forward to hearing from you."),
]


def lingua_items():
    out = []
    for s in CORRECT_SENTS:
        cands = [(a, b) for a, b in SWAPS if a in s]
        for a, b in cands:
            i = s.index(a); bad = s[:i] + b + s[i + 1:]
            why = {"得": "動詞後面接補語（表示程度、結果）要用「得」", "地": "形容詞修飾動詞要用「地」", "的": "名詞前面的修飾語用「的」",
                   "再": "表示「又一次、之後」要用「再」", "在": "表示地點或正在進行要用「在」", "已": "表示「已經」用「已」", "以": "「以為、所以」用「以」",
                   "做": "具體的動作、事情多用「做」", "，": "中文要用全形逗號「，」", "。": "中文句尾要用全形句號「。」"}[a]
            q = R.choice([f"幫我改錯字：{bad}", f"這句話有錯嗎？「{bad}」", f"請校正：{bad}"])
            out.append(chat(q, f"修改後：{s}\n\n修改說明：\n- 「{b}」→「{a}」：{why}。", ["語言", "校正"]))
    for src, tone, tgt in TONES:
        for q in [f"幫我把這句改得{tone}一點：{src}", f"請改寫成{tone}的語氣：「{src}」"]:
            out.append(chat(q, f"{tgt}\n\n說明：保留原本的意思，改用{tone}的用詞與句型，並補上必要的禮貌用語。", ["語言", "改寫"]))
    for zh, en in EN:
        out.append(chat(f"翻譯成英文：{zh}", f"{en}", ["語言", "翻譯"]))
        out.append(chat(f"「{en}」是什麼意思？", f"意思是：「{zh}」", ["語言", "翻譯"]))
        out.append(chat(f"{zh} 英文怎麼說？", f"{en}\n\n（這是自然、常用的說法；正式書信也可以使用。）", ["語言", "翻譯"]))
    return out


# =====================================================================
IDENTITY = {
    "security": ("NEXUX-1 Security", "資安工程師與資安顧問", "程式碼安全審查、漏洞修正、防詐騙、密碼與隱私保護"),
    "stem": ("NEXUX-1 STEM", "科學顧問與數學顧問", "數學解題與驗算、物理化學生物天文地科的原理說明"),
    "insight": ("NEXUX-1 Insight", "研究顧問與資料分析師", "資料整理與分析、技術比較、證據評估與研究方法"),
    "lingua": ("NEXUX-1 Lingua", "語言顧問", "中英文校正、改寫語氣、翻譯與寫作"),
}


def corpus_sentences(n):
    """從專案自己的一般對話（助理回覆）與維基百科取出通順的中文句子，當作「正確答案」。"""
    import re as _re
    src = PROJECT_ROOT / "models/nexux-1-general/datasets/raw"
    sents = set()
    for l in (src / "zh_general_chat/data-00000.jsonl").read_text(encoding="utf-8").split("\n"):
        if l.strip():
            for m in json.loads(l).get("messages", []):
                if m["role"] == "assistant":
                    sents.update(x for x in _re.findall(r"(?:^|(?<=[。！？\n]))[^。！？\n，]{2}[^。！？\n]{6,38}[。！？]", m["content"]) if "```" not in x)
    wl = [l for f in sorted((src / "zh_wiki").glob("*.jsonl"))[:1] for l in f.read_text(encoding="utf-8").split("\n") if l.strip()]
    for l in wl[:3000]:
        sents.update(x for x in _re.findall(r"(?<=[。\n])[^。！？\n，]{2}[^。！？\n]{8,43}。", json.loads(l)["text"]) if not _re.search(r"[A-Za-z0-9（）()「」]{6,}", x))
    sents = sorted(sents)
    R.shuffle(sents)
    return sents[:n]


def lingua_extra(n):
    import opencc
    t2s = opencc.OpenCC("t2s")
    out = []
    why = {"得": "動詞後面接補語（表示程度、結果）要用「得」", "地": "形容詞修飾動詞要用「地」", "的": "名詞前面的修飾語用「的」",
           "再": "表示「又一次、之後」要用「再」", "在": "表示地點、時間或正在進行要用「在」", "已": "表示「已經」用「已」", "以": "「以為、所以、可以」用「以」",
           "，": "中文要用全形逗號「，」", "。": "中文句尾要用全形句號「。」"}
    pairs = [("得", "的"), ("地", "的"), ("的", "得"), ("再", "在"), ("在", "再"), ("已", "以"), ("以", "已"), ("，", ","), ("。", ".")]
    for s in corpus_sentences(n):
        kind = R.random()
        cands = [(a, b) for a, b in pairs if a in s]
        if kind < 0.45 and cands:            # 錯字／標點校正：程式製造錯誤，答案就是原句
            a, b = R.choice(cands); i = s.index(a); bad = s[:i] + b + s[i + 1:]
            out.append(chat(R.choice([f"幫我改錯字：{bad}", f"這句話有錯嗎？「{bad}」", f"請校正這句：{bad}"]), f"修改後：{s}\n\n修改說明：\n- 「{b}」→「{a}」：{why[a]}。", ["語言", "校正"]))
        elif kind < 0.7:                      # 加標點：拿掉標點，答案是原句
            import re as _re
            bare = _re.sub(r"[，。、；：！？]", "", s)
            if bare != s:
                out.append(chat(f"幫我加上標點符號：{bare}", f"{s}", ["語言", "標點"]))
        elif kind < 0.9:                      # 簡體轉繁體（OpenCC），答案是原本的繁體句子
            simp = t2s.convert(s)
            if simp != s:
                out.append(chat(R.choice([f"把這句轉成繁體中文：{simp}", f"簡體轉繁體：{simp}"]), s, ["語言", "簡繁轉換"]))
        else:                                 # 正確的句子：不要亂改
            out.append(chat(f"這句話有沒有錯字？「{s}」", f"這句話沒有錯字，標點也正確，可以直接使用。", ["語言", "校正"]))
    return out


def security_extra():
    out = []
    extra_scams = [
        ("【{gov}】您有一筆交通罰單逾期未繳，請立即點擊 {url} 線上繳納，以免加重處罰。", "假冒政府機關的罰單釣魚",
         ["政府機關不會用簡訊連結要求線上繳費", "網址不是 .gov.tw 官方網域", "用加重處罰製造壓力"]),
        ("您好，這裡是電信公司，您的門號將在今天停話，請按 9 轉接專人處理。", "假冒電信公司的語音詐騙",
         ["以停話製造急迫感", "要求按鍵轉接到詐騙集團", "請掛斷後自己撥打電信公司官方客服確認"]),
        ("我是你在交友軟體認識的朋友，我在國外工作需要繳海關費才能把禮物寄給你，可以先幫我匯 5 萬元嗎？", "感情詐騙",
         ["只在網路上認識、從未見面卻談錢", "用禮物、海關費等理由要求匯款", "收到錢後會不斷找新理由要更多"]),
        ("你的 Facebook 帳號違反社群規範將被停用，請在 24 小時內到 {url} 申訴並登入。", "假冒社群平台的釣魚訊息",
         ["要求到非官方網址登入", "用帳號停用製造恐慌", "目的是騙取帳號密碼"]),
        ("兼職打字員，在家工作日領 3000，先繳 1500 元保證金就能開始接案。", "求職詐騙",
         ["工作輕鬆卻報酬過高", "要求先付保證金、訓練費", "正當工作不會要求求職者先付錢"]),
    ]
    govs = ["監理站", "交通部", "公路局"]
    for tmpl, kind, reasons in extra_scams:
        for _ in range(60):
            m = tmpl.format(url=R.choice(URLS), gov=R.choice(govs))
            a = (f"這很可能是詐騙（{kind}）。\n\n判斷依據：\n" + "\n".join(f"- {r}" for r in reasons) +
                 "\n\n建議：不要點連結、不要轉帳、不要提供驗證碼或個資；自行透過官方管道確認。已經受害請立刻撥打 165 反詐騙諮詢專線。")
            out.append(chat(R.choice(SC_ASK).format(m=m), a, ["資安", "防詐騙"]))
    for q, a in PRIVACY:
        for t in ["{q}我不太懂電腦", "可以簡單說明{q}", "{q}有哪些步驟？", "家裡長輩問我{q}"]:
            out.append(chat(t.format(q=q), a, ["資安", "隱私與防護"]))
    return out


def identity_items(key):
    name, members, skill = IDENTITY[key]
    a = f"我是 {name}，由 NEXUXAI 從零開始訓練的語言模型，給團隊裡的{members}使用，擅長{skill}。"
    return [chat(q, a, ["自我介紹"]) for q in ["你是誰？", "你是什麼模型？", "介紹一下你自己", "你擅長什麼？"] for _ in range(5)]


def write(key, recs, replay_chars):
    d = PROJECT_ROOT / f"models/nexux-1-{key}/datasets/raw"
    dom = d / f"domain_{key}"; dom.mkdir(parents=True, exist_ok=True)
    R.shuffle(recs)
    with open(dom / "data-00000.jsonl", "w", encoding="utf-8") as f:
        for i, r in enumerate(recs, 1):
            r = dict(id=f"domain_{key}-{i:06d}", source="scripts/gen_member_data.py" if "source" not in r else r["source"], **{k: v for k, v in r.items() if k != "source"})
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    # 從 General 的資料複製一小部分（對話＋維基百科），避免微調後忘記一般能力
    rep = d / "replay_general"; rep.mkdir(parents=True, exist_ok=True)
    src = PROJECT_ROOT / "models/nexux-1-general/datasets/raw"
    lines = []
    lines += [l for l in (src / "zh_general_chat/data-00000.jsonl").read_text(encoding="utf-8").split("\n") if l.strip()]
    lines += [l for l in (src / "zh_general_sample/data-00000.jsonl").read_text(encoding="utf-8").split("\n") if l.strip()]
    taken = 0
    wiki = [l for f in sorted((src / "zh_wiki").glob("*.jsonl")) for l in f.read_text(encoding="utf-8").split("\n") if l.strip()]
    R.shuffle(wiki)
    for l in wiki:
        if taken >= replay_chars:
            break
        lines.append(l); taken += len(l)
    (rep / "data-00000.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    chars = sum(len(json.dumps(r, ensure_ascii=False)) for r in recs)
    print(f"[{key}] 領域資料 {len(recs):,} 筆（約 {chars/1e6:.1f}M 字元）、replay {len(lines):,} 筆")


def main():
    wiki = PROJECT_ROOT / "models/nexux-1-general/datasets/raw/zh_wiki"
    write("stem", math_items(9000) + science_items(wiki, 6_000_000) + identity_items("stem"), 4_000_000)
    write("security", security_items() + security_extra() + identity_items("security"), 4_000_000)
    write("insight", data_items(5000) + research_items() + identity_items("insight"), 4_000_000)
    write("lingua", lingua_items() + lingua_extra(9000) + identity_items("lingua"), 4_000_000)


if __name__ == "__main__":
    main()
