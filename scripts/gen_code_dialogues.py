"""生成中文「程式問答」訓練對話（原創模板 + 程式自動組合）。

- 每一題 Python 解答都會實際 exec 並跑測試，失敗就不收錄。
- JavaScript 解答用本機 Node.js 實際執行測試（沒有 Node 時跳過 JS 題）。
- HTML 題用 html.parser 檢查標籤是否成對。
輸出：data/raw/code_dialogues/synthetic.jsonl

python scripts/gen_code_dialogues.py --n 6000
"""
import _bootstrap  # noqa: F401
import argparse
import json
import random
import shutil
import subprocess
import tempfile
from html.parser import HTMLParser
from pathlib import Path

from ownllm.config import PROJECT_ROOT

OUT = PROJECT_ROOT / "data" / "raw" / "code_dialogues" / "synthetic.jsonl"

# ---------------------------------------------------------------------------
# Python 題庫：code 內 {fn} 為函式名、{a} {b} 為參數名
# tests: [(args, expected)]；ex: 範例呼叫的參數
# ---------------------------------------------------------------------------
PY = [
    dict(key="sum", desc="計算串列中所有數字的總和", fn=["list_sum", "total", "sum_numbers", "add_all"], a=["nums", "numbers", "values", "data"],
         code="def {fn}({a}):\n    total = 0\n    for x in {a}:\n        total += x\n    return total\n",
         tests=[(([1, 2, 3],), 6), (([],), 0), (([-1, 5],), 4)], ex=[([3, 5, 7],), ([10, 20, 30, 40],)],
         explain="用變數 total 從 0 開始累加，迴圈逐一把每個元素加進去，最後回傳總和。空串列會回傳 0。",
         bug=("total = 0", "total = 1", "total 的初始值應該是 0，寫成 1 會讓結果永遠多 1。")),
    dict(key="avg", desc="計算串列的平均值，空串列回傳 0", fn=["average", "mean", "avg"], a=["nums", "scores", "values"],
         code="def {fn}({a}):\n    if not {a}:\n        return 0\n    return sum({a}) / len({a})\n",
         tests=[(([1, 2, 3],), 2), (([],), 0), (([4],), 4)], ex=[([80, 90, 70],), ([1, 2, 3, 4],)],
         explain="先檢查串列是否為空，避免除以零；不是空的就用 sum() 除以 len() 得到平均值。",
         bug=("if not {a}:\n        return 0\n    ", "", "沒有處理空串列，len 為 0 時會發生 ZeroDivisionError，要先檢查。")),
    dict(key="max", desc="找出串列中的最大值（不使用內建 max）", fn=["find_max", "largest", "max_value"], a=["nums", "items", "values"],
         code="def {fn}({a}):\n    best = {a}[0]\n    for x in {a}[1:]:\n        if x > best:\n            best = x\n    return best\n",
         tests=[(([3, 9, 2],), 9), (([-5, -2],), -2), (([7],), 7)], ex=[([4, 18, 6, 11],), ([-3, -8, -1],)],
         explain="先假設第一個元素最大，再走訪其餘元素，遇到更大的就更新 best，走完後 best 就是最大值。",
         bug=("if x > best:", "if x < best:", "比較方向寫反了，x < best 會找出最小值，應該用 x > best。")),
    dict(key="min", desc="找出串列中的最小值（不使用內建 min）", fn=["find_min", "smallest", "min_value"], a=["nums", "items", "values"],
         code="def {fn}({a}):\n    best = {a}[0]\n    for x in {a}:\n        if x < best:\n            best = x\n    return best\n",
         tests=[(([3, 9, 2],), 2), (([-5, -2],), -5)], ex=[([4, 18, 6, 11],), ([0, -3, 5],)],
         explain="以第一個元素當作目前最小值，逐一比較，遇到更小的就更新，最後回傳最小值。"),
    dict(key="revstr", desc="把字串反轉", fn=["reverse_string", "reverse_text", "rev"], a=["s", "text", "word"],
         code="def {fn}({a}):\n    return {a}[::-1]\n",
         tests=[(("abc",), "cba"), (("",), ""), (("台灣",), "灣台")], ex=[("hello",), ("Python",)],
         explain="利用切片 [::-1]，步長為 -1 代表從尾巴往前取，就能得到反轉後的字串。"),
    dict(key="pal", desc="判斷字串是不是回文（忽略大小寫和非英數字元）", fn=["is_palindrome", "check_palindrome"], a=["s", "text"],
         code="def {fn}({a}):\n    cleaned = [c.lower() for c in {a} if c.isalnum()]\n    return cleaned == cleaned[::-1]\n",
         tests=[(("A man, a plan, a canal: Panama",), True), (("hello",), False), (("",), True)], ex=[("Racecar",), ("abc",)],
         explain="先只保留英文字母和數字並轉成小寫，再比較它和反轉後的結果是否相同，相同就是回文。",
         bug=("cleaned == cleaned[::-1]", "cleaned == cleaned", "應該拿 cleaned 和反轉後的 cleaned[::-1] 比較，自己跟自己比永遠是 True。")),
    dict(key="prime", desc="判斷一個整數是不是質數", fn=["is_prime", "check_prime", "prime"], a=["n", "num", "x"],
         code="def {fn}({a}):\n    if {a} < 2:\n        return False\n    i = 2\n    while i * i <= {a}:\n        if {a} % i == 0:\n            return False\n        i += 1\n    return True\n",
         tests=[((2,), True), ((1,), False), ((9,), False), ((13,), True), ((97,), True)], ex=[(17,), (21,)],
         explain="小於 2 的數不是質數。接著只需要檢查到平方根為止，如果有任何因數能整除就不是質數，否則就是質數。",
         bug=("if {a} < 2:", "if {a} < 1:", "1 不是質數，判斷條件應該是小於 2 就回傳 False。")),
    dict(key="primes", desc="列出小於等於 n 的所有質數（埃拉托斯特尼篩法）", fn=["primes_up_to", "sieve", "list_primes"], a=["n", "limit"],
         code="def {fn}({a}):\n    if {a} < 2:\n        return []\n    is_p = [True] * ({a} + 1)\n    is_p[0] = is_p[1] = False\n    for i in range(2, int({a} ** 0.5) + 1):\n        if is_p[i]:\n            for j in range(i * i, {a} + 1, i):\n                is_p[j] = False\n    return [i for i, p in enumerate(is_p) if p]\n",
         tests=[((10,), [2, 3, 5, 7]), ((1,), []), ((2,), [2])], ex=[(30,), (20,)],
         explain="先假設每個數都是質數，再從 2 開始，把每個質數的倍數標記成非質數，最後留下來的就是質數。"),
    dict(key="fib", desc="產生前 n 個費氏數列", fn=["fibonacci", "fib_list", "fib"], a=["n", "count"],
         code="def {fn}({a}):\n    result = []\n    x, y = 0, 1\n    for _ in range({a}):\n        result.append(x)\n        x, y = y, x + y\n    return result\n",
         tests=[((5,), [0, 1, 1, 2, 3]), ((0,), []), ((1,), [0])], ex=[(10,), (7,)],
         explain="用兩個變數記錄前兩項，每次把目前的值加入結果，再同時更新成下一組 (y, x + y)。",
         bug=("x, y = y, x + y", "x = y\n        y = x + y", "分開寫會讓 y 用到已經被改掉的 x，必須用同時指定 x, y = y, x + y。")),
    dict(key="fact", desc="計算 n 的階乘", fn=["factorial", "fact"], a=["n", "num"],
         code="def {fn}({a}):\n    result = 1\n    for i in range(2, {a} + 1):\n        result *= i\n    return result\n",
         tests=[((0,), 1), ((5,), 120), ((1,), 1)], ex=[(6,), (10,)],
         explain="從 1 開始，依序乘上 2 到 n，就是 n 的階乘。0! 定義為 1，所以初始值是 1。",
         bug=("range(2, {a} + 1)", "range(2, {a})", "range 不包含結尾，要寫成 range(2, n + 1) 才會乘到 n。")),
    dict(key="factrec", desc="用遞迴計算 n 的階乘", fn=["factorial", "fact_recursive"], a=["n"],
         code="def {fn}({a}):\n    if {a} <= 1:\n        return 1\n    return {a} * {fn}({a} - 1)\n",
         tests=[((0,), 1), ((5,), 120)], ex=[(4,), (8,)],
         explain="遞迴的終止條件是 n <= 1 時回傳 1；否則 n! = n × (n-1)!，函式呼叫自己來計算較小的問題。"),
    dict(key="words", desc="計算一段英文句子有幾個單字", fn=["count_words", "word_count"], a=["text", "sentence", "s"],
         code="def {fn}({a}):\n    return len({a}.split())\n",
         tests=[(("hello world",), 2), (("",), 0), (("  a  b c ",), 3)], ex=[("I love Python",), ("one two three four",)],
         explain="split() 不帶參數時會用任意空白切割並忽略多餘空白，切出來的串列長度就是單字數。"),
    dict(key="freq", desc="統計字串中每個字元出現的次數，回傳字典", fn=["char_count", "char_frequency", "count_chars"], a=["s", "text"],
         code="def {fn}({a}):\n    counts = {{}}\n    for ch in {a}:\n        counts[ch] = counts.get(ch, 0) + 1\n    return counts\n",
         tests=[(("aab",), {"a": 2, "b": 1}), (("",), {})], ex=[("banana",), ("hello",)],
         explain="建立空字典，走訪每個字元，用 dict.get(ch, 0) 取得目前次數再加 1。"),
    dict(key="fizz", desc="回傳 1 到 n 的 FizzBuzz 結果串列", fn=["fizzbuzz", "fizz_buzz"], a=["n"],
         code="def {fn}({a}):\n    out = []\n    for i in range(1, {a} + 1):\n        if i % 15 == 0:\n            out.append(\"FizzBuzz\")\n        elif i % 3 == 0:\n            out.append(\"Fizz\")\n        elif i % 5 == 0:\n            out.append(\"Buzz\")\n        else:\n            out.append(str(i))\n    return out\n",
         tests=[((5,), ["1", "2", "Fizz", "4", "Buzz"]), ((15,), ["1", "2", "Fizz", "4", "Buzz", "Fizz", "7", "8", "Fizz", "Buzz", "11", "Fizz", "13", "14", "FizzBuzz"])], ex=[(15,), (6,)],
         explain="要先檢查能否被 15 整除，再檢查 3 和 5，順序很重要，否則 15 會先被判斷成 Fizz。",
         bug=("if i % 15 == 0:\n            out.append(\"FizzBuzz\")\n        elif i % 3 == 0:\n            out.append(\"Fizz\")", "if i % 3 == 0:\n            out.append(\"Fizz\")\n        elif i % 15 == 0:\n            out.append(\"FizzBuzz\")", "檢查順序錯了，15 會先符合 i % 3 == 0 而變成 Fizz，必須先檢查 15。")),
    dict(key="c2f", desc="把攝氏溫度轉成華氏", fn=["c_to_f", "celsius_to_fahrenheit"], a=["c", "celsius"],
         code="def {fn}({a}):\n    return {a} * 9 / 5 + 32\n",
         tests=[((0,), 32), ((100,), 212), ((-40,), -40)], ex=[(25,), (37,)],
         explain="公式是 華氏 = 攝氏 × 9 / 5 + 32。"),
    dict(key="f2c", desc="把華氏溫度轉成攝氏", fn=["f_to_c", "fahrenheit_to_celsius"], a=["f", "fahrenheit"],
         code="def {fn}({a}):\n    return ({a} - 32) * 5 / 9\n",
         tests=[((32,), 0), ((212,), 100)], ex=[(98.6,), (50,)],
         explain="公式是 攝氏 = (華氏 - 32) × 5 / 9，記得先減 32 再乘，所以要加括號。",
         bug=("({a} - 32) * 5 / 9", "{a} - 32 * 5 / 9", "少了括號，乘除會先算，必須寫成 (f - 32) * 5 / 9。")),
    dict(key="bubble", desc="用氣泡排序把串列由小到大排序", fn=["bubble_sort", "sort_list"], a=["arr", "nums", "items"],
         code="def {fn}({a}):\n    {a} = list({a})\n    n = len({a})\n    for i in range(n):\n        for j in range(n - 1 - i):\n            if {a}[j] > {a}[j + 1]:\n                {a}[j], {a}[j + 1] = {a}[j + 1], {a}[j]\n    return {a}\n",
         tests=[(([3, 1, 2],), [1, 2, 3]), (([],), []), (([5, 5, 1],), [1, 5, 5])], ex=[([64, 34, 25, 12, 22],), ([9, 4, 7, 1],)],
         explain="每一輪把相鄰兩個元素比較，前面比較大就交換，這樣最大的元素會像氣泡一樣浮到最後面。先用 list() 複製一份，避免修改到原本的串列。"),
    dict(key="dedup", desc="移除串列中重複的元素並保留原本順序", fn=["remove_duplicates", "unique", "dedupe"], a=["items", "lst", "values"],
         code="def {fn}({a}):\n    seen = set()\n    result = []\n    for x in {a}:\n        if x not in seen:\n            seen.add(x)\n            result.append(x)\n    return result\n",
         tests=[(([1, 2, 1, 3, 2],), [1, 2, 3]), (([],), [])], ex=[(["a", "b", "a", "c"],), ([3, 3, 1, 3, 2],)],
         explain="用集合 seen 記錄看過的元素，查詢速度快；第一次看到的元素才加入結果，所以能保留順序。"),
    dict(key="bsearch", desc="在已排序的串列中用二分搜尋找目標值的索引，找不到回傳 -1", fn=["binary_search", "bsearch"], a=["arr", "nums"], b=["target", "x"],
         code="def {fn}({a}, {b}):\n    lo, hi = 0, len({a}) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if {a}[mid] == {b}:\n            return mid\n        if {a}[mid] < {b}:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n",
         tests=[(([1, 3, 5, 7], 5), 2), (([1, 3, 5, 7], 4), -1), (([], 1), -1), (([5], 5), 0), (([1, 3, 5, 7], 7), 3)], ex=[([2, 4, 6, 8, 10], 8), ([1, 2, 3], 7)],
         explain="每次看中間的元素：等於目標就回傳；比目標小就往右半邊找，比目標大就往左半邊找。每次範圍減半，時間複雜度是 O(log n)。",
         bug=("while lo <= hi:", "while lo < hi:", "條件要用 lo <= hi，否則當範圍只剩一個元素時就不會檢查，可能找不到答案。")),
    dict(key="gcd", desc="計算兩個整數的最大公因數", fn=["gcd", "greatest_common_divisor"], a=["a"], b=["b"],
         code="def {fn}({a}, {b}):\n    while {b}:\n        {a}, {b} = {b}, {a} % {b}\n    return abs({a})\n",
         tests=[((12, 18), 6), ((7, 5), 1), ((0, 9), 9)], ex=[(48, 36), (100, 75)],
         explain="使用輾轉相除法：不斷把 (a, b) 換成 (b, a % b)，直到 b 為 0，此時的 a 就是最大公因數。"),
    dict(key="lcm", desc="計算兩個正整數的最小公倍數", fn=["lcm", "least_common_multiple"], a=["a"], b=["b"],
         code="def {fn}({a}, {b}):\n    x, y = {a}, {b}\n    while y:\n        x, y = y, x % y\n    return {a} * {b} // x\n",
         tests=[((4, 6), 12), ((3, 5), 15)], ex=[(12, 18), (7, 3)],
         explain="先用輾轉相除法求最大公因數，再用 a × b ÷ 最大公因數 得到最小公倍數。"),
    dict(key="leap", desc="判斷某一年是不是閏年", fn=["is_leap_year", "is_leap"], a=["year", "y"],
         code="def {fn}({a}):\n    return {a} % 4 == 0 and ({a} % 100 != 0 or {a} % 400 == 0)\n",
         tests=[((2024,), True), ((1900,), False), ((2000,), True), ((2023,), False)], ex=[(2024,), (2100,)],
         explain="能被 4 整除的是閏年，但能被 100 整除的不是，除非也能被 400 整除。"),
    dict(key="vowels", desc="計算英文字串中母音（a e i o u）的數量", fn=["count_vowels", "vowel_count"], a=["s", "text"],
         code="def {fn}({a}):\n    return sum(1 for c in {a}.lower() if c in \"aeiou\")\n",
         tests=[(("Hello",), 2), (("xyz",), 0)], ex=[("Programming",), ("AEIOU",)],
         explain="先轉成小寫，再用產生器運算式逐一檢查字元是否在 \"aeiou\" 裡，用 sum 加總符合的數量。"),
    dict(key="flatten", desc="把二維串列攤平成一維", fn=["flatten", "flat"], a=["matrix", "nested", "rows"],
         code="def {fn}({a}):\n    return [x for row in {a} for x in row]\n",
         tests=[(([[1, 2], [3]],), [1, 2, 3]), (([],), [])], ex=[([[1, 2], [3, 4], [5]],), ([["a"], ["b", "c"]],)],
         explain="用雙層的串列推導式，外層走訪每一列，內層走訪列中的元素，依序放進新串列。"),
    dict(key="merge", desc="合併兩個已排序的串列，結果也要是排序好的", fn=["merge_sorted", "merge"], a=["a", "left"], b=["b", "right"],
         code="def {fn}({a}, {b}):\n    i = j = 0\n    out = []\n    while i < len({a}) and j < len({b}):\n        if {a}[i] <= {b}[j]:\n            out.append({a}[i])\n            i += 1\n        else:\n            out.append({b}[j])\n            j += 1\n    out.extend({a}[i:])\n    out.extend({b}[j:])\n    return out\n",
         tests=[(([1, 4], [2, 3]), [1, 2, 3, 4]), (([], [1]), [1])], ex=[([1, 3, 5], [2, 4, 6]), ([1, 2], [0, 9])],
         explain="用兩個指標分別指向兩個串列，每次把比較小的放進結果並移動該指標，最後把剩下的部分直接接上。"),
    dict(key="second", desc="找出串列中第二大的不重複數字，沒有就回傳 None", fn=["second_largest", "runner_up"], a=["nums", "values"],
         code="def {fn}({a}):\n    uniq = sorted(set({a}), reverse=True)\n    return uniq[1] if len(uniq) >= 2 else None\n",
         tests=[(([3, 1, 4, 4],), 3), (([5, 5],), None)], ex=[([10, 20, 20, 15],), ([7],)],
         explain="先用 set 去除重複，再由大到小排序，第二個元素就是第二大的數字；不足兩個時回傳 None。"),
    dict(key="anagram", desc="判斷兩個字串是否互為重組字（字母相同只是順序不同）", fn=["is_anagram", "anagram"], a=["s1", "a"], b=["s2", "b"],
         code="def {fn}({a}, {b}):\n    return sorted({a}.replace(\" \", \"\").lower()) == sorted({b}.replace(\" \", \"\").lower())\n",
         tests=[(("listen", "silent"), True), (("abc", "abd"), False)], ex=[("Dormitory", "dirty room"), ("hello", "world")],
         explain="去掉空白並轉小寫後，把字元排序；排序結果相同就代表使用的字母完全一樣。"),
    dict(key="digits", desc="計算一個非負整數各位數字的總和", fn=["digit_sum", "sum_digits"], a=["n", "num"],
         code="def {fn}({a}):\n    total = 0\n    while {a} > 0:\n        total += {a} % 10\n        {a} //= 10\n    return total\n",
         tests=[((123,), 6), ((0,), 0), ((9999,), 36)], ex=[(2024,), (507,)],
         explain="每次用 % 10 取出個位數加到總和，再用 // 10 去掉個位數，直到數字變成 0。",
         bug=("{a} //= 10", "{a} /= 10", "要用整數除法 //，用 / 會變成浮點數，迴圈結果會錯。")),
    dict(key="caps", desc="把句子中每個單字的第一個字母改成大寫", fn=["capitalize_words", "title_case"], a=["s", "sentence"],
         code="def {fn}({a}):\n    return \" \".join(w[:1].upper() + w[1:] for w in {a}.split(\" \"))\n",
         tests=[(("hello world",), "Hello World"), (("a",), "A")], ex=[("i love python",), ("good morning taiwan",)],
         explain="用空白切出每個單字，把第一個字元轉大寫再接上其餘部分，最後用空白接回去。"),
    dict(key="chunk", desc="把串列切成每組 size 個元素的小串列", fn=["chunk", "split_into_chunks"], a=["items", "lst"], b=["size", "n"],
         code="def {fn}({a}, {b}):\n    return [{a}[i:i + {b}] for i in range(0, len({a}), {b})]\n",
         tests=[(([1, 2, 3, 4, 5], 2), [[1, 2], [3, 4], [5]]), (([], 3), [])], ex=[([1, 2, 3, 4, 5, 6, 7], 3), (["a", "b", "c", "d"], 2)],
         explain="range 每次跳 size 格，用切片取出 [i, i + size) 這一段，最後一組不足 size 個也會保留。"),
    dict(key="transpose", desc="轉置一個矩陣（列變行）", fn=["transpose"], a=["matrix", "m"],
         code="def {fn}({a}):\n    return [list(row) for row in zip(*{a})]\n",
         tests=[(([[1, 2], [3, 4]],), [[1, 3], [2, 4]]), (([[1, 2, 3]],), [[1], [2], [3]])], ex=[([[1, 2, 3], [4, 5, 6]],), ([[1, 2], [3, 4], [5, 6]],)],
         explain="zip(*matrix) 會把每一列拆開當成參數，依序取出每一列的第 i 個元素組成新的一列，就是轉置。"),
    dict(key="evens", desc="從串列中篩選出所有偶數", fn=["filter_even", "get_evens", "evens"], a=["nums", "numbers"],
         code="def {fn}({a}):\n    return [x for x in {a} if x % 2 == 0]\n",
         tests=[(([1, 2, 3, 4],), [2, 4]), (([1, 3],), [])], ex=[([1, 2, 3, 4, 5, 6],), ([10, 15, 20],)],
         explain="用串列推導式加上條件 x % 2 == 0，只保留除以 2 餘數為 0 的數字。",
         bug=("x % 2 == 0", "x % 2 == 1", "x % 2 == 1 會篩出奇數，偶數的條件是 x % 2 == 0。")),
    dict(key="squares", desc="回傳 1 到 n 每個數的平方", fn=["squares", "square_list"], a=["n"],
         code="def {fn}({a}):\n    return [i * i for i in range(1, {a} + 1)]\n",
         tests=[((3,), [1, 4, 9]), ((0,), [])], ex=[(5,), (8,)],
         explain="range(1, n + 1) 產生 1 到 n，串列推導式把每個數平方。"),
    dict(key="bmi", desc="根據身高（公尺）和體重（公斤）計算 BMI，四捨五入到小數點後一位", fn=["bmi", "calc_bmi"], a=["height", "h"], b=["weight", "w"],
         code="def {fn}({a}, {b}):\n    return round({b} / ({a} ** 2), 1)\n",
         tests=[((1.7, 65), 22.5), ((1.6, 50), 19.5)], ex=[(1.75, 70), (1.62, 55)],
         explain="BMI = 體重 ÷ 身高的平方，再用 round(值, 1) 取到小數點後一位。"),
    dict(key="grade", desc="把 0 到 100 的分數轉成 A、B、C、D、F 等第", fn=["get_grade", "score_to_grade", "grade"], a=["score", "s"],
         code="def {fn}({a}):\n    if {a} >= 90:\n        return \"A\"\n    elif {a} >= 80:\n        return \"B\"\n    elif {a} >= 70:\n        return \"C\"\n    elif {a} >= 60:\n        return \"D\"\n    return \"F\"\n",
         tests=[((95,), "A"), ((80,), "B"), ((59,), "F"), ((60,), "D")], ex=[(88,), (72,)],
         explain="用 if / elif 由高到低判斷，第一個成立的條件就決定等第，都不成立就是 F。"),
    dict(key="longest", desc="找出句子中最長的單字", fn=["longest_word", "find_longest"], a=["sentence", "text"],
         code="def {fn}({a}):\n    words = {a}.split()\n    return max(words, key=len) if words else \"\"\n",
         tests=[(("I love programming",), "programming"), (("",), "")], ex=[("the quick brown fox",), ("Python is fun",)],
         explain="split() 切出單字，max 搭配 key=len 會以長度比較，回傳最長的單字；空字串時回傳空字串。"),
    dict(key="rotate", desc="把串列向右旋轉 k 格", fn=["rotate", "rotate_right"], a=["items", "nums"], b=["k", "steps"],
         code="def {fn}({a}, {b}):\n    if not {a}:\n        return []\n    {b} %= len({a})\n    return {a}[-{b}:] + {a}[:-{b}] if {b} else list({a})\n",
         tests=[(([1, 2, 3, 4, 5], 2), [4, 5, 1, 2, 3]), (([1, 2], 0), [1, 2]), (([1, 2, 3], 4), [3, 1, 2])], ex=[([1, 2, 3, 4, 5], 1), (["a", "b", "c"], 2)],
         explain="先用 k % 長度 處理 k 比長度大的情況，再把最後 k 個元素接到前面。"),
    dict(key="twosum", desc="找出串列中兩個數字相加等於 target 的索引", fn=["two_sum", "find_pair"], a=["nums", "arr"], b=["target"],
         code="def {fn}({a}, {b}):\n    seen = {{}}\n    for i, x in enumerate({a}):\n        need = {b} - x\n        if need in seen:\n            return [seen[need], i]\n        seen[x] = i\n    return None\n",
         tests=[(([2, 7, 11, 15], 9), [0, 1]), (([3, 2, 4], 6), [1, 2]), (([1, 2], 9), None)], ex=[([1, 5, 3, 8], 11), ([4, 4], 8)],
         explain="用字典記錄每個看過的數字和它的索引。對每個 x，檢查 target - x 是否出現過，出現過就找到答案，只需要走訪一次。"),
    dict(key="paren", desc="檢查括號字串 ()[]{} 是否正確配對", fn=["is_valid_brackets", "valid_parentheses"], a=["s"],
         code="def {fn}({a}):\n    pairs = {{\")\": \"(\", \"]\": \"[\", \"}}\": \"{{\"}}\n    stack = []\n    for ch in {a}:\n        if ch in \"([{{\":\n            stack.append(ch)\n        elif ch in pairs:\n            if not stack or stack.pop() != pairs[ch]:\n                return False\n    return not stack\n",
         tests=[(("()[]{}",), True), (("(]",), False), (("([)]",), False), (("((",), False)], ex=[("{[()]}",), ("(()",)],
         explain="用堆疊：遇到左括號就放進去，遇到右括號就取出最上面的左括號比對。最後堆疊必須是空的才算全部配對成功。"),
    dict(key="cumsum", desc="計算串列的累加和（每個位置是到目前為止的總和）", fn=["running_sum", "cumulative_sum"], a=["nums", "values"],
         code="def {fn}({a}):\n    out = []\n    total = 0\n    for x in {a}:\n        total += x\n        out.append(total)\n    return out\n",
         tests=[(([1, 2, 3],), [1, 3, 6]), (([],), [])], ex=[([3, 1, 4, 1, 5],), ([10, -2, 5],)],
         explain="用 total 記錄目前總和，每加入一個數字就把新的總和放進結果串列。"),
    dict(key="invert", desc="把字典的鍵和值對調", fn=["invert_dict", "swap_keys_values"], a=["d", "mapping"],
         code="def {fn}({a}):\n    return {{v: k for k, v in {a}.items()}}\n",
         tests=[(({"a": 1, "b": 2},), {1: "a", 2: "b"}), (({},), {})], ex=[({"蘋果": "apple", "香蕉": "banana"},), ({"x": 10, "y": 20},)],
         explain="用字典推導式走訪 items()，把每組 (k, v) 反過來變成 v: k。"),
    dict(key="table", desc="產生九九乘法表中某個數字的那一列文字", fn=["times_table", "multiplication_row"], a=["n"],
         code="def {fn}({a}):\n    return \"\\n\".join(f\"{{{a}}} x {{i}} = {{{a} * i}}\" for i in range(1, 10))\n",
         tests=[((2,), "2 x 1 = 2\n2 x 2 = 4\n2 x 3 = 6\n2 x 4 = 8\n2 x 5 = 10\n2 x 6 = 12\n2 x 7 = 14\n2 x 8 = 16\n2 x 9 = 18")], ex=[(7,), (9,)],
         explain="用 f-string 組出每一行「n x i = 結果」，再用換行字元把 1 到 9 的結果接起來。"),
]

# 物件導向 / 不易用單一呼叫測試的題目：用 check 程式碼驗證
from gen_code_extra import PY_EXTRA  # noqa: E402  NEXUX-1 擴充題庫
PY = PY + PY_EXTRA
from gen_code_extra2 import JS_EXTRA, PY_EXTRA2  # noqa: E402  NEXUX-1 增強題庫
PY = PY + PY_EXTRA2

PY_CLASS = [
    dict(key="stack", desc="實作一個堆疊（Stack）類別，有 push、pop、peek、is_empty 方法", name=["Stack", "MyStack"],
         code="class {cls}:\n    def __init__(self):\n        self._items = []\n\n    def push(self, item):\n        self._items.append(item)\n\n    def pop(self):\n        if not self._items:\n            raise IndexError(\"pop from empty stack\")\n        return self._items.pop()\n\n    def peek(self):\n        return self._items[-1] if self._items else None\n\n    def is_empty(self):\n        return not self._items\n\n    def __len__(self):\n        return len(self._items)\n",
         check="s = {cls}()\nassert s.is_empty()\ns.push(1); s.push(2)\nassert s.peek() == 2 and len(s) == 2\nassert s.pop() == 2 and s.pop() == 1 and s.is_empty()\n",
         usage="s = {cls}()\ns.push(\"a\")\ns.push(\"b\")\nprint(s.pop())   # b\nprint(s.peek())  # a\nprint(len(s))    # 1\n",
         explain="用 Python 串列存放元素，串列尾端就是堆疊頂端：append 放入、pop 取出，都是 O(1)。空的時候 pop 會丟出 IndexError。"),
    dict(key="queue", desc="用 collections.deque 實作一個佇列（Queue）類別", name=["Queue", "SimpleQueue"],
         code="from collections import deque\n\n\nclass {cls}:\n    def __init__(self):\n        self._items = deque()\n\n    def enqueue(self, item):\n        self._items.append(item)\n\n    def dequeue(self):\n        if not self._items:\n            raise IndexError(\"dequeue from empty queue\")\n        return self._items.popleft()\n\n    def is_empty(self):\n        return not self._items\n\n    def __len__(self):\n        return len(self._items)\n",
         check="q = {cls}()\nq.enqueue(1); q.enqueue(2)\nassert q.dequeue() == 1 and len(q) == 1\n",
         usage="q = {cls}()\nq.enqueue(\"第一位\")\nq.enqueue(\"第二位\")\nprint(q.dequeue())  # 第一位\nprint(len(q))       # 1\n",
         explain="佇列是先進先出。deque 從左邊取出（popleft）是 O(1)，比用串列的 pop(0) 快很多。"),
    dict(key="account", desc="寫一個銀行帳戶類別，可以存款、提款並查詢餘額，餘額不足時不能提款", name=["BankAccount", "Account"],
         code="class {cls}:\n    def __init__(self, owner, balance=0):\n        self.owner = owner\n        self.balance = balance\n\n    def deposit(self, amount):\n        if amount <= 0:\n            raise ValueError(\"存款金額必須大於 0\")\n        self.balance += amount\n        return self.balance\n\n    def withdraw(self, amount):\n        if amount > self.balance:\n            raise ValueError(\"餘額不足\")\n        self.balance -= amount\n        return self.balance\n",
         check="a = {cls}(\"小明\", 100)\nassert a.deposit(50) == 150 and a.withdraw(30) == 120\ntry:\n    a.withdraw(1000)\n    raise SystemExit(1)\nexcept ValueError:\n    pass\n",
         usage="acct = {cls}(\"小明\", 100)\nacct.deposit(50)\nacct.withdraw(30)\nprint(acct.balance)  # 120\n",
         explain="__init__ 設定帳戶持有人和初始餘額；deposit 會檢查金額必須為正；withdraw 在餘額不足時丟出 ValueError，保護資料正確性。"),
    dict(key="rect", desc="寫一個矩形類別，可以計算面積和周長", name=["Rectangle", "Rect"],
         code="class {cls}:\n    def __init__(self, width, height):\n        self.width = width\n        self.height = height\n\n    def area(self):\n        return self.width * self.height\n\n    def perimeter(self):\n        return 2 * (self.width + self.height)\n\n    def __repr__(self):\n        return f\"{cls}({{self.width}}, {{self.height}})\"\n",
         check="r = {cls}(3, 4)\nassert r.area() == 12 and r.perimeter() == 14 and repr(r) == \"{cls}(3, 4)\"\n",
         usage="r = {cls}(3, 4)\nprint(r.area())       # 12\nprint(r.perimeter())  # 14\nprint(r)              # {cls}(3, 4)\n",
         explain="把寬和高存成屬性，area 回傳寬×高，perimeter 回傳 2×(寬+高)；__repr__ 讓印出物件時更容易閱讀。"),
]

# 只示範寫法、需要檔案或系統資源的題目（語法用 compile 檢查）
PY_SNIPPETS = [
    ("讀取一個文字檔的每一行", "with open(\"data.txt\", \"r\", encoding=\"utf-8\") as f:\n    for line in f:\n        print(line.rstrip(\"\\n\"))\n",
     "用 with open 開檔，離開區塊時會自動關閉檔案；encoding=\"utf-8\" 可以正確讀取中文；逐行讀取比一次讀進全部更省記憶體。"),
    ("把一個串列寫入文字檔，每個元素一行", "items = [\"蘋果\", \"香蕉\", \"芭樂\"]\nwith open(\"output.txt\", \"w\", encoding=\"utf-8\") as f:\n    for item in items:\n        f.write(item + \"\\n\")\n",
     "模式 \"w\" 會建立或覆寫檔案，每寫一個元素就加上換行字元。"),
    ("讀取 JSON 檔案", "import json\n\nwith open(\"config.json\", \"r\", encoding=\"utf-8\") as f:\n    config = json.load(f)\nprint(config)\n",
     "json.load 會把 JSON 檔案內容轉成 Python 的字典或串列。"),
    ("把字典存成 JSON 檔案，並正確顯示中文", "import json\n\ndata = {\"name\": \"小明\", \"age\": 18}\nwith open(\"data.json\", \"w\", encoding=\"utf-8\") as f:\n    json.dump(data, f, ensure_ascii=False, indent=2)\n",
     "ensure_ascii=False 讓中文直接寫入而不是變成 \\u 編碼，indent=2 讓檔案好讀。"),
    ("讀取 CSV 檔案", "import csv\n\nwith open(\"scores.csv\", newline=\"\", encoding=\"utf-8\") as f:\n    reader = csv.DictReader(f)\n    for row in reader:\n        print(row[\"name\"], row[\"score\"])\n",
     "csv.DictReader 會用第一列當欄位名稱，每一列變成一個字典，可以用欄位名稱取值。"),
    ("列出資料夾裡所有的 .txt 檔案", "from pathlib import Path\n\nfor path in Path(\".\").glob(\"*.txt\"):\n    print(path.name)\n",
     "pathlib 的 glob 可以用萬用字元找檔案，若要包含子資料夾可以改用 rglob。"),
    ("取得現在的日期和時間並格式化", "from datetime import datetime\n\nnow = datetime.now()\nprint(now.strftime(\"%Y-%m-%d %H:%M:%S\"))\n",
     "datetime.now() 取得目前時間，strftime 依照格式字串輸出，例如 %Y 是年、%m 是月。"),
    ("產生 1 到 100 之間的隨機整數", "import random\n\nnumber = random.randint(1, 100)\nprint(number)\n",
     "random.randint(a, b) 會回傳 a 到 b 之間（包含兩端）的隨機整數。"),
    ("寫一個猜數字遊戲", "import random\n\nanswer = random.randint(1, 100)\nwhile True:\n    guess = int(input(\"請猜一個 1 到 100 的數字：\"))\n    if guess < answer:\n        print(\"再大一點\")\n    elif guess > answer:\n        print(\"再小一點\")\n    else:\n        print(\"答對了！\")\n        break\n",
     "先隨機產生答案，再用 while 迴圈不斷讓使用者猜，依照大小給提示，猜中就用 break 跳出迴圈。"),
    ("處理使用者輸入不是數字的錯誤", "while True:\n    text = input(\"請輸入一個整數：\")\n    try:\n        n = int(text)\n        break\n    except ValueError:\n        print(\"這不是整數，請再試一次\")\nprint(\"你輸入的是\", n)\n",
     "int() 轉換失敗會丟出 ValueError，用 try / except 捕捉後提示使用者重新輸入。"),
    ("計算程式執行花了多少時間", "import time\n\nstart = time.perf_counter()\ntotal = sum(range(1_000_000))\nelapsed = time.perf_counter() - start\nprint(f\"花了 {elapsed:.4f} 秒\")\n",
     "time.perf_counter() 精確度高，適合用來量測一段程式碼的執行時間。"),
    ("用 requests 抓取網頁內容", "import requests\n\nresponse = requests.get(\"https://example.com\", timeout=10)\nresponse.raise_for_status()\nprint(response.text[:200])\n",
     "requests.get 送出 HTTP 請求，timeout 避免一直等待，raise_for_status 在狀態碼錯誤時丟出例外。"),
    ("用 Flask 寫一個最簡單的網站", "from flask import Flask\n\napp = Flask(__name__)\n\n\n@app.route(\"/\")\ndef home():\n    return \"你好，Flask！\"\n\n\nif __name__ == \"__main__\":\n    app.run(debug=True)\n",
     "建立 Flask 應用程式，用 @app.route 指定網址對應的函式，執行後打開 http://127.0.0.1:5000 就能看到結果。"),
    ("用 PyTorch 建立一個簡單的神經網路", "import torch\nimport torch.nn as nn\n\n\nclass Net(nn.Module):\n    def __init__(self):\n        super().__init__()\n        self.layers = nn.Sequential(\n            nn.Linear(784, 128),\n            nn.ReLU(),\n            nn.Linear(128, 10),\n        )\n\n    def forward(self, x):\n        return self.layers(x)\n\n\nmodel = Net()\nx = torch.randn(32, 784)\nprint(model(x).shape)  # torch.Size([32, 10])\n",
     "繼承 nn.Module，在 __init__ 定義層，在 forward 定義資料怎麼流過這些層。輸入 784 維，經過隱藏層 128 維，輸出 10 個類別。"),
    ("用 dataclass 定義資料結構", "from dataclasses import dataclass\n\n\n@dataclass\nclass Student:\n    name: str\n    score: int = 0\n\n\ns = Student(\"小華\", 95)\nprint(s)  # Student(name='小華', score=95)\n",
     "@dataclass 會自動產生 __init__、__repr__ 等方法，讓定義資料類別更簡潔。"),
    ("依照字典中的某個欄位排序", "students = [\n    {\"name\": \"小明\", \"score\": 82},\n    {\"name\": \"小華\", \"score\": 95},\n    {\"name\": \"小美\", \"score\": 78},\n]\nranked = sorted(students, key=lambda s: s[\"score\"], reverse=True)\nfor s in ranked:\n    print(s[\"name\"], s[\"score\"])\n",
     "sorted 的 key 參數指定排序依據，lambda 取出 score 欄位，reverse=True 代表由高到低。"),
]

# ---------------------------------------------------------------------------
# JavaScript 題庫（用 Node 驗證）
# ---------------------------------------------------------------------------
JS = [
    dict(desc="計算陣列中所有數字的總和", fn=["sum", "sumArray", "total"], code="function {fn}(nums) {{\n  let total = 0;\n  for (const x of nums) {{\n    total += x;\n  }}\n  return total;\n}}\n",
         tests=[("[1, 2, 3]", "6"), ("[]", "0")], ex="[3, 5, 7]", explain="用 for...of 走訪陣列，把每個數字加到 total。"),
    dict(desc="把字串反轉", fn=["reverseString", "reverse"], code="function {fn}(s) {{\n  return s.split(\"\").reverse().join(\"\");\n}}\n",
         tests=[('"abc"', '"cba"')], ex='"hello"', explain="先用 split(\"\") 拆成字元陣列，reverse() 反轉後再用 join(\"\") 接回字串。"),
    dict(desc="判斷一個數字是不是質數", fn=["isPrime"], code="function {fn}(n) {{\n  if (n < 2) return false;\n  for (let i = 2; i * i <= n; i++) {{\n    if (n % i === 0) return false;\n  }}\n  return true;\n}}\n",
         tests=[("7", "true"), ("1", "false"), ("9", "false")], ex="17", explain="小於 2 不是質數；只要檢查到平方根，有因數能整除就不是質數。"),
    dict(desc="找出陣列中的最大值", fn=["findMax", "maxOf"], code="function {fn}(nums) {{\n  return Math.max(...nums);\n}}\n",
         tests=[("[3, 9, 2]", "9")], ex="[4, 18, 6]", explain="用展開運算子 ... 把陣列展開成 Math.max 的參數。"),
    dict(desc="移除陣列中重複的元素", fn=["unique", "removeDuplicates"], code="function {fn}(arr) {{\n  return [...new Set(arr)];\n}}\n",
         tests=[("[1, 2, 1, 3]", "[1,2,3]")], ex="[\"a\", \"b\", \"a\"]", explain="Set 只會保留不重複的值，再用展開運算子轉回陣列，順序會保留第一次出現的位置。"),
    dict(desc="產生前 n 個費氏數列", fn=["fibonacci", "fib"], code="function {fn}(n) {{\n  const result = [];\n  let a = 0, b = 1;\n  for (let i = 0; i < n; i++) {{\n    result.push(a);\n    [a, b] = [b, a + b];\n  }}\n  return result;\n}}\n",
         tests=[("5", "[0,1,1,2,3]")], ex="8", explain="用解構賦值 [a, b] = [b, a + b] 同時更新前兩項。"),
    dict(desc="篩選出陣列中的偶數", fn=["getEvens", "filterEven"], code="function {fn}(nums) {{\n  return nums.filter((x) => x % 2 === 0);\n}}\n",
         tests=[("[1, 2, 3, 4]", "[2,4]")], ex="[5, 6, 7, 8]", explain="filter 會保留回呼函式回傳 true 的元素。"),
    dict(desc="把陣列中每個數字乘以 2", fn=["doubleAll", "double"], code="function {fn}(nums) {{\n  return nums.map((x) => x * 2);\n}}\n",
         tests=[("[1, 2, 3]", "[2,4,6]")], ex="[10, 20]", explain="map 會對每個元素執行函式，回傳一個新陣列，不會修改原陣列。"),
    dict(desc="統計字串中每個字元出現的次數", fn=["countChars", "charFrequency"], code="function {fn}(s) {{\n  const counts = {{}};\n  for (const ch of s) {{\n    counts[ch] = (counts[ch] || 0) + 1;\n  }}\n  return counts;\n}}\n",
         tests=[('"aab"', '{"a":2,"b":1}')], ex='"banana"', explain="用物件當作計數表，(counts[ch] || 0) 讓第一次出現的字元從 0 開始計算。"),
    dict(desc="判斷字串是不是回文", fn=["isPalindrome"], code="function {fn}(s) {{\n  const cleaned = s.toLowerCase().replace(/[^a-z0-9]/g, \"\");\n  return cleaned === cleaned.split(\"\").reverse().join(\"\");\n}}\n",
         tests=[('"Racecar"', "true"), ('"hello"', "false")], ex='"A man, a plan, a canal: Panama"', explain="先轉小寫並用正規表示式移除非英數字元，再和反轉後的字串比較。"),
    dict(desc="把陣列由小到大排序（數字）", fn=["sortNumbers"], code="function {fn}(nums) {{\n  return [...nums].sort((a, b) => a - b);\n}}\n",
         tests=[("[10, 2, 33, 4]", "[2,4,10,33]")], ex="[5, 1, 25, 3]", explain="sort 預設會用字串比較，數字要傳入 (a, b) => a - b；先複製一份避免修改原陣列。"),
    dict(desc="計算陣列的平均值", fn=["average", "mean"], code="function {fn}(nums) {{\n  if (nums.length === 0) return 0;\n  return nums.reduce((acc, x) => acc + x, 0) / nums.length;\n}}\n",
         tests=[("[1, 2, 3]", "2"), ("[]", "0")], ex="[80, 90, 70]", explain="用 reduce 加總後除以長度；空陣列先回傳 0，避免得到 NaN。"),
]

# ---------------------------------------------------------------------------
# HTML / CSS 題庫
# ---------------------------------------------------------------------------
COLORS = [("藍色", "#2563eb", "#dbeafe"), ("綠色", "#16a34a", "#dcfce7"), ("紅色", "#dc2626", "#fee2e2"),
          ("紫色", "#7c3aed", "#ede9fe"), ("橘色", "#ea580c", "#ffedd5"), ("深灰色", "#334155", "#e2e8f0"),
          ("粉紅色", "#db2777", "#fce7f3"), ("青色", "#0891b2", "#cffafe")]
TITLES = ["我的網站", "小明的首頁", "奶茶店", "學習筆記", "旅遊日記", "程式教室", "咖啡館", "讀書會"]

HTML_HEAD = "<!DOCTYPE html>\n<html lang=\"zh-Hant\">\n<head>\n  <meta charset=\"UTF-8\">\n  <meta name=\"viewport\" content=\"width=device-width, initial-scale=1.0\">\n  <title>{title}</title>\n  <style>\n{css}  </style>\n</head>\n<body>\n{body}{script}</body>\n</html>\n"


def html_doc(title, css, body, script=""):
    if script:
        script = "  <script>\n" + script + "  </script>\n"
    return HTML_HEAD.format(title=title, css=css, body=body, script=script)


def h_counter(rng):
    cn, c, light = rng.choice(COLORS)
    css = (f"    body {{ font-family: sans-serif; display: flex; flex-direction: column; align-items: center; margin-top: 80px; background: {light}; }}\n"
           f"    #count {{ font-size: 64px; margin: 20px; }}\n"
           f"    button {{ font-size: 20px; padding: 8px 20px; margin: 0 6px; border: none; border-radius: 8px; background: {c}; color: white; cursor: pointer; }}\n")
    body = "  <h1>計數器</h1>\n  <div id=\"count\">0</div>\n  <div>\n    <button id=\"minus\">-1</button>\n    <button id=\"reset\">歸零</button>\n    <button id=\"plus\">+1</button>\n  </div>\n"
    js = ("    let count = 0;\n    const display = document.getElementById(\"count\");\n    function render() {\n      display.textContent = count;\n    }\n"
          "    document.getElementById(\"plus\").addEventListener(\"click\", () => { count++; render(); });\n"
          "    document.getElementById(\"minus\").addEventListener(\"click\", () => { count--; render(); });\n"
          "    document.getElementById(\"reset\").addEventListener(\"click\", () => { count = 0; render(); });\n")
    return (f"做一個{cn}主題的計數器網頁，有加一、減一和歸零按鈕", html_doc("計數器", css, body, js),
            "用一個變數 count 記錄目前的數字，三個按鈕分別加一、減一、歸零，每次改變後呼叫 render() 更新畫面。")


def h_todo(rng):
    cn, c, light = rng.choice(COLORS)
    css = (f"    body {{ font-family: sans-serif; max-width: 480px; margin: 40px auto; background: {light}; }}\n"
           f"    input {{ width: 70%; padding: 8px; font-size: 16px; }}\n"
           f"    button {{ padding: 8px 14px; font-size: 16px; background: {c}; color: white; border: none; border-radius: 6px; cursor: pointer; }}\n"
           "    li { background: white; margin: 6px 0; padding: 8px; border-radius: 6px; display: flex; justify-content: space-between; }\n"
           "    li.done span { text-decoration: line-through; color: #888; }\n")
    body = "  <h1>待辦清單</h1>\n  <input id=\"task\" placeholder=\"輸入待辦事項\">\n  <button id=\"add\">新增</button>\n  <ul id=\"list\"></ul>\n"
    js = ("    const input = document.getElementById(\"task\");\n    const list = document.getElementById(\"list\");\n"
          "    function addTask() {\n      const text = input.value.trim();\n      if (!text) return;\n"
          "      const li = document.createElement(\"li\");\n      const span = document.createElement(\"span\");\n      span.textContent = text;\n"
          "      span.addEventListener(\"click\", () => li.classList.toggle(\"done\"));\n"
          "      const del = document.createElement(\"button\");\n      del.textContent = \"刪除\";\n      del.addEventListener(\"click\", () => li.remove());\n"
          "      li.append(span, del);\n      list.appendChild(li);\n      input.value = \"\";\n    }\n"
          "    document.getElementById(\"add\").addEventListener(\"click\", addTask);\n"
          "    input.addEventListener(\"keydown\", (e) => { if (e.key === \"Enter\") addTask(); });\n")
    return (f"幫我做一個{cn}的待辦清單網頁，可以新增、刪除和標記完成", html_doc("待辦清單", css, body, js),
            "輸入文字後按新增（或 Enter）會建立一個 li；點文字會切換 done 樣式加上刪除線，點刪除按鈕會移除該項目。用 textContent 放入文字可以避免 HTML 注入。")


def h_card(rng):
    cn, c, light = rng.choice(COLORS)
    name = rng.choice(["王小明", "林小美", "陳大華", "張雅婷"])
    job = rng.choice(["前端工程師", "資料分析師", "設計師", "學生"])
    css = (f"    body {{ font-family: sans-serif; background: {light}; display: flex; justify-content: center; align-items: center; height: 100vh; margin: 0; }}\n"
           "    .card { background: white; width: 300px; padding: 24px; border-radius: 16px; box-shadow: 0 8px 24px rgba(0, 0, 0, 0.1); text-align: center; }\n"
           f"    .avatar {{ width: 96px; height: 96px; border-radius: 50%; background: {c}; color: white; font-size: 40px; line-height: 96px; margin: 0 auto 12px; }}\n"
           f"    .card a {{ display: inline-block; margin-top: 12px; padding: 8px 18px; background: {c}; color: white; border-radius: 8px; text-decoration: none; }}\n")
    body = (f"  <div class=\"card\">\n    <div class=\"avatar\">{name[0]}</div>\n    <h2>{name}</h2>\n    <p>{job}</p>\n"
            "    <a href=\"#\">聯絡我</a>\n  </div>\n")
    return (f"做一張{cn}的個人名片卡片，名字是{name}，職稱是{job}", html_doc(f"{name}的名片", css, body),
            "用 flex 讓卡片在畫面正中央，box-shadow 加上陰影，border-radius: 50% 讓頭像變成圓形。")


def h_table(rng):
    cn, c, light = rng.choice(COLORS)
    rows = rng.sample([("小明", 85), ("小華", 92), ("小美", 78), ("阿傑", 66), ("小芳", 99), ("大雄", 54)], 4)
    css = ("    body { font-family: sans-serif; margin: 40px; }\n    table { border-collapse: collapse; width: 360px; }\n"
           "    th, td { border: 1px solid #ccc; padding: 8px 12px; text-align: left; }\n"
           f"    th {{ background: {c}; color: white; }}\n    tr:nth-child(even) {{ background: {light}; }}\n")
    trs = "".join(f"      <tr><td>{n}</td><td>{s}</td></tr>\n" for n, s in rows)
    body = f"  <h1>成績表</h1>\n  <table>\n    <thead>\n      <tr><th>姓名</th><th>分數</th></tr>\n    </thead>\n    <tbody>\n{trs}    </tbody>\n  </table>\n"
    return (f"用 HTML 做一個成績表格，表頭用{cn}，偶數列有底色", html_doc("成績表", css, body),
            "border-collapse: collapse 讓格線合併成單線，tr:nth-child(even) 選取偶數列加上底色，表頭 th 用主題色。")


def h_form(rng):
    cn, c, light = rng.choice(COLORS)
    css = (f"    body {{ font-family: sans-serif; background: {light}; }}\n"
           "    form { background: white; max-width: 360px; margin: 60px auto; padding: 24px; border-radius: 12px; }\n"
           "    label { display: block; margin-top: 12px; }\n    input { width: 100%; padding: 8px; box-sizing: border-box; }\n"
           f"    button {{ margin-top: 16px; width: 100%; padding: 10px; background: {c}; color: white; border: none; border-radius: 6px; }}\n"
           "    #msg { color: #dc2626; margin-top: 10px; }\n")
    body = ("  <form id=\"form\">\n    <h2>註冊</h2>\n    <label>帳號 <input id=\"user\" required></label>\n"
            "    <label>Email <input id=\"email\" type=\"email\" required></label>\n"
            "    <label>密碼 <input id=\"pw\" type=\"password\" minlength=\"8\" required></label>\n"
            "    <button type=\"submit\">送出</button>\n    <p id=\"msg\"></p>\n  </form>\n")
    js = ("    document.getElementById(\"form\").addEventListener(\"submit\", (e) => {\n      e.preventDefault();\n"
          "      const pw = document.getElementById(\"pw\").value;\n      const msg = document.getElementById(\"msg\");\n"
          "      if (!/[0-9]/.test(pw)) {\n        msg.textContent = \"密碼至少要包含一個數字\";\n        return;\n      }\n"
          "      msg.style.color = \"#16a34a\";\n      msg.textContent = \"註冊成功！\";\n    });\n")
    return (f"做一個{cn}的註冊表單，有帳號、Email、密碼，並檢查密碼要有數字", html_doc("註冊", css, body, js),
            "required、type=\"email\"、minlength 是瀏覽器內建的驗證；送出時用 preventDefault 阻止頁面重新整理，再用正規表示式檢查密碼是否包含數字。")


def h_nav(rng):
    cn, c, light = rng.choice(COLORS)
    title = rng.choice(TITLES)
    css = ("    body { margin: 0; font-family: sans-serif; }\n"
           f"    nav {{ background: {c}; display: flex; align-items: center; padding: 0 20px; }}\n"
           "    nav .logo { color: white; font-weight: bold; margin-right: auto; }\n"
           "    nav a { color: white; text-decoration: none; padding: 16px 12px; }\n"
           "    nav a:hover { background: rgba(255, 255, 255, 0.2); }\n    main { padding: 20px; }\n")
    body = (f"  <nav>\n    <span class=\"logo\">{title}</span>\n    <a href=\"#\">首頁</a>\n    <a href=\"#\">關於</a>\n"
            f"    <a href=\"#\">作品</a>\n    <a href=\"#\">聯絡</a>\n  </nav>\n  <main>\n    <h1>歡迎來到{title}</h1>\n  </main>\n")
    return (f"做一個{cn}的網頁導覽列，網站名稱是「{title}」", html_doc(title, css, body),
            "nav 用 flex 水平排列，logo 設定 margin-right: auto 把連結推到右邊，:hover 讓滑鼠移上去時有回饋。")


def h_button(rng):
    cn, c, light = rng.choice(COLORS)
    text = rng.choice(["點我", "開始", "送出", "立即購買"])
    css = (f"    body {{ display: flex; justify-content: center; align-items: center; height: 100vh; margin: 0; background: {light}; }}\n"
           f"    .btn {{ font-size: 20px; padding: 12px 32px; color: white; background: {c}; border: none; border-radius: 999px; cursor: pointer; transition: transform 0.15s, box-shadow 0.15s; }}\n"
           "    .btn:hover { transform: translateY(-2px); box-shadow: 0 6px 16px rgba(0, 0, 0, 0.2); }\n    .btn:active { transform: translateY(0); }\n")
    body = f"  <button class=\"btn\" onclick=\"alert('你按下了按鈕！')\">{text}</button>\n"
    return (f"做一個置中的{cn}圓角按鈕，文字是「{text}」，滑鼠移上去會浮起來", html_doc("按鈕", css, body),
            "body 用 flex 置中；border-radius: 999px 做出膠囊形狀；hover 時用 transform 往上移並加陰影，transition 讓變化平滑。")


def h_clock(rng):
    cn, c, light = rng.choice(COLORS)
    css = (f"    body {{ background: {c}; color: white; font-family: monospace; display: flex; justify-content: center; align-items: center; height: 100vh; margin: 0; }}\n"
           "    #clock { font-size: 72px; }\n")
    body = "  <div id=\"clock\"></div>\n"
    js = ("    function tick() {\n      const now = new Date();\n      const pad = (n) => String(n).padStart(2, \"0\");\n"
          "      document.getElementById(\"clock\").textContent = `${pad(now.getHours())}:${pad(now.getMinutes())}:${pad(now.getSeconds())}`;\n"
          "    }\n    tick();\n    setInterval(tick, 1000);\n")
    return (f"做一個{cn}背景的數位時鐘網頁，每秒更新", html_doc("數位時鐘", css, body, js),
            "setInterval 每 1000 毫秒呼叫一次 tick 更新時間，padStart(2, \"0\") 讓個位數補零。")


def h_color(rng):
    css = ("    body { font-family: sans-serif; display: flex; flex-direction: column; align-items: center; justify-content: center; height: 100vh; margin: 0; transition: background 0.3s; }\n"
           "    button { font-size: 18px; padding: 10px 24px; }\n")
    body = "  <h1 id=\"code\">#FFFFFF</h1>\n  <button id=\"change\">換顏色</button>\n"
    js = ("    document.getElementById(\"change\").addEventListener(\"click\", () => {\n"
          "      const hex = \"#\" + Math.floor(Math.random() * 0xffffff).toString(16).padStart(6, \"0\").toUpperCase();\n"
          "      document.body.style.background = hex;\n      document.getElementById(\"code\").textContent = hex;\n    });\n")
    return ("做一個按按鈕就隨機換背景顏色，並顯示色碼的網頁", html_doc("隨機顏色", css, body, js),
            "Math.random() 乘上 0xffffff 取整數，轉成 16 進位並補滿 6 位就是色碼，再設定給 body 的背景。")


def h_grid(rng):
    cn, c, light = rng.choice(COLORS)
    n = rng.choice([3, 4])
    items = "".join(f"    <div class=\"item\">項目 {i}</div>\n" for i in range(1, n * 2 + 1))
    css = ("    body { font-family: sans-serif; margin: 20px; }\n"
           f"    .grid {{ display: grid; grid-template-columns: repeat({n}, 1fr); gap: 16px; }}\n"
           f"    .item {{ background: {light}; border: 2px solid {c}; border-radius: 10px; padding: 30px; text-align: center; }}\n"
           "    @media (max-width: 600px) {\n      .grid { grid-template-columns: 1fr; }\n    }\n")
    body = f"  <div class=\"grid\">\n{items}  </div>\n"
    return (f"用 CSS Grid 做一個每列 {n} 格的{cn}卡片排版，手機上變成一欄", html_doc("Grid 排版", css, body),
            f"grid-template-columns: repeat({n}, 1fr) 把寬度平分成 {n} 欄，gap 設定間距；@media 在螢幕小於 600px 時改成一欄，達到響應式效果。")


HTML_TASKS = [h_counter, h_todo, h_card, h_table, h_form, h_nav, h_button, h_clock, h_color, h_grid]
from gen_code_html import HTML_EXTRA  # noqa: E402  NEXUX-1 擴充網頁範本
HTML_TASKS = HTML_TASKS + HTML_EXTRA
JS = JS + JS_EXTRA

CSS_SNIPPETS = [
    ("怎麼用 CSS 讓一個 div 水平垂直置中？", ".parent {\n  display: flex;\n  justify-content: center;\n  align-items: center;\n  height: 100vh;\n}\n",
     "在父元素使用 flex，justify-content 控制水平方向，align-items 控制垂直方向，就能讓子元素置中。"),
    ("CSS 怎麼做漸層背景？", "body {\n  background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);\n  min-height: 100vh;\n}\n",
     "linear-gradient 的第一個參數是角度，後面依序放顏色和位置。"),
    ("怎麼讓圖片自動縮放不超出容器？", "img {\n  max-width: 100%;\n  height: auto;\n  display: block;\n}\n",
     "max-width: 100% 讓圖片最寬只到容器寬度，height: auto 保持原本比例。"),
    ("CSS 怎麼做淡入動畫？", "@keyframes fadeIn {\n  from { opacity: 0; transform: translateY(10px); }\n  to { opacity: 1; transform: translateY(0); }\n}\n\n.box {\n  animation: fadeIn 0.6s ease-out;\n}\n",
     "@keyframes 定義動畫從透明往上移到完全顯示，再用 animation 套用到元素上。"),
]

# ---------------------------------------------------------------------------
# 提問與回答的句型
# ---------------------------------------------------------------------------
ASK_PY = ["請用 Python 寫一個函式 {fn}，{desc}。", "用 Python 寫一個可以{desc}的函式", "Python 怎麼{desc}？",
          "幫我寫 Python 程式：{desc}", "我想要一個 Python 函式 {fn}，功能是{desc}", "可以示範用 Python {desc}嗎？",
          "寫一個 {fn} 函式，{desc}", "Python：{desc}", "請問要怎麼用 Python {desc}？", "{desc}，用 Python 要怎麼寫？"]
ASK_JS = ["用 JavaScript 寫一個函式 {fn}，{desc}", "JavaScript 怎麼{desc}？", "請用 JS {desc}", "幫我寫一個 JavaScript 函式：{desc}"]
ASK_HTML = ["{desc}", "請幫我{desc}", "用 HTML、CSS 和 JavaScript {desc}", "寫一個網頁：{desc}", "可以{desc}嗎？給我完整的 HTML"]
ASK_EXPLAIN = ["這段程式碼在做什麼？\n\n```{lang}\n{code}```", "可以解釋一下這段程式嗎？\n\n```{lang}\n{code}```",
               "看不懂這段{name}，可以說明嗎？\n\n```{lang}\n{code}```"]
ASK_BUG = ["這段程式結果不對，幫我找錯：\n\n```python\n{code}```", "我的程式有 bug，哪裡錯了？\n\n```python\n{code}```",
           "為什麼這個函式的答案怪怪的？\n\n```python\n{code}```"]
INTRO = ["好的，以下是程式碼：", "可以，這樣寫：", "以下是一個簡單的寫法：", "沒問題！", "這裡是實作方式：", "可以參考這個寫法："]
HTML_INTRO = ["好的，以下是完整的 HTML 檔案，存成 .html 後用瀏覽器打開就能看到：", "沒問題，這是一個完整的網頁：",
              "可以！把下面的程式碼存成 index.html 就能使用："]


def fmt_call(fn, args):
    return f"{fn}({', '.join(repr(a) for a in args)})"


def build_py(t, rng):
    fn = rng.choice(t["fn"])
    names = {"fn": fn, "a": rng.choice(t["a"])}
    if "b" in t:
        names["b"] = rng.choice(t["b"])
    code = t["code"].format(**names)
    return fn, code, names


def verify_py(t, code, fn):
    ns: dict = {}
    exec(code, ns)
    f = ns[fn]
    for args, want in t["tests"]:
        got = f(*[list(a) if isinstance(a, list) else (dict(a) if isinstance(a, dict) else a) for a in args])
        if got != want:
            raise AssertionError(f"{t['key']}: {fn}{args} = {got!r}, 預期 {want!r}")
    return f


class _TagChecker(HTMLParser):
    VOID = {"meta", "br", "img", "input", "hr", "link"}

    def __init__(self):
        super().__init__()
        self.stack = []

    def handle_starttag(self, tag, attrs):
        if tag not in self.VOID:
            self.stack.append(tag)

    def handle_endtag(self, tag):
        if not self.stack or self.stack.pop() != tag:
            raise AssertionError(f"HTML 標籤不成對：</{tag}>")


def check_html(doc):
    p = _TagChecker()
    p.feed(doc)
    p.close()
    if p.stack:
        raise AssertionError(f"HTML 未關閉的標籤：{p.stack}")


def verify_js(items):
    """items: [(code, fn, tests)]，一次交給 Node 執行。"""
    node = shutil.which("node")
    if not node:
        return False
    parts = []
    for i, (code, fn, tests) in enumerate(items):
        body = code
        for arg, want in tests:
            body += (f"{{ const got = JSON.stringify({fn}({arg})); const want = JSON.stringify({want});\n"
                     f"  if (got !== want) {{ console.error('FAIL {i} {fn}', got, want); process.exitCode = 1; }} }}\n")
        parts.append("(() => {\n" + body + "})();\n")
    with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as f:
        f.write("\n".join(parts))
        path = f.name
    r = subprocess.run([node, path], capture_output=True, text=True, encoding="utf-8")
    Path(path).unlink()
    if r.returncode != 0:
        raise AssertionError("JS 驗證失敗：" + r.stderr[:500])
    return True


def js_eval(code, fn, arg):
    node = shutil.which("node")
    r = subprocess.run([node, "-e", code + f"\nconsole.log(JSON.stringify({fn}({arg})));"],
                       capture_output=True, text=True, encoding="utf-8")
    return r.stdout.strip()


# ---------------------------------------------------------------------------
# SQL 題庫（用 sqlite3 實際執行，答案附真實查詢結果）
# ---------------------------------------------------------------------------
SQL_THEMES = [
    dict(table="students", zh="學生", name="name", group="class", group_zh="班級", num="score", num_zh="分數",
         rows=[("小明", "A", 85), ("小華", "B", 92), ("小美", "A", 78), ("阿傑", "B", 66), ("小芳", "C", 99), ("大雄", "C", 54)],
         thr=[60, 80, 90], newrow=("小強", "A", 88)),
    dict(table="products", zh="商品", name="name", group="category", group_zh="分類", num="price", num_zh="價格",
         rows=[("珍珠奶茶", "飲料", 60), ("紅茶", "飲料", 30), ("雞排", "炸物", 75), ("薯條", "炸物", 45), ("蛋糕", "甜點", 120), ("布丁", "甜點", 35)],
         thr=[40, 50, 100], newrow=("綠茶", "飲料", 25)),
    dict(table="employees", zh="員工", name="name", group="dept", group_zh="部門", num="salary", num_zh="薪水",
         rows=[("王小明", "工程", 65000), ("林小美", "設計", 52000), ("陳大華", "工程", 80000), ("張雅婷", "行銷", 48000), ("李志明", "設計", 58000), ("黃怡君", "行銷", 61000)],
         thr=[50000, 60000, 70000], newrow=("吳建宏", "工程", 72000)),
    dict(table="books", zh="書籍", name="title", group="genre", group_zh="類型", num="pages", num_zh="頁數",
         rows=[("Python 入門", "程式", 320), ("演算法圖解", "程式", 260), ("台灣史話", "歷史", 410), ("小王子", "小說", 120), ("三國演義", "小說", 980), ("宇宙簡史", "科普", 210)],
         thr=[200, 300, 500], newrow=("網頁設計", "程式", 280)),
]

SQL_TASKS = [
    ("查詢{zh}資料表的所有資料", "SELECT * FROM {table};", "SELECT * 代表選取所有欄位，FROM 指定要查詢的資料表。"),
    ("找出{num_zh}大於 {t} 的{zh}", "SELECT {name}, {num}\nFROM {table}\nWHERE {num} > {t};", "WHERE 子句用來篩選符合條件的資料列，這裡只保留 {num} 大於 {t} 的資料。"),
    ("把{zh}依{num_zh}由高到低排序", "SELECT {name}, {num}\nFROM {table}\nORDER BY {num} DESC;", "ORDER BY 指定排序欄位，DESC 代表由大到小；由小到大可以用 ASC（預設）。"),
    ("計算每個{group_zh}的平均{num_zh}", "SELECT {group}, AVG({num}) AS avg_{num}\nFROM {table}\nGROUP BY {group};", "GROUP BY 把相同 {group} 的資料分成一組，AVG 計算每組的平均值，AS 替結果欄位取別名。"),
    ("統計每個{group_zh}有幾筆{zh}資料", "SELECT {group}, COUNT(*) AS cnt\nFROM {table}\nGROUP BY {group};", "COUNT(*) 計算每一組的資料筆數。"),
    ("找出{num_zh}最高的前 3 筆{zh}", "SELECT {name}, {num}\nFROM {table}\nORDER BY {num} DESC\nLIMIT 3;", "先依 {num} 由高到低排序，再用 LIMIT 3 只取前三筆。"),
    ("找出{group_zh}是「{g}」的所有{zh}", "SELECT *\nFROM {table}\nWHERE {group} = '{g}';", "字串條件要用單引號包起來，= 代表完全相等。"),
    ("計算所有{zh}的{num_zh}總和", "SELECT SUM({num}) AS total\nFROM {table};", "SUM 是彙總函式，會把整欄的數值加總。"),
    ("找出{num_zh}最高的{zh}", "SELECT {name}, {num}\nFROM {table}\nWHERE {num} = (SELECT MAX({num}) FROM {table});", "子查詢先算出最大值，外層再找出等於最大值的資料，這樣如果有同分也會全部列出。"),
    ("找出名稱裡有「{ch}」這個字的{zh}", "SELECT *\nFROM {table}\nWHERE {name} LIKE '%{ch}%';", "LIKE 搭配 % 萬用字元可以做模糊搜尋，'%{ch}%' 代表前後可以有任何文字。"),
    ("找出平均{num_zh}超過 {t} 的{group_zh}", "SELECT {group}, AVG({num}) AS avg_{num}\nFROM {table}\nGROUP BY {group}\nHAVING AVG({num}) > {t};", "WHERE 是在分組前篩選資料列，HAVING 是在分組後篩選群組，所以條件要寫在 HAVING。"),
    ("新增一筆{zh}資料", "INSERT INTO {table} ({name}, {group}, {num})\nVALUES ('{n0}', '{n1}', {n2});", "INSERT INTO 後面列出欄位，VALUES 依相同順序填入值。", "insert"),
    ("把「{nm}」的{num_zh}加 10", "UPDATE {table}\nSET {num} = {num} + 10\nWHERE {name} = '{nm}';", "UPDATE 一定要記得加 WHERE，否則整張表的資料都會被修改。", "update"),
    ("刪除{num_zh}小於 {t} 的{zh}", "DELETE FROM {table}\nWHERE {num} < {t};", "DELETE 同樣要加 WHERE，執行前最好先用 SELECT 確認會刪到哪些資料。", "delete"),
    ("建立一個{zh}資料表", "CREATE TABLE {table} (\n    id INTEGER PRIMARY KEY AUTOINCREMENT,\n    {name} TEXT NOT NULL,\n    {group} TEXT,\n    {num} INTEGER\n);", "PRIMARY KEY AUTOINCREMENT 讓 id 自動編號；NOT NULL 表示這個欄位不能是空值。", "create"),
]
ASK_SQL = ["資料表 {schema}，請寫 SQL：{desc}", "SQL 怎麼{desc}？資料表是 {schema}", "有一個資料表 {schema}，我想{desc}", "用 SQL {desc}（資料表：{schema}）"]


def _sql_db(th):
    import sqlite3
    db = sqlite3.connect(":memory:")
    db.execute(f"CREATE TABLE {th['table']} ({th['name']} TEXT, {th['group']} TEXT, {th['num']} INTEGER)")
    db.executemany(f"INSERT INTO {th['table']} VALUES (?, ?, ?)", th["rows"])
    return db


def _fmt_rows(cur, rows):
    cols = [d[0] for d in cur.description] if cur.description else []
    lines = [" | ".join(cols)] if cols else []
    for r in rows:
        lines.append(" | ".join(f"{v:.2f}".rstrip("0").rstrip(".") if isinstance(v, float) else str(v) for v in r))
    return "\n".join(lines)


def make_sql(rng):
    th = rng.choice(SQL_THEMES)
    task = rng.choice(SQL_TASKS)
    desc_t, sql_t, explain_t = task[:3]
    kind = task[3] if len(task) > 3 else "select"
    groups = sorted({r[1] for r in th["rows"]})
    nm = rng.choice(th["rows"])[0]
    chars = sorted({c for r in th["rows"] for c in r[0] if not c.isspace()})
    v = dict(th, t=rng.choice(th["thr"]), g=rng.choice(groups), nm=nm, ch=rng.choice(chars),
             n0=th["newrow"][0], n1=th["newrow"][1], n2=th["newrow"][2])
    sql = sql_t.format(**v)
    desc = desc_t.format(**v)
    explain = explain_t.format(**v)
    schema = f"{th['table']}({th['name']} TEXT, {th['group']} TEXT, {th['num']} INTEGER)"
    q = rng.choice(ASK_SQL).format(schema=schema, desc=desc)
    if kind == "create":
        import sqlite3
        sqlite3.connect(":memory:").executescript(sql)        # 確認語法正確
        ans = f"{rng.choice(INTRO)}\n\n```sql\n{sql}\n```\n\n{explain}"
        q = rng.choice(["用 SQL {desc}，欄位要有名稱、{g}和{n}", "SQL 怎麼{desc}？需要{g}和{n}欄位"]).format(desc=desc, g=th["group_zh"], n=th["num_zh"])
        return [("user", q), ("assistant", ans)], ["sql"]
    db = _sql_db(th)
    cur = db.execute(sql)
    if kind == "select":
        rows = cur.fetchall()
        result = _fmt_rows(cur, rows)
        ans = f"{rng.choice(INTRO)}\n\n```sql\n{sql}\n```\n\n{explain}\n\n用範例資料執行的結果：\n\n```\n{result}\n```"
    else:
        changed = cur.rowcount
        cur2 = db.execute(f"SELECT * FROM {th['table']}")
        result = _fmt_rows(cur2, cur2.fetchall())
        ans = (f"{rng.choice(INTRO)}\n\n```sql\n{sql}\n```\n\n{explain}\n\n"
               f"在範例資料上執行後影響了 {changed} 筆，資料表變成：\n\n```\n{result}\n```")
    db.close()
    return [("user", q), ("assistant", ans)], ["sql"]


DEFAULT_N = 30000


def verify_bank() -> bool:
    """驗證整個題庫；回傳 Node.js 是否可用來驗證 JS。"""
    for t in PY:
        for fn in t["fn"]:
            for an in t["a"]:
                names = {"fn": fn, "a": an}
                for bn in t.get("b", [None]):
                    if bn:
                        names["b"] = bn
                    code = t["code"].format(**names)
                    verify_py(t, code, fn)
                    if "bug" in t:
                        old, new, _ = t["bug"]
                        buggy = code.replace(old.format(**names), new.format(**names))
                        assert buggy != code, f"{t['key']} bug 替換失敗"
                        try:
                            verify_py(t, buggy, fn)
                            raise SystemExit(f"{t['key']} 的錯誤版本竟然通過測試")
                        except (AssertionError, ZeroDivisionError, TypeError, IndexError, RecursionError):
                            pass
    for t in PY_CLASS:
        for cls in t["name"]:
            exec(t["code"].format(cls=cls) + "\n" + t["check"].format(cls=cls), {})
    for _, code, _ in PY_SNIPPETS:
        compile(code, "<snippet>", "exec")
    js_ok = verify_js([(t["code"].format(fn=fn), fn, t["tests"]) for t in JS for fn in t["fn"]])
    for h in HTML_TASKS:
        for s in range(5):
            check_html(h(random.Random(s))[1])
    for s in range(300):
        make_sql(random.Random(s))
    print(f"題庫驗證通過：Python {len(PY)} 題、類別 {len(PY_CLASS)} 題、片段 {len(PY_SNIPPETS)} 題、"
          f"JS {len(JS)} 題（Node 驗證：{'是' if js_ok else '否，跳過 JS'}）、HTML {len(HTML_TASKS)} 種、"
          f"CSS {len(CSS_SNIPPETS)} 題、SQL {len(SQL_TASKS)} 題 × {len(SQL_THEMES)} 種資料表")
    return js_ok


def generate(n: int = DEFAULT_N, seed: int = 2026):
    """回傳 [(messages, tags)]，messages 為 [{"role", "content"}]。"""
    js_ok = verify_bank()
    rng = random.Random(seed)
    js_cache: dict = {}
    out, seen = [], set()
    kinds = ["py"] * 36 + ["py_explain"] * 8 + ["py_bug"] * 8 + ["py_multi"] * 6 + ["py_class"] * 5 + ["py_snip"] * 6 \
        + (["js"] * 10 if js_ok else []) + ["html"] * 12 + ["css"] * 2 + ["sql"] * 10
    tries = 0
    while len(out) < n and tries < n * 30:
        tries += 1
        kind = rng.choice(kinds)
        msgs, tags = None, []
        if kind in ("py", "py_explain", "py_bug", "py_multi"):
            t = rng.choice(PY)
            fn, code, names = build_py(t, rng)
            f = verify_py(t, code, fn)
            ex = rng.choice(t["ex"])
            res = f(*[list(x) if isinstance(x, list) else x for x in ex])
            example = f"print({fmt_call(fn, ex)})  # {res!r}\n"
            tags = ["python", kind.removeprefix("py_") if kind != "py" else "write"]
            if kind == "py":
                q = rng.choice(ASK_PY).format(fn=fn, desc=t["desc"])
                ans = f"{rng.choice(INTRO)}\n\n```python\n{code}```\n\n{t['explain']}\n\n使用範例：\n\n```python\n{example}```"
                msgs = [("user", q), ("assistant", ans)]
            elif kind == "py_explain":
                q = rng.choice(ASK_EXPLAIN).format(lang="python", code=code, name="Python 程式")
                ans = f"這個函式 `{fn}` 的功能是{t['desc']}。\n\n{t['explain']}\n\n例如：\n\n```python\n{example}```"
                msgs = [("user", q), ("assistant", ans)]
            elif kind == "py_bug":
                if "bug" not in t:
                    continue
                old, new, why = t["bug"]
                buggy = code.replace(old.format(**names), new.format(**names))
                q = rng.choice(ASK_BUG).format(code=buggy)
                ans = f"問題在這裡：{why}\n\n修正後的程式：\n\n```python\n{code}```\n\n測試一下：\n\n```python\n{example}```"
                msgs = [("user", q), ("assistant", ans)]
            else:
                q = rng.choice(ASK_PY).format(fn=fn, desc=t["desc"])
                ans1 = f"{rng.choice(INTRO)}\n\n```python\n{code}```"
                follow = rng.choice(["可以解釋一下嗎？", "這是怎麼運作的？", "可以給我使用範例嗎？", "怎麼測試它？"])
                if "範例" in follow or "測試" in follow:
                    ex2 = rng.choice(t["ex"])
                    res2 = f(*[list(x) if isinstance(x, list) else x for x in ex2])
                    ans2 = f"可以這樣使用：\n\n```python\n{example}print({fmt_call(fn, ex2)})  # {res2!r}\n```"
                else:
                    ans2 = t["explain"]
                msgs = [("user", q), ("assistant", ans1), ("user", follow), ("assistant", ans2)]
        elif kind == "py_class":
            t = rng.choice(PY_CLASS)
            cls = rng.choice(t["name"])
            code = t["code"].format(cls=cls)
            q = rng.choice(["請用 Python {desc}", "Python：{desc}", "幫我{desc}", "{desc}"]).format(desc=t["desc"])
            ans = f"{rng.choice(INTRO)}\n\n```python\n{code}```\n\n{t['explain']}\n\n使用方式：\n\n```python\n{t['usage'].format(cls=cls)}```"
            msgs, tags = [("user", q), ("assistant", ans)], ["python", "class"]
        elif kind == "py_snip":
            desc, code, explain = rng.choice(PY_SNIPPETS)
            q = rng.choice(["Python 怎麼{d}？", "請示範用 Python {d}", "如何用 Python {d}", "Python {d}的寫法"]).format(d=desc)
            msgs, tags = [("user", q), ("assistant", f"{rng.choice(INTRO)}\n\n```python\n{code}```\n\n{explain}")], ["python", "snippet"]
        elif kind == "js":
            t = rng.choice(JS)
            fn = rng.choice(t["fn"])
            code = t["code"].format(fn=fn)
            key = (code, t["ex"])
            if key not in js_cache:
                js_cache[key] = js_eval(code, fn, t["ex"])
            q = rng.choice(ASK_JS).format(fn=fn, desc=t["desc"])
            ans = (f"{rng.choice(INTRO)}\n\n```javascript\n{code}```\n\n{t['explain']}\n\n使用範例：\n\n"
                   f"```javascript\nconsole.log({fn}({t['ex']})); // {js_cache[key]}\n```")
            msgs, tags = [("user", q), ("assistant", ans)], ["javascript"]
        elif kind == "html":
            desc, doc, explain = rng.choice(HTML_TASKS)(rng)
            check_html(doc)
            tags = ["html", "css", "javascript"]
            if rng.random() < 0.2:
                q = rng.choice(ASK_EXPLAIN).format(lang="html", code=doc, name="網頁程式")
                msgs = [("user", q), ("assistant", f"這是一個網頁，功能是：{desc.removeprefix('幫我').removeprefix('做')}。\n\n{explain}")]
            else:
                q = rng.choice(ASK_HTML).format(desc=desc)
                msgs = [("user", q), ("assistant", f"{rng.choice(HTML_INTRO)}\n\n```html\n{doc}```\n\n{explain}")]
        elif kind == "sql":
            msgs, tags = make_sql(rng)
        else:
            q, code, explain = rng.choice(CSS_SNIPPETS)
            msgs, tags = [("user", q), ("assistant", f"{rng.choice(INTRO)}\n\n```css\n{code}```\n\n{explain}")], ["css"]
        if not msgs:
            continue
        key = json.dumps(msgs, ensure_ascii=False)
        if key in seen:
            continue
        seen.add(key)
        out.append(([{"role": r, "content": c} for r, c in msgs], tags))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=DEFAULT_N)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    out = generate(a.n, a.seed)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        for msgs, _ in out:
            f.write(json.dumps({"messages": msgs}, ensure_ascii=False) + "\n")
    print(f"產生 {len(out)} 段不重複對話 → {OUT}（{OUT.stat().st_size / 2**20:.1f} MB）")


if __name__ == "__main__":
    main()
