"""NEXUX-1 網頁範本擴充（原創）。每個函式回傳 (使用者需求, 完整 HTML, 說明)，產生後會用 html.parser 檢查標籤成對。
刻意不收錄測試題「天氣網頁」。"""

COLORS = [("藍色", "#2563eb", "#dbeafe"), ("綠色", "#16a34a", "#dcfce7"), ("紅色", "#dc2626", "#fee2e2"),
          ("紫色", "#7c3aed", "#ede9fe"), ("橘色", "#ea580c", "#ffedd5"), ("深灰色", "#334155", "#e2e8f0"),
          ("粉紅色", "#db2777", "#fce7f3"), ("青色", "#0891b2", "#cffafe")]
HEAD = ("<!DOCTYPE html>\n<html lang=\"zh-Hant\">\n<head>\n  <meta charset=\"UTF-8\">\n"
        "  <meta name=\"viewport\" content=\"width=device-width, initial-scale=1.0\">\n  <title>{title}</title>\n  <style>\n{css}  </style>\n</head>\n<body>\n{body}{script}</body>\n</html>\n")


def doc(title, css, body, script=""):
    if script:
        script = "  <script>\n" + script + "  </script>\n"
    return HEAD.format(title=title, css=css, body=body, script=script)


def h_login(rng):
    cn, c, light = rng.choice(COLORS)
    css = (f"    body {{ font-family: sans-serif; background: {light}; display: flex; justify-content: center; align-items: center; height: 100vh; margin: 0; }}\n"
           "    .box { background: white; padding: 32px; border-radius: 12px; width: 300px; box-shadow: 0 4px 16px rgba(0,0,0,.1); }\n"
           "    input { width: 100%; padding: 10px; margin: 8px 0; box-sizing: border-box; border: 1px solid #ccc; border-radius: 6px; }\n"
           f"    button {{ width: 100%; padding: 10px; background: {c}; color: white; border: none; border-radius: 6px; font-size: 16px; cursor: pointer; }}\n"
           "    #msg { color: #c00; height: 20px; }\n")
    body = ("  <div class=\"box\">\n    <h2>登入</h2>\n    <input id=\"user\" placeholder=\"帳號\">\n"
            "    <input id=\"pass\" type=\"password\" placeholder=\"密碼\">\n    <div id=\"msg\"></div>\n    <button id=\"login\">登入</button>\n  </div>\n")
    js = ("    document.getElementById(\"login\").addEventListener(\"click\", () => {\n"
          "      const user = document.getElementById(\"user\").value.trim();\n"
          "      const pass = document.getElementById(\"pass\").value;\n"
          "      const msg = document.getElementById(\"msg\");\n"
          "      if (!user || !pass) {\n        msg.textContent = \"請輸入帳號和密碼\";\n        return;\n      }\n"
          "      msg.textContent = \"\";\n      alert(\"歡迎，\" + user + \"！（這只是畫面範例，沒有真的驗證）\");\n    });\n")
    return (f"做一個{cn}主題的登入頁面，有帳號、密碼欄位和登入按鈕", doc("登入", css, body, js),
            "用兩個輸入框收集帳號和密碼，密碼欄位設 type=\"password\" 會隱藏輸入內容。按下登入時先檢查是否都有填寫。真正的網站必須在伺服器端驗證密碼。")


def h_profile(rng):
    cn, c, light = rng.choice(COLORS)
    name = rng.choice(["小明", "小華", "阿美", "小傑"])
    css = (f"    body {{ font-family: sans-serif; background: {light}; display: flex; justify-content: center; padding-top: 60px; }}\n"
           "    .card { background: white; border-radius: 16px; padding: 28px; width: 320px; text-align: center; box-shadow: 0 4px 16px rgba(0,0,0,.1); }\n"
           f"    .avatar {{ width: 120px; height: 120px; border-radius: 50%; object-fit: cover; border: 4px solid {c}; }}\n"
           f"    h1 {{ color: {c}; margin: 12px 0 4px; }}\n    p {{ color: #555; line-height: 1.6; }}\n")
    body = (f"  <div class=\"card\">\n    <img class=\"avatar\" src=\"https://picsum.photos/200\" alt=\"{name}的照片\">\n"
            f"    <h1>{name}</h1>\n    <p>大家好，我是{name}，喜歡寫程式和打籃球，最近正在學習做網頁。很高興認識你！</p>\n  </div>\n")
    return (f"做一個{cn}的個人名片網頁，有一張大頭照、名字和一段介紹", doc(f"{name}的名片", css, body),
            "用 img 顯示照片，border-radius: 50% 讓照片變成圓形，object-fit: cover 避免照片變形。把 src 換成自己的照片路徑就能使用。")


def h_pricing(rng):
    cn, c, light = rng.choice(COLORS)
    css = (f"    body {{ font-family: sans-serif; background: {light}; text-align: center; }}\n"
           "    .plans { display: flex; gap: 16px; justify-content: center; flex-wrap: wrap; margin-top: 30px; }\n"
           "    .plan { background: white; border-radius: 12px; padding: 24px; width: 200px; box-shadow: 0 2px 10px rgba(0,0,0,.08); }\n"
           f"    .price {{ font-size: 32px; color: {c}; font-weight: bold; }}\n"
           f"    .plan button {{ background: {c}; color: white; border: none; padding: 8px 20px; border-radius: 6px; cursor: pointer; }}\n")
    plans = [("基本版", 0), ("進階版", 199), ("專業版", 499)]
    items = "".join(f"    <div class=\"plan\">\n      <h2>{n}</h2>\n      <div class=\"price\">NT${p}</div>\n      <p>每月</p>\n      <button>選擇</button>\n    </div>\n" for n, p in plans)
    body = f"  <h1>方案價格</h1>\n  <div class=\"plans\">\n{items}  </div>\n"
    return (f"做一個{cn}主題的價目表網頁，有三種方案", doc("方案價格", css, body),
            "用 flex 把三張方案卡片並排，flex-wrap: wrap 讓手機上會自動換行。每張卡片有名稱、價格和按鈕。")


def h_faq(rng):
    cn, c, light = rng.choice(COLORS)
    css = (f"    body {{ font-family: sans-serif; max-width: 600px; margin: 40px auto; background: {light}; }}\n"
           f"    .q {{ background: {c}; color: white; padding: 12px 16px; border-radius: 8px; margin-top: 10px; cursor: pointer; }}\n"
           "    .a { background: white; padding: 12px 16px; border-radius: 0 0 8px 8px; display: none; }\n"
           "    .a.open { display: block; }\n")
    qa = [("營業時間是什麼時候？", "每天早上 10 點到晚上 9 點。"), ("可以退貨嗎？", "收到商品 7 天內可以退貨。"), ("運費怎麼算？", "滿 1000 元免運，未滿收 60 元。")]
    items = "".join(f"  <div class=\"q\">{q}</div>\n  <div class=\"a\">{a}</div>\n" for q, a in qa)
    body = f"  <h1>常見問題</h1>\n{items}"
    js = ("    document.querySelectorAll(\".q\").forEach((q) => {\n"
          "      q.addEventListener(\"click\", () => {\n        q.nextElementSibling.classList.toggle(\"open\");\n      });\n    });\n")
    return (f"做一個{cn}的常見問題網頁，點問題會展開答案", doc("常見問題", css, body, js),
            "答案預設隱藏（display: none），點擊問題時用 classList.toggle 切換 open 類別，就能展開或收起下一個元素。")


def h_gallery(rng):
    cn, c, light = rng.choice(COLORS)
    css = (f"    body {{ font-family: sans-serif; background: {light}; text-align: center; }}\n"
           "    .grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(160px, 1fr)); gap: 10px; padding: 20px; }\n"
           f"    .grid img {{ width: 100%; height: 140px; object-fit: cover; border-radius: 8px; border: 3px solid {c}; }}\n")
    imgs = "".join(f"    <img src=\"https://picsum.photos/300?random={i}\" alt=\"照片 {i}\">\n" for i in range(1, 7))
    body = f"  <h1>我的相簿</h1>\n  <div class=\"grid\">\n{imgs}  </div>\n"
    return (f"做一個{cn}邊框的相簿網頁，用格狀排列六張照片", doc("我的相簿", css, body),
            "用 CSS grid 搭配 repeat(auto-fill, minmax(160px, 1fr))，照片會依螢幕寬度自動決定每列幾張。")


def h_stopwatch(rng):
    cn, c, light = rng.choice(COLORS)
    css = (f"    body {{ font-family: sans-serif; text-align: center; margin-top: 80px; background: {light}; }}\n"
           "    #time { font-size: 56px; font-variant-numeric: tabular-nums; margin: 20px; }\n"
           f"    button {{ font-size: 18px; padding: 8px 18px; margin: 0 4px; border: none; border-radius: 8px; background: {c}; color: white; cursor: pointer; }}\n")
    body = ("  <h1>碼錶</h1>\n  <div id=\"time\">0.0</div>\n  <button id=\"start\">開始</button>\n"
            "  <button id=\"stop\">暫停</button>\n  <button id=\"reset\">歸零</button>\n")
    js = ("    let elapsed = 0;\n    let timer = null;\n    const show = () => {\n      document.getElementById(\"time\").textContent = (elapsed / 10).toFixed(1);\n    };\n"
          "    document.getElementById(\"start\").addEventListener(\"click\", () => {\n"
          "      if (timer) return;\n      timer = setInterval(() => { elapsed++; show(); }, 100);\n    });\n"
          "    document.getElementById(\"stop\").addEventListener(\"click\", () => {\n      clearInterval(timer);\n      timer = null;\n    });\n"
          "    document.getElementById(\"reset\").addEventListener(\"click\", () => {\n      clearInterval(timer);\n      timer = null;\n      elapsed = 0;\n      show();\n    });\n")
    return (f"做一個{cn}主題的碼錶網頁，有開始、暫停和歸零", doc("碼錶", css, body, js),
            "用 setInterval 每 0.1 秒把 elapsed 加一並更新畫面；暫停時 clearInterval 停止計時，timer 設回 null 避免重複開始。")


def h_quiz(rng):
    cn, c, light = rng.choice(COLORS)
    css = (f"    body {{ font-family: sans-serif; max-width: 500px; margin: 50px auto; background: {light}; }}\n"
           f"    button {{ display: block; width: 100%; margin: 8px 0; padding: 10px; border: 2px solid {c}; background: white; border-radius: 8px; cursor: pointer; font-size: 16px; }}\n"
           "    #result { font-size: 20px; margin-top: 16px; font-weight: bold; }\n")
    body = ("  <h2>台灣最高的山是哪一座？</h2>\n  <button data-ok=\"0\">阿里山</button>\n  <button data-ok=\"1\">玉山</button>\n"
            "  <button data-ok=\"0\">合歡山</button>\n  <div id=\"result\"></div>\n")
    js = ("    document.querySelectorAll(\"button\").forEach((b) => {\n      b.addEventListener(\"click\", () => {\n"
          "        const ok = b.dataset.ok === \"1\";\n"
          "        document.getElementById(\"result\").textContent = ok ? \"答對了！\" : \"再想想看！\";\n      });\n    });\n")
    return (f"做一個{cn}的選擇題小測驗網頁，選完會顯示對錯", doc("小測驗", css, body, js),
            "每個選項用 data-ok 標記是不是正確答案，點擊時讀取 dataset.ok 判斷，再把結果顯示在下方。")


def h_progress(rng):
    cn, c, light = rng.choice(COLORS)
    css = (f"    body {{ font-family: sans-serif; max-width: 500px; margin: 60px auto; background: {light}; }}\n"
           "    .bar { background: #ddd; border-radius: 999px; height: 24px; overflow: hidden; }\n"
           f"    .fill {{ background: {c}; height: 100%; width: 0%; transition: width .3s; }}\n"
           "    button { margin-top: 12px; padding: 8px 16px; cursor: pointer; }\n")
    body = ("  <h1>進度條</h1>\n  <div class=\"bar\"><div class=\"fill\" id=\"fill\"></div></div>\n  <p id=\"label\">0%</p>\n"
            "  <button id=\"add\">增加 10%</button>\n")
    js = ("    let percent = 0;\n    document.getElementById(\"add\").addEventListener(\"click\", () => {\n"
          "      percent = Math.min(100, percent + 10);\n      document.getElementById(\"fill\").style.width = percent + \"%\";\n"
          "      document.getElementById(\"label\").textContent = percent + \"%\";\n    });\n")
    return (f"做一個{cn}的進度條網頁，按按鈕會增加進度", doc("進度條", css, body, js),
            "外層 .bar 是灰色底，內層 .fill 用 width 百分比表示進度；按鈕每次加 10%，用 Math.min 限制最多 100%。")


HTML_EXTRA = [h_login, h_profile, h_pricing, h_faq, h_gallery, h_stopwatch, h_quiz, h_progress]
