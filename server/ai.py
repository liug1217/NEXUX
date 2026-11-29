"""聊天室裡的 AI 成員：使用本機模型伺服器（scripts/serve.py，8790 埠）產生回答。

- 只能加入內建的 AI 成員（名稱、使用的模型由伺服器決定，使用者不能指定任意模型）。
- 有人在聊天室發言時：有 @成員名稱 → 只有被點名的 AI 回答；沒有點名 → 聊天室裡的 AI 成員依序回答（最多 3 位）。
- 這台電腦只有一張 6GB 顯示卡，模型伺服器一次只處理一個請求 → 所有聊天室共用一個佇列，依序產生，不假裝平行。
- 產生前推送「正在輸入」，產生完以 kind='ai' 的訊息寫入資料庫並即時推送。
"""
from __future__ import annotations

import json
import os
import queue
import threading
import time
import urllib.error
import urllib.request

MODEL_SERVER = os.environ.get("NEXUX_MODEL_SERVER", "http://127.0.0.1:8790")
MAX_AI_PER_ROOM = 6
MAX_REPLIERS = 3

# 與前端 NEXUX.html 的 BUILTIN 對應（key → 名稱、專長摘要、模型）
CATALOG = {
    "general-assistant": {"name": "通用人員", "sub": "General Assistant", "focus": "一般對話與整理重點", "model": "general"},
    "code-engineer": {"name": "程式人員", "sub": "Code Engineer", "focus": "程式撰寫與除錯", "model": "coder"},
    "security-engineer": {"name": "資安工程師", "sub": "Security Engineer", "focus": "網站與 API 安全", "model": "security"},
    "security-consultant": {"name": "資安顧問", "sub": "Security Consultant", "focus": "資安風險與防護建議", "model": "security"},
    "research-consultant": {"name": "研究顧問", "sub": "Research Consultant", "focus": "研究分析與證據評估", "model": "insight"},
    "science-consultant": {"name": "科學顧問", "sub": "Science Consultant", "focus": "科學原理", "model": "stem"},
    "mathematics-consultant": {"name": "數學顧問", "sub": "Mathematics Consultant", "focus": "數學計算與推理", "model": "stem"},
    "data-analyst": {"name": "資料分析師", "sub": "Data Analyst", "focus": "資料分析", "model": "insight"},
    "language-consultant": {"name": "語言顧問", "sub": "Language Consultant", "focus": "語言、翻譯與文字潤飾", "model": "lingua"},
}

_status = {"t": 0.0, "data": None}
_status_lock = threading.Lock()


def model_status() -> dict:
    """模型伺服器狀態（快取 15 秒）：{"online": bool, "loaded": {model_key: bool}}"""
    with _status_lock:
        if time.time() - _status["t"] < 15 and _status["data"] is not None:
            return _status["data"]
    try:
        with urllib.request.urlopen(MODEL_SERVER + "/api/info", timeout=4) as r:
            info = json.loads(r.read())
        data = {"online": True, "loaded": {m["key"]: bool(m.get("loaded")) for m in info.get("models", [])}}
    except Exception:
        data = {"online": False, "loaded": {}}
    with _status_lock:
        _status.update(t=time.time(), data=data)
    return data


def member_online(key: str) -> bool:
    st = model_status()
    m = CATALOG.get(key)
    return bool(m and st["online"] and st["loaded"].get(m["model"]))


def call_model(model: str, text: str) -> tuple[str, str]:
    body = json.dumps({"history": [{"role": "user", "content": text}], "model": model, "max_new_tokens": 300,
                       "temperature": 0.7, "top_p": 0.9, "top_k": 40}).encode()
    req = urllib.request.Request(MODEL_SERVER + "/api/chat", data=body, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=240) as r:
        d = json.loads(r.read())
    return (d.get("reply") or "").strip(), d.get("model") or model


def pick_repliers(text: str, room_ai: list[dict]) -> list[dict]:
    named = [a for a in room_ai if "@" + a["name"] in text]
    return named if named else room_ai[:MAX_REPLIERS]


class Worker:
    """單一背景執行緒依序處理所有聊天室的 AI 回答。"""

    def __init__(self):
        self.q: queue.Queue = queue.Queue(maxsize=200)
        self.thread: threading.Thread | None = None
        self.handler = None      # rooms.py 設定：handler(job) 實際執行

    def start(self, handler):
        self.handler = handler
        if not self.thread:
            self.thread = threading.Thread(target=self._run, name="nexux-ai-worker", daemon=True)
            self.thread.start()

    def submit(self, job: dict) -> bool:
        try:
            self.q.put_nowait(job); return True
        except queue.Full:
            return False

    def pending(self) -> int:
        return self.q.qsize()

    def _run(self):
        while True:
            job = self.q.get()
            try:
                if self.handler:
                    self.handler(job)
            except Exception:
                pass
            finally:
                self.q.task_done()


WORKER = Worker()
