"""WebSocket 即時推送：每位使用者可以有多個連線（多個分頁、手機＋電腦）。

API 處理函式在執行緒池裡跑，透過 push() 把事件丟回事件迴圈送出。
只推送給後端判斷有權限的使用者（呼叫端負責算出名單）。
"""
from __future__ import annotations

import asyncio
import json
from collections import defaultdict

from fastapi import WebSocket


class Hub:
    def __init__(self):
        self.conns: dict[int, dict[WebSocket, str]] = defaultdict(dict)   # user_id → {ws: session_id}
        self.loop: asyncio.AbstractEventLoop | None = None

    def bind(self, loop):
        self.loop = loop

    def add(self, uid: int, ws: WebSocket, sid: str):
        self.conns[uid][ws] = sid

    def remove(self, uid: int, ws: WebSocket):
        self.conns.get(uid, {}).pop(ws, None)
        if uid in self.conns and not self.conns[uid]:
            del self.conns[uid]

    def online(self, uid: int) -> bool:
        return bool(self.conns.get(uid))

    async def _send(self, uid: int, data: str):
        for ws in list(self.conns.get(uid, {})):
            try:
                await ws.send_text(data)
            except Exception:
                self.remove(uid, ws)

    async def _close_session(self, sid: str):
        for uid, m in list(self.conns.items()):
            for ws, s in list(m.items()):
                if s == sid:
                    self.remove(uid, ws)
                    try:
                        await ws.close(code=4401)
                    except Exception:
                        pass

    def _run(self, coro):
        if not self.loop:
            coro.close(); return
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is self.loop:
            self.loop.create_task(coro)
        else:
            asyncio.run_coroutine_threadsafe(coro, self.loop)

    def push(self, user_ids, event: dict):
        data = json.dumps(event, ensure_ascii=False)
        for uid in set(user_ids):
            if uid in self.conns:
                self._run(self._send(uid, data))

    def close_session(self, sid: str):
        self._run(self._close_session(sid))


HUB = Hub()
