"""密碼雜湊、Session、CSRF、來源檢查、頻率限制。

- 密碼：Argon2id（argon2-cffi，time_cost=3、memory_cost=64 MiB、parallelism=4，高於 OWASP 最低建議 m=19 MiB/t=2）。
- Session：隨機 32 位元組 token 放在 HttpOnly Cookie；資料庫只存 token 的 SHA-256。閒置 7 天或建立 30 天後失效。
- CSRF：每個 Session 一組 token，改變資料的請求要帶 X-CSRF-Token，且 Origin 必須在允許清單內。
- 頻率限制：記憶體滑動視窗（單一程序部署適用）。
"""
from __future__ import annotations

import hashlib
import hmac
import os
import secrets
import threading
import time
from collections import defaultdict, deque

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError

from .db import connect

PH = PasswordHasher(time_cost=3, memory_cost=65536, parallelism=4, hash_len=32, salt_len=16)
SESSION_COOKIE = "nx_session"
SESSION_TTL = 30 * 86400
SESSION_IDLE = 7 * 86400
COOKIE_SECURE = os.environ.get("NEXUX_COOKIE_SECURE", "1") != "0"
ALLOWED_ORIGINS = {o.strip() for o in os.environ.get(
    "NEXUX_ALLOWED_ORIGINS", "https://ai.nexuxai.net,https://node-1.tailfdfee1.ts.net,http://127.0.0.1:8790,http://localhost:8790").split(",") if o.strip()}
DUMMY_HASH = PH.hash("nexuxai-dummy-password")   # 帳號不存在時也做一次驗證，避免用回應時間猜帳號


def hash_password(pw: str) -> str:
    return PH.hash(pw)


def verify_password(stored: str, pw: str) -> bool:
    try:
        return PH.verify(stored, pw)
    except (VerifyMismatchError, VerificationError, InvalidHashError):
        return False


def now() -> int:
    return int(time.time())


def _h(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def create_session(user_id: int, ua: str, ip: str) -> tuple[str, str]:
    token, csrf = secrets.token_urlsafe(32), secrets.token_urlsafe(24)
    t = now()
    connect().execute("INSERT INTO sessions (id, user_id, csrf_token, created_at, last_seen, expires_at, user_agent, ip) VALUES (?,?,?,?,?,?,?,?)",
                      (_h(token), user_id, csrf, t, t, t + SESSION_TTL, (ua or "")[:200], ip))
    return token, csrf


def get_session(token: str | None):
    if not token or len(token) > 100:
        return None
    return get_session_by_id(_h(token))


def get_session_by_id(sid: str):
    conn = connect()
    row = conn.execute("""SELECT s.id, s.user_id, s.csrf_token, s.last_seen, s.expires_at, u.status
                          FROM sessions s JOIN users u ON u.id = s.user_id WHERE s.id = ?""", (sid,)).fetchone()
    if not row:
        return None
    t = now()
    if row["expires_at"] < t or row["last_seen"] + SESSION_IDLE < t or row["status"] != "active":
        conn.execute("DELETE FROM sessions WHERE id = ?", (row["id"],))
        return None
    if t - row["last_seen"] > 300:
        conn.execute("UPDATE sessions SET last_seen = ? WHERE id = ?", (t, row["id"]))
    return row


def delete_session(token: str | None) -> None:
    if token:
        connect().execute("DELETE FROM sessions WHERE id = ?", (_h(token),))


def check_csrf(session_row, header_token: str | None, origin: str | None) -> bool:
    if origin and origin not in ALLOWED_ORIGINS:
        return False
    return bool(header_token) and hmac.compare_digest(session_row["csrf_token"], header_token)


class WsTickets:
    """WebSocket 一次性票證：正式網站的 API 經 Vercel 轉送（Cookie 屬於 ai.nexuxai.net），
    但 Vercel 不能轉送 WebSocket，所以先用 Cookie＋CSRF 換一張 60 秒、只能用一次的票證，再直接連到模型主機。"""

    TTL = 60

    def __init__(self):
        self.items: dict[str, tuple[str, float]] = {}
        self.lock = threading.Lock()

    def issue(self, session_id: str) -> str:
        t = secrets.token_urlsafe(32)
        with self.lock:
            now_ = time.monotonic()
            for k in [k for k, (_, exp) in self.items.items() if exp < now_]:
                del self.items[k]
            self.items[t] = (session_id, now_ + self.TTL)
        return t

    def redeem(self, ticket: str | None) -> str | None:
        if not ticket or len(ticket) > 100:
            return None
        with self.lock:
            v = self.items.pop(ticket, None)
        return v[0] if v and v[1] >= time.monotonic() else None


TICKETS = WsTickets()


class RateLimiter:
    def __init__(self):
        self.hits: dict[str, deque] = defaultdict(deque)
        self.lock = threading.Lock()

    def hit(self, key: str, limit: int, window: int) -> bool:
        """記一次；超過 limit 回傳 False。"""
        t = time.monotonic()
        with self.lock:
            q = self.hits[key]
            while q and q[0] <= t - window:
                q.popleft()
            if len(q) >= limit:
                return False
            q.append(t)
            return True

    def count(self, key: str, window: int) -> int:
        t = time.monotonic()
        with self.lock:
            q = self.hits[key]
            while q and q[0] <= t - window:
                q.popleft()
            return len(q)

    def reset(self, key: str) -> None:
        with self.lock:
            self.hits.pop(key, None)


LIMITER = RateLimiter()
