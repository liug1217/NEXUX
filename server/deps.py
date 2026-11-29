"""各 API 共用：錯誤、正規化、登入狀態、CSRF。"""
from __future__ import annotations

import unicodedata

from fastapi import HTTPException, Request

from . import security as sec


def err(status: int, msg: str):
    raise HTTPException(status_code=status, detail=msg)


def norm(s: str) -> str:
    return unicodedata.normalize("NFKC", s or "").strip().lower()


LOOPBACK = {"127.0.0.1", "::1"}


def client_ip(req) -> str:
    """真正的使用者 IP（頻率限制用）。

    只有連線來自本機代理（Tailscale Funnel）時才相信轉送標頭；
    Vercel 轉送會覆寫 X-Forwarded-For 的第一個位址為使用者 IP，使用者無法偽造。
    """
    host = req.client.host if req.client else "?"
    if host not in LOOPBACK:
        return host
    h = req.headers
    if h.get("x-vercel-forwarded-for"):
        return h["x-vercel-forwarded-for"].split(",")[0].strip()
    if h.get("x-forwarded-for"):
        return h["x-forwarded-for"].split(",")[0].strip()
    return host


def avatar_url(name: str | None) -> str | None:
    return f"/api/avatars/{name}" if name else None


def current(req: Request):
    s = sec.get_session(req.cookies.get(sec.SESSION_COOKIE))
    if not s:
        err(401, "請先登入")
    return s


def current_write(req: Request):
    s = current(req)
    if not sec.check_csrf(s, req.headers.get("x-csrf-token"), req.headers.get("origin")):
        err(403, "安全驗證失敗，請重新整理頁面後再試")
    return s
