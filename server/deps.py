"""各 API 共用：錯誤、正規化、登入狀態、CSRF。"""
from __future__ import annotations

import unicodedata

from fastapi import HTTPException, Request

from . import security as sec


def err(status: int, msg: str):
    raise HTTPException(status_code=status, detail=msg)


def norm(s: str) -> str:
    return unicodedata.normalize("NFKC", s or "").strip().lower()


def client_ip(req: Request) -> str:
    # 經過 Cloudflare Tunnel 時取 CF-Connecting-IP；本機直接連線取來源位址
    return req.headers.get("cf-connecting-ip") or (req.client.host if req.client else "?")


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
