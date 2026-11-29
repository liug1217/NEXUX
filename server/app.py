"""NEXUXAI 平台後端（帳號、個人資料、頭像；之後的聊天室、邀請、會議也加在這裡）。

啟動：python -m uvicorn server.app:app --host 127.0.0.1 --port 8791
環境變數：
  NEXUX_ALLOWED_ORIGINS  允許的前端網址（逗號分隔），預設含 https://ai.nexuxai.net 與本機 8790
  NEXUX_COOKIE_SECURE    1（預設）= Cookie 加 Secure；本機 http 測試時瀏覽器對 127.0.0.1 也接受
  NEXUX_DATA_DIR         資料庫與頭像位置，預設 server/data/
所有 API 都在後端檢查登入與權限；改變資料的請求另外檢查 CSRF token 與 Origin。
"""
from __future__ import annotations

import re

import asyncio

from fastapi import Depends, FastAPI, File, HTTPException, Request, Response, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from . import security as sec
from .avatars import MAX_BYTES, AvatarError, avatar_path, delete_avatar, save_avatar
from .db import connect, migrate
from .deps import avatar_url, client_ip, current, current_write, err, norm
from .realtime import HUB
from .rooms import presence_changed, router as rooms_router, run_ai_job
from .ai import WORKER

app = FastAPI(title="NEXUXAI Platform API", docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(CORSMiddleware, allow_origins=sorted(sec.ALLOWED_ORIGINS), allow_credentials=True,
                   allow_methods=["GET", "POST", "PATCH", "DELETE"], allow_headers=["Content-Type", "X-CSRF-Token"])


@app.on_event("startup")
async def _startup():
    migrate()
    HUB.bind(asyncio.get_running_loop())
    WORKER.start(run_ai_job)


app.include_router(rooms_router)


# ---------- 驗證規則（前端也有一份相同規則，後端一定再檢查） ----------
USERNAME_RE = re.compile(r"^[A-Za-z0-9_.-]{3,32}$")
PUBLIC_ID_RE = re.compile(r"^[a-z][a-z0-9_]{3,19}$")
RESERVED_IDS = {"admin", "administrator", "root", "system", "support", "nexux", "nexuxai", "official", "help", "staff", "moderator", "null", "undefined"}


def check_username(u: str) -> str | None:
    if not USERNAME_RE.match(u or ""):
        return "帳號名稱需為 3～32 個字元，只能用英文字母、數字、底線、點或連字號"
    return None


def check_public_id(pid: str) -> str | None:
    p = norm(pid)
    if not PUBLIC_ID_RE.match(p):
        return "ID 需為 4～20 個字元，以英文小寫字母開頭，只能用小寫字母、數字與底線"
    if p in RESERVED_IDS:
        return "這個 ID 是保留字，請換一個"
    return None


def check_password(pw: str) -> str | None:
    if not isinstance(pw, str) or len(pw) < 8:
        return "密碼至少 8 個字元"
    if len(pw) > 128:
        return "密碼最多 128 個字元"
    return None


def user_public(row) -> dict:
    return {"username": row["username"], "public_id": row["public_id"], "avatar_url": f"/api/avatars/{row['avatar_file']}" if row["avatar_file"] else None,
            "created_at": row["created_at"], "updated_at": row["updated_at"], "status": row["status"]}


def set_cookie(resp: Response, token: str) -> None:
    resp.set_cookie(sec.SESSION_COOKIE, token, max_age=sec.SESSION_TTL, httponly=True, secure=sec.COOKIE_SECURE, samesite="lax", path="/")


def origin_ok(req: Request) -> None:
    o = req.headers.get("origin")
    if o and o not in sec.ALLOWED_ORIGINS:
        err(403, "不允許的來源")


# ---------- API：帳號 ----------
class RegisterIn(BaseModel):
    username: str
    password: str
    public_id: str


class LoginIn(BaseModel):
    username: str
    password: str


@app.get("/api/health")
def health():
    return {"ok": True}


@app.get("/api/users/check-id")
def check_id(id: str = ""):
    e = check_public_id(id)
    if e:
        return {"available": False, "reason": e}
    taken = connect().execute("SELECT 1 FROM users WHERE public_id_norm = ?", (norm(id),)).fetchone()
    return {"available": not taken, "reason": "這個 ID 已經有人使用" if taken else ""}


@app.post("/api/auth/register")
def register(body: RegisterIn, req: Request, resp: Response):
    origin_ok(req)
    ip = client_ip(req)
    if not sec.LIMITER.hit(f"reg:{ip}", 5, 3600):
        err(429, "註冊太頻繁，請稍後再試")
    for e in (check_username(body.username), check_password(body.password), check_public_id(body.public_id)):
        if e:
            err(400, e)
    conn, t = connect(), sec.now()
    pw_hash = sec.hash_password(body.password)
    try:
        conn.execute("BEGIN IMMEDIATE")
        if conn.execute("SELECT 1 FROM users WHERE username_norm = ?", (norm(body.username),)).fetchone():
            conn.execute("ROLLBACK"); err(409, "這個帳號名稱已經被註冊")
        if conn.execute("SELECT 1 FROM users WHERE public_id_norm = ?", (norm(body.public_id),)).fetchone():
            conn.execute("ROLLBACK"); err(409, "這個 ID 已經有人使用")
        cur = conn.execute("""INSERT INTO users (username, username_norm, public_id, public_id_norm, password_hash, created_at, updated_at)
                              VALUES (?,?,?,?,?,?,?)""", (body.username, norm(body.username), norm(body.public_id), norm(body.public_id), pw_hash, t, t))
        conn.execute("COMMIT")
    except HTTPException:
        raise
    except Exception as e:  # 唯一索引衝突等
        try: conn.execute("ROLLBACK")
        except Exception: pass
        if "UNIQUE" in str(e):
            err(409, "帳號名稱或 ID 已經被使用")
        raise
    token, csrf = sec.create_session(cur.lastrowid, req.headers.get("user-agent", ""), ip)
    set_cookie(resp, token)
    row = conn.execute("SELECT * FROM users WHERE id = ?", (cur.lastrowid,)).fetchone()
    return {"user": user_public(row), "csrf": csrf}


@app.post("/api/auth/login")
def login(body: LoginIn, req: Request, resp: Response):
    origin_ok(req)
    ip, uname = client_ip(req), norm(body.username)
    if sec.LIMITER.count(f"loginfail:{ip}", 300) >= 10 or sec.LIMITER.count(f"loginfail:u:{uname}", 300) >= 5:
        err(429, "登入失敗次數太多，請 5 分鐘後再試")
    row = connect().execute("SELECT * FROM users WHERE username_norm = ?", (uname,)).fetchone()
    ok = sec.verify_password(row["password_hash"] if row else sec.DUMMY_HASH, body.password or "") and row is not None
    if not ok or row["status"] != "active":
        sec.LIMITER.hit(f"loginfail:{ip}", 10_000, 300); sec.LIMITER.hit(f"loginfail:u:{uname}", 10_000, 300)
        err(401, "帳號名稱或密碼錯誤")
    sec.LIMITER.reset(f"loginfail:u:{uname}")
    if sec.PH.check_needs_rehash(row["password_hash"]):
        connect().execute("UPDATE users SET password_hash = ? WHERE id = ?", (sec.hash_password(body.password), row["id"]))
    token, csrf = sec.create_session(row["id"], req.headers.get("user-agent", ""), ip)
    set_cookie(resp, token)
    return {"user": user_public(row), "csrf": csrf}


@app.post("/api/auth/logout")
def logout(req: Request, resp: Response, s=Depends(current_write)):
    sec.delete_session(req.cookies.get(sec.SESSION_COOKIE))
    HUB.close_session(s["id"])
    resp.delete_cookie(sec.SESSION_COOKIE, path="/")
    return {"ok": True}


@app.get("/api/auth/me")
def me(s=Depends(current)):
    row = connect().execute("SELECT * FROM users WHERE id = ?", (s["user_id"],)).fetchone()
    return {"user": user_public(row), "csrf": s["csrf_token"]}


# ---------- API：使用者查詢（給邀請用） ----------
@app.get("/api/users/lookup")
def lookup(id: str = "", req: Request = None, s=Depends(current)):
    if not sec.LIMITER.hit(f"lookup:{s['user_id']}", 60, 60):
        err(429, "查詢太頻繁，請稍後再試")
    if check_public_id(id):
        err(404, "找不到這個 ID")
    row = connect().execute("SELECT username, public_id, avatar_file FROM users WHERE public_id_norm = ? AND status = 'active'", (norm(id),)).fetchone()
    if not row:
        err(404, "找不到這個 ID")
    return {"username": row["username"], "public_id": row["public_id"], "avatar_url": f"/api/avatars/{row['avatar_file']}" if row["avatar_file"] else None}


# ---------- API：頭像 ----------
@app.post("/api/me/avatar")
async def upload_avatar(file: UploadFile = File(...), s=Depends(current_write)):
    data = await file.read(MAX_BYTES + 1)
    try:
        name = save_avatar(data)
    except AvatarError as e:
        err(400, str(e))
    conn = connect()
    old = conn.execute("SELECT avatar_file FROM users WHERE id = ?", (s["user_id"],)).fetchone()["avatar_file"]
    conn.execute("UPDATE users SET avatar_file = ?, updated_at = ? WHERE id = ?", (name, sec.now(), s["user_id"]))
    delete_avatar(old)
    row = conn.execute("SELECT * FROM users WHERE id = ?", (s["user_id"],)).fetchone()
    return {"user": user_public(row)}


@app.delete("/api/me/avatar")
def remove_avatar(s=Depends(current_write)):
    conn = connect()
    old = conn.execute("SELECT avatar_file FROM users WHERE id = ?", (s["user_id"],)).fetchone()["avatar_file"]
    conn.execute("UPDATE users SET avatar_file = NULL, updated_at = ? WHERE id = ?", (sec.now(), s["user_id"]))
    delete_avatar(old)
    row = conn.execute("SELECT * FROM users WHERE id = ?", (s["user_id"],)).fetchone()
    return {"user": user_public(row)}


@app.get("/api/avatars/{name}")
def get_avatar(name: str):
    p = avatar_path(name)
    if not p:
        err(404, "找不到頭像")
    return FileResponse(p, media_type="image/webp", headers={"Cache-Control": "public, max-age=86400", "X-Content-Type-Options": "nosniff"})


# ---------- 即時通訊 ----------
@app.post("/api/ws-ticket")
def ws_ticket(s=Depends(current_write)):
    return {"ticket": sec.TICKETS.issue(s["id"]), "expires_in": sec.TICKETS.TTL}



@app.websocket("/api/ws")
async def ws_endpoint(ws: WebSocket):
    # 瀏覽器一定會帶 Origin；不在允許清單就拒絕（防止其他網站借用登入 Cookie 開連線）
    if ws.headers.get("origin") not in sec.ALLOWED_ORIGINS:
        await ws.close(code=1008); return
    ticket_sid = sec.TICKETS.redeem(ws.query_params.get("ticket"))
    if ticket_sid:
        s = await run_in_threadpool(sec.get_session_by_id, ticket_sid)
    else:
        s = await run_in_threadpool(sec.get_session, ws.cookies.get(sec.SESSION_COOKIE))
    if not s:
        await ws.close(code=4401); return
    await ws.accept()
    uid = s["user_id"]
    was_online = HUB.online(uid)
    HUB.add(uid, ws, s["id"])
    if not was_online:
        await run_in_threadpool(presence_changed, uid)
    try:
        await ws.send_json({"type": "hello"})
        while True:
            msg = await ws.receive_text()
            if msg == "ping":
                await ws.send_text("pong")
    except WebSocketDisconnect:
        pass
    finally:
        HUB.remove(uid, ws)
        if not HUB.online(uid):
            try:
                await run_in_threadpool(presence_changed, uid)
            except Exception:
                pass


@app.exception_handler(HTTPException)
async def _http_err(req: Request, exc: HTTPException):
    return JSONResponse({"error": exc.detail}, status_code=exc.status_code)
