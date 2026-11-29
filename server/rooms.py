"""多人聊天室、成員權限、ID 邀請、訊息、通知。

權限（每個 API 都在後端檢查）：
  owner  建立者：改名、刪除聊天室、設定管理員、移除任何人、邀請
  admin  管理員：邀請、取消邀請、移除一般成員
  member 一般成員：看訊息、發訊息、離開
不是成員的人一律回 404（不透露聊天室是否存在）。
邀請狀態：pending → accepted / rejected / cancelled / expired（7 天沒回覆自動過期）。
"""
from __future__ import annotations

import io
import json
import re
import secrets

from fastapi import APIRouter, Depends, Response
from pydantic import BaseModel

from . import security as sec
from .db import connect
from .deps import avatar_url, current, current_write, err, norm
from .realtime import HUB
from . import ai as AI

router = APIRouter(prefix="/api")
MAX_MEMBERS = 20
INVITE_TTL = 7 * 86400
REINVITE_COOLDOWN = 86400
MAX_MSG = 4000
RANK = {"owner": 3, "admin": 2, "member": 1}
ROOM_ID_RE = re.compile(r"^[A-Za-z0-9_-]{8,24}$")
CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
CODE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"     # 去掉容易看錯的 0 O 1 I
PUBLIC_URL = "https://ai.nexuxai.net"


def new_code(conn) -> str:
    while True:
        c = "".join(secrets.choice(CODE_ALPHABET) for _ in range(8))
        if not conn.execute("SELECT 1 FROM rooms WHERE join_code = ?", (c,)).fetchone():
            return c


def norm_code(c: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", (c or "").upper())


# ---------- 共用 ----------
def clean_name(name: str) -> str:
    n = CTRL_RE.sub("", (name or "")).strip()
    if not 1 <= len(n) <= 40:
        err(400, "聊天室名稱需為 1～40 個字")
    return n


def role_of(conn, rid: str, uid: int) -> str | None:
    if not ROOM_ID_RE.match(rid or ""):
        return None
    r = conn.execute("SELECT role FROM room_members WHERE room_id = ? AND user_id = ?", (rid, uid)).fetchone()
    return r["role"] if r else None


def need(conn, rid: str, uid: int, min_role: str = "member") -> str:
    role = role_of(conn, rid, uid)
    if not role:
        err(404, "找不到聊天室")
    if RANK[role] < RANK[min_role]:
        err(403, "你沒有這個權限")
    return role


def invite_role(conn, rid: str) -> str:
    """共享對話（kind=conv）所有成員都能邀請別人；一般聊天室要管理員以上。"""
    r = conn.execute("SELECT kind FROM rooms WHERE id = ?", (rid,)).fetchone()
    return "member" if r and r["kind"] == "conv" else "admin"


def member_ids(conn, rid: str) -> list[int]:
    return [r["user_id"] for r in conn.execute("SELECT user_id FROM room_members WHERE room_id = ?", (rid,))]


def user_by_pid(conn, pid: str):
    return conn.execute("SELECT id, username, public_id, avatar_file FROM users WHERE public_id_norm = ? AND status = 'active'", (norm(pid),)).fetchone()


def person(row) -> dict:
    return {"username": row["username"], "public_id": row["public_id"], "avatar_url": avatar_url(row["avatar_file"])}


def expire_invites(conn) -> None:
    t = sec.now()
    conn.execute("UPDATE invitations SET status = 'expired', responded_at = ? WHERE status = 'pending' AND expires_at < ?", (t, t))


def msg_out(row) -> dict:
    sender = {"username": row["username"], "public_id": row["public_id"], "avatar_url": avatar_url(row["avatar_file"])} if row["username"] else None
    data = None
    if row["data"]:
        try:
            data = json.loads(row["data"])
        except ValueError:
            data = None
    return {"id": row["id"], "room_id": row["room_id"], "kind": row["kind"], "sender": sender, "ai_member": row["ai_member"],
            "content": row["content"], "created_at": row["created_at"], "data": data, "client_id": row["client_id"]}


MSG_SELECT = """SELECT m.*, u.username, u.public_id, u.avatar_file FROM messages m LEFT JOIN users u ON u.id = m.user_id"""


def add_message(conn, rid: str, kind: str, content: str, user_id: int | None = None, ai_member: str | None = None,
                data: str | None = None, client_id: str | None = None) -> dict:
    cur = conn.execute("INSERT INTO messages (room_id, kind, user_id, ai_member, content, created_at, data, client_id) VALUES (?,?,?,?,?,?,?,?)",
                       (rid, kind, user_id, ai_member, content, sec.now(), data, client_id))
    conn.execute("UPDATE rooms SET updated_at = ? WHERE id = ?", (sec.now(), rid))
    return msg_out(conn.execute(MSG_SELECT + " WHERE m.id = ?", (cur.lastrowid,)).fetchone())


def notify(conn, uid: int, kind: str, body: dict) -> None:
    cur = conn.execute("INSERT INTO notifications (user_id, kind, body, created_at) VALUES (?,?,?,?)", (uid, kind, json.dumps(body, ensure_ascii=False), sec.now()))
    HUB.push([uid], {"type": "notification", "notification": {"id": cur.lastrowid, "kind": kind, "body": body, "read": False, "created_at": sec.now()}})


def room_out(conn, rid: str, uid: int) -> dict:
    room = conn.execute("SELECT * FROM rooms WHERE id = ?", (rid,)).fetchone()
    my_role = role_of(conn, rid, uid)
    members = [{**person(r), "role": r["role"], "joined_at": r["joined_at"], "online": HUB.online(r["user_id"])} for r in conn.execute(
        """SELECT u.id AS user_id, u.username, u.public_id, u.avatar_file, rm.role, rm.joined_at FROM room_members rm JOIN users u ON u.id = rm.user_id
           WHERE rm.room_id = ? ORDER BY CASE rm.role WHEN 'owner' THEN 0 WHEN 'admin' THEN 1 ELSE 2 END, rm.joined_at""", (rid,))]
    st = AI.model_status()
    ai_members = [{"key": r["ai_key"], **{k: AI.CATALOG[r["ai_key"]][k] for k in ("name", "sub")},
                   "online": bool(st["online"] and st["loaded"].get(AI.CATALOG[r["ai_key"]]["model"]))}
                  for r in conn.execute("SELECT ai_key FROM room_ai WHERE room_id = ? ORDER BY added_at", (rid,)) if r["ai_key"] in AI.CATALOG]
    out = {"id": rid, "kind": room["kind"], "name": room["name"], "created_at": room["created_at"], "updated_at": room["updated_at"], "my_role": my_role,
           "members": members, "ai_members": ai_members, "model_server_online": st["online"]}
    if RANK.get(my_role, 0) >= RANK["admin"] or (my_role and room["kind"] == "conv"):
        if not room["join_code"]:
            conn.execute("UPDATE rooms SET join_code = ? WHERE id = ?", (new_code(conn), rid))
            room = conn.execute("SELECT * FROM rooms WHERE id = ?", (rid,)).fetchone()
        out["join_code"] = room["join_code"]
        expire_invites(conn)
        out["pending_invitations"] = [{"id": r["id"], "invitee": person(r), "created_at": r["created_at"], "expires_at": r["expires_at"]} for r in conn.execute(
            """SELECT i.id, i.created_at, i.expires_at, u.username, u.public_id, u.avatar_file FROM invitations i JOIN users u ON u.id = i.invitee_id
               WHERE i.room_id = ? AND i.status = 'pending' ORDER BY i.id""", (rid,))]
    return out


def broadcast_room(conn, rid: str, extra_users=()) -> None:
    """成員變動後，把最新的聊天室資料推給每位成員（每人看到的權限欄位不同）。"""
    for uid in set(member_ids(conn, rid)) | set(extra_users):
        if role_of(conn, rid, uid):
            HUB.push([uid], {"type": "room.updated", "room": room_out(conn, rid, uid)})


def presence_changed(uid: int) -> None:
    """有人上線或離線：把他所在的聊天室最新資料（含上線狀態）推給成員。"""
    conn = connect()
    for r in conn.execute("SELECT room_id FROM room_members WHERE user_id = ?", (uid,)).fetchall():
        broadcast_room(conn, r["room_id"])


def tx(conn):
    conn.execute("BEGIN IMMEDIATE")


# ---------- 聊天室 ----------
class RoomIn(BaseModel):
    name: str
    kind: str = "chat"          # chat = 聊天室；conv = 共享的 AI 對話（用一般對話畫面顯示）


@router.get("/rooms")
def list_rooms(s=Depends(current)):
    conn = connect()
    rows = conn.execute("""SELECT r.id, r.kind, r.name, r.updated_at, rm.role,
                                  (SELECT COUNT(*) FROM room_members x WHERE x.room_id = r.id) AS n,
                                  (SELECT content FROM messages m WHERE m.room_id = r.id ORDER BY m.id DESC LIMIT 1) AS last
                           FROM rooms r JOIN room_members rm ON rm.room_id = r.id AND rm.user_id = ?
                           ORDER BY r.updated_at DESC""", (s["user_id"],)).fetchall()
    return {"rooms": [{"id": r["id"], "kind": r["kind"], "name": r["name"], "updated_at": r["updated_at"], "my_role": r["role"], "member_count": r["n"],
                       "last_message": (r["last"] or "")[:80]} for r in rows]}


@router.post("/rooms")
def create_room(body: RoomIn, s=Depends(current_write)):
    if not sec.LIMITER.hit(f"room:{s['user_id']}", 10, 3600):
        err(429, "建立聊天室太頻繁，請稍後再試")
    name, conn, t = clean_name(body.name), connect(), sec.now()
    rid = secrets.token_urlsafe(9)
    tx(conn)
    kind = body.kind if body.kind in ("chat", "conv") else "chat"
    conn.execute("INSERT INTO rooms (id, name, owner_id, created_at, updated_at, join_code, kind) VALUES (?,?,?,?,?,?,?)", (rid, name, s["user_id"], t, t, new_code(conn), kind))
    conn.execute("INSERT INTO room_members (room_id, user_id, role, joined_at) VALUES (?,?,?,?)", (rid, s["user_id"], "owner", t))
    add_message(conn, rid, "system", "聊天室已建立" if kind == "chat" else "共享對話已建立")
    conn.execute("COMMIT")
    return {"room": room_out(conn, rid, s["user_id"])}


@router.get("/rooms/{rid}")
def get_room(rid: str, s=Depends(current)):
    conn = connect()
    need(conn, rid, s["user_id"])
    return {"room": room_out(conn, rid, s["user_id"])}


@router.patch("/rooms/{rid}")
def rename_room(rid: str, body: RoomIn, s=Depends(current_write)):
    conn = connect()
    need(conn, rid, s["user_id"], "owner")
    name = clean_name(body.name)
    conn.execute("UPDATE rooms SET name = ?, updated_at = ? WHERE id = ?", (name, sec.now(), rid))
    m = add_message(conn, rid, "system", f"聊天室名稱改為「{name}」")
    HUB.push(member_ids(conn, rid), {"type": "message.new", "message": m})
    broadcast_room(conn, rid)
    return {"room": room_out(conn, rid, s["user_id"])}


@router.delete("/rooms/{rid}")
def delete_room(rid: str, s=Depends(current_write)):
    conn = connect()
    need(conn, rid, s["user_id"], "owner")
    ids = member_ids(conn, rid)
    conn.execute("DELETE FROM rooms WHERE id = ?", (rid,))
    HUB.push(ids, {"type": "room.removed", "room_id": rid, "reason": "deleted"})
    return {"ok": True}


@router.post("/rooms/{rid}/leave")
def leave_room(rid: str, s=Depends(current_write)):
    conn, uid = connect(), s["user_id"]
    role = need(conn, rid, uid)
    me = conn.execute("SELECT username FROM users WHERE id = ?", (uid,)).fetchone()["username"]
    tx(conn)
    conn.execute("DELETE FROM room_members WHERE room_id = ? AND user_id = ?", (rid, uid))
    rest = conn.execute("""SELECT user_id, role FROM room_members WHERE room_id = ?
                           ORDER BY CASE role WHEN 'admin' THEN 0 ELSE 1 END, joined_at""", (rid,)).fetchall()
    if not rest:
        conn.execute("DELETE FROM rooms WHERE id = ?", (rid,))
        conn.execute("COMMIT")
        HUB.push([uid], {"type": "room.removed", "room_id": rid, "reason": "left"})
        return {"ok": True}
    msgs = [add_message(conn, rid, "system", f"{me} 離開了聊天室")]
    if role == "owner":   # 建立者離開：交給最早加入的管理員，沒有管理員就交給最早加入的成員
        new_owner = rest[0]["user_id"]
        conn.execute("UPDATE room_members SET role = 'owner' WHERE room_id = ? AND user_id = ?", (rid, new_owner))
        conn.execute("UPDATE rooms SET owner_id = ? WHERE id = ?", (new_owner, rid))
        name = conn.execute("SELECT username FROM users WHERE id = ?", (new_owner,)).fetchone()["username"]
        msgs.append(add_message(conn, rid, "system", f"{name} 成為新的建立者"))
    conn.execute("COMMIT")
    for m in msgs:
        HUB.push(member_ids(conn, rid), {"type": "message.new", "message": m})
    broadcast_room(conn, rid)
    HUB.push([uid], {"type": "room.removed", "room_id": rid, "reason": "left"})
    return {"ok": True}


# ---------- 加入代碼與 QR ----------
class JoinIn(BaseModel):
    code: str


@router.post("/rooms/join")
def join_by_code(body: JoinIn, s=Depends(current_write)):
    conn, uid = connect(), s["user_id"]
    if not sec.LIMITER.hit(f"join:{uid}", 10, 600):
        err(429, "嘗試太多次，請 10 分鐘後再試")
    code = norm_code(body.code)
    room = conn.execute("SELECT id FROM rooms WHERE join_code = ?", (code,)).fetchone() if len(code) == 8 else None
    if not room:
        err(404, "找不到這個聊天室代碼，可能打錯或已經重設")
    rid = room["id"]
    if role_of(conn, rid, uid):
        return {"room": room_out(conn, rid, uid), "already": True}
    tx(conn)
    try:
        if conn.execute("SELECT COUNT(*) FROM room_members WHERE room_id = ?", (rid,)).fetchone()[0] >= MAX_MEMBERS:
            err(409, "聊天室人數已滿")
        conn.execute("INSERT INTO room_members (room_id, user_id, role, joined_at) VALUES (?,?,?,?)", (rid, uid, "member", sec.now()))
        # 原本有待回覆的邀請就一起標成已接受
        conn.execute("UPDATE invitations SET status = 'accepted', responded_at = ? WHERE room_id = ? AND invitee_id = ? AND status = 'pending'", (sec.now(), rid, uid))
        name = conn.execute("SELECT username FROM users WHERE id = ?", (uid,)).fetchone()["username"]
        m = add_message(conn, rid, "system", f"{name} 用聊天室代碼加入了")
        conn.execute("COMMIT")
    except BaseException:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise
    HUB.push(member_ids(conn, rid), {"type": "message.new", "message": m})
    broadcast_room(conn, rid)
    return {"room": room_out(conn, rid, uid), "already": False}


@router.post("/rooms/{rid}/code/reset")
def reset_code(rid: str, s=Depends(current_write)):
    conn = connect()
    need(conn, rid, s["user_id"], "admin")
    conn.execute("UPDATE rooms SET join_code = ? WHERE id = ?", (new_code(conn), rid))
    broadcast_room(conn, rid)
    return {"room": room_out(conn, rid, s["user_id"])}


@router.get("/rooms/{rid}/qr.svg")
def room_qr(rid: str, base: str = "", s=Depends(current)):
    import qrcode
    import qrcode.image.svg
    conn = connect()
    need(conn, rid, s["user_id"], invite_role(conn, rid))
    code = room_out(conn, rid, s["user_id"])["join_code"]
    base = base if base in sec.ALLOWED_ORIGINS else PUBLIC_URL     # 只能產生指向自己網站的連結
    img = qrcode.make(f"{base}/?join={code}", image_factory=qrcode.image.svg.SvgPathImage, box_size=10, border=2)
    buf = io.BytesIO()
    img.save(buf)
    return Response(buf.getvalue(), media_type="image/svg+xml", headers={
        "Cache-Control": "private, no-store", "X-Content-Type-Options": "nosniff",
        "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'"})


# ---------- 成員管理 ----------
class RoleIn(BaseModel):
    role: str


@router.patch("/rooms/{rid}/members/{pid}")
def set_role(rid: str, pid: str, body: RoleIn, s=Depends(current_write)):
    conn = connect()
    need(conn, rid, s["user_id"], "owner")
    if body.role not in ("admin", "member"):
        err(400, "角色只能是管理員或一般成員")
    target = user_by_pid(conn, pid)
    trole = role_of(conn, rid, target["id"]) if target else None
    if not trole:
        err(404, "這個人不在聊天室裡")
    if trole == "owner":
        err(400, "不能變更建立者的角色")
    conn.execute("UPDATE room_members SET role = ? WHERE room_id = ? AND user_id = ?", (body.role, rid, target["id"]))
    m = add_message(conn, rid, "system", f"{target['username']} {'成為管理員' if body.role == 'admin' else '改為一般成員'}")
    HUB.push(member_ids(conn, rid), {"type": "message.new", "message": m})
    broadcast_room(conn, rid)
    return {"room": room_out(conn, rid, s["user_id"])}


@router.delete("/rooms/{rid}/members/{pid}")
def remove_member(rid: str, pid: str, s=Depends(current_write)):
    conn = connect()
    my_role = need(conn, rid, s["user_id"], "admin")
    target = user_by_pid(conn, pid)
    trole = role_of(conn, rid, target["id"]) if target else None
    if not trole:
        err(404, "這個人不在聊天室裡")
    if target["id"] == s["user_id"]:
        err(400, "要離開聊天室請用「離開」")
    if RANK[trole] >= RANK[my_role]:
        err(403, "你不能移除這位成員")
    conn.execute("DELETE FROM room_members WHERE room_id = ? AND user_id = ?", (rid, target["id"]))
    m = add_message(conn, rid, "system", f"{target['username']} 被移出聊天室")
    HUB.push(member_ids(conn, rid), {"type": "message.new", "message": m})
    broadcast_room(conn, rid)
    room_name = conn.execute("SELECT name FROM rooms WHERE id = ?", (rid,)).fetchone()["name"]
    HUB.push([target["id"]], {"type": "room.removed", "room_id": rid, "reason": "removed"})
    notify(conn, target["id"], "removed", {"room_name": room_name})
    return {"room": room_out(conn, rid, s["user_id"])}


# ---------- 訊息 ----------
class MsgIn(BaseModel):
    content: str


@router.get("/rooms/{rid}/messages")
def get_messages(rid: str, before: int = 0, after: int = 0, limit: int = 50, s=Depends(current)):
    conn = connect()
    need(conn, rid, s["user_id"])
    limit = max(1, min(limit, 200))
    q, args = MSG_SELECT + " WHERE m.room_id = ?", [rid]
    if after > 0:     # 補抓：從舊到新
        rows = conn.execute(q + " AND m.id > ? ORDER BY m.id LIMIT ?", (rid, after, limit)).fetchall()
        return {"messages": [msg_out(r) for r in rows], "has_more": len(rows) == limit}
    if before > 0:
        q += " AND m.id < ?"; args.append(before)
    rows = conn.execute(q + " ORDER BY m.id DESC LIMIT ?", (*args, limit)).fetchall()
    return {"messages": [msg_out(r) for r in reversed(rows)], "has_more": len(rows) == limit}


@router.post("/rooms/{rid}/messages")
def send_message(rid: str, body: MsgIn, s=Depends(current_write)):
    conn = connect()
    need(conn, rid, s["user_id"])
    text = CTRL_RE.sub("", body.content or "").strip()
    if not text:
        err(400, "訊息不能是空的")
    if len(text) > MAX_MSG:
        err(400, f"訊息最多 {MAX_MSG} 個字")
    if not sec.LIMITER.hit(f"msg:{s['user_id']}", 30, 60):
        err(429, "傳送太快了，請稍等一下")
    m = add_message(conn, rid, "user", text, user_id=s["user_id"])
    HUB.push(member_ids(conn, rid), {"type": "message.new", "message": m})
    room_ai = [{"key": r["ai_key"], **AI.CATALOG[r["ai_key"]]} for r in conn.execute(
        "SELECT ai_key FROM room_ai WHERE room_id = ? ORDER BY added_at", (rid,)) if r["ai_key"] in AI.CATALOG]
    queued = []
    for a in AI.pick_repliers(text, room_ai):
        if AI.WORKER.submit({"room_id": rid, "key": a["key"], "text": text, "message_id": m["id"]}):
            queued.append(a["name"])
    if queued:
        HUB.push(member_ids(conn, rid), {"type": "ai.queued", "room_id": rid, "names": queued})
    return {"message": m, "ai_queued": queued}


# ---------- 共享對話：同步一般對話裡的訊息（含發送者瀏覽器產生的 AI 回答） ----------
class SyncIn(BaseModel):
    client_id: str
    role: str                    # user / assistant
    content: str
    data: dict | None = None     # 前端顯示需要的欄位（成員、模型、任務卡…）


@router.post("/rooms/{rid}/sync")
def sync_message(rid: str, body: SyncIn, s=Depends(current_write)):
    conn, uid = connect(), s["user_id"]
    need(conn, rid, uid)
    if not sec.LIMITER.hit(f"sync:{uid}", 120, 60):
        err(429, "同步太頻繁，請稍等一下")
    cid = (body.client_id or "")[:64]
    if not cid or body.role not in ("user", "assistant"):
        err(400, "資料格式不正確")
    old = conn.execute(MSG_SELECT + " WHERE m.room_id = ? AND m.client_id = ?", (rid, cid)).fetchone()
    if old:                      # 重送：回傳原本那則（不重複寫入）
        return {"message": msg_out(old)}
    text = CTRL_RE.sub("", body.content or "").strip()
    if not text or len(text) > 20000:
        err(400, "訊息不能是空的，也不能超過 20,000 字")
    data = json.dumps(body.data or {}, ensure_ascii=False)
    if len(data) > 30000:
        err(400, "訊息資料太大")
    if body.role == "user":
        m = add_message(conn, rid, "user", text, user_id=uid, data=data, client_id=cid)
    else:                        # AI 回答：記錄是哪位使用者的瀏覽器送來的（user_id），名稱用成員名稱
        name = str((body.data or {}).get("memberName") or (body.data or {}).get("model") or "NEXUX-1")[:40]
        m = add_message(conn, rid, "ai", text, user_id=uid, ai_member=name, data=data, client_id=cid)
    HUB.push(member_ids(conn, rid), {"type": "message.new", "message": m})
    return {"message": m}


# ---------- 聊天室裡的 AI 成員 ----------
class AiIn(BaseModel):
    key: str


@router.get("/ai/catalog")
def ai_catalog(s=Depends(current)):
    st = AI.model_status()
    return {"model_server_online": st["online"], "members": [
        {"key": k, "name": v["name"], "sub": v["sub"], "focus": v["focus"], "online": bool(st["online"] and st["loaded"].get(v["model"]))}
        for k, v in AI.CATALOG.items()]}


@router.post("/rooms/{rid}/ai")
def add_ai(rid: str, body: AiIn, s=Depends(current_write)):
    conn = connect()
    need(conn, rid, s["user_id"])                       # 聊天室成員都可以調整 AI 成員
    if body.key not in AI.CATALOG:
        err(400, "沒有這位 AI 成員")
    if conn.execute("SELECT 1 FROM room_ai WHERE room_id = ? AND ai_key = ?", (rid, body.key)).fetchone():
        err(409, "這位 AI 成員已經在聊天室裡")
    if conn.execute("SELECT COUNT(*) FROM room_ai WHERE room_id = ?", (rid,)).fetchone()[0] >= AI.MAX_AI_PER_ROOM:
        err(409, f"一個聊天室最多 {AI.MAX_AI_PER_ROOM} 位 AI 成員")
    conn.execute("INSERT INTO room_ai (room_id, ai_key, added_by, added_at) VALUES (?,?,?,?)", (rid, body.key, s["user_id"], sec.now()))
    who = conn.execute("SELECT username FROM users WHERE id = ?", (s["user_id"],)).fetchone()["username"]
    m = add_message(conn, rid, "system", f"{who} 讓 AI 成員「{AI.CATALOG[body.key]['name']}」加入聊天室")
    HUB.push(member_ids(conn, rid), {"type": "message.new", "message": m})
    broadcast_room(conn, rid)
    return {"room": room_out(conn, rid, s["user_id"])}


@router.delete("/rooms/{rid}/ai/{key}")
def remove_ai(rid: str, key: str, s=Depends(current_write)):
    conn = connect()
    need(conn, rid, s["user_id"])
    if not conn.execute("SELECT 1 FROM room_ai WHERE room_id = ? AND ai_key = ?", (rid, key)).fetchone():
        err(404, "這位 AI 成員不在聊天室裡")
    conn.execute("DELETE FROM room_ai WHERE room_id = ? AND ai_key = ?", (rid, key))
    who = conn.execute("SELECT username FROM users WHERE id = ?", (s["user_id"],)).fetchone()["username"]
    m = add_message(conn, rid, "system", f"{who} 讓 AI 成員「{AI.CATALOG[key]['name']}」離開聊天室")
    HUB.push(member_ids(conn, rid), {"type": "message.new", "message": m})
    broadcast_room(conn, rid)
    return {"room": room_out(conn, rid, s["user_id"])}


def run_ai_job(job: dict) -> None:
    """背景執行緒：產生一位 AI 成員的回答（依序執行，一次一個）。"""
    conn, rid, key = connect(), job["room_id"], job["key"]
    if not conn.execute("SELECT 1 FROM room_ai WHERE room_id = ? AND ai_key = ?", (rid, key)).fetchone():
        return                                           # 排隊期間被移出聊天室或聊天室已刪除
    a = AI.CATALOG[key]
    HUB.push(member_ids(conn, rid), {"type": "ai.typing", "room_id": rid, "name": a["name"], "state": "start"})
    text = re.sub(r"@\S+", "", job["text"]).strip() or job["text"]
    prompt = f"{text}（請從{a['name']}的角度回答，著重{a['focus']}）"[:1500]
    try:
        reply, used = AI.call_model(a["model"], prompt)
        if not reply:
            raise ValueError("模型沒有產生內容")
        if used != a["model"]:
            reply += f"\n\n（{a['name']}的專屬模型尚未載入，暫由 {used} 回答）"
        if not conn.execute("SELECT 1 FROM rooms WHERE id = ?", (rid,)).fetchone():
            return
        m = add_message(conn, rid, "ai", reply[:MAX_MSG], ai_member=a["name"])
    except Exception:
        if not conn.execute("SELECT 1 FROM rooms WHERE id = ?", (rid,)).fetchone():
            return
        m = add_message(conn, rid, "system", f"{a['name']} 暫時無法回答（模型主機沒有回應）")
    finally:
        HUB.push(member_ids(conn, rid), {"type": "ai.typing", "room_id": rid, "name": a["name"], "state": "stop"})
    HUB.push(member_ids(conn, rid), {"type": "message.new", "message": m})


# ---------- 邀請 ----------
class InviteIn(BaseModel):
    public_id: str


def invite_out(r) -> dict:
    return {"id": r["id"], "room_id": r["room_id"], "room_name": r["room_name"], "status": r["status"], "created_at": r["created_at"],
            "expires_at": r["expires_at"], "responded_at": r["responded_at"],
            "inviter": {"username": r["inviter_name"], "public_id": r["inviter_pid"], "avatar_url": avatar_url(r["inviter_av"])},
            "invitee": {"username": r["invitee_name"], "public_id": r["invitee_pid"], "avatar_url": avatar_url(r["invitee_av"])}}


INV_SELECT = """SELECT i.*, r.name AS room_name, a.username AS inviter_name, a.public_id AS inviter_pid, a.avatar_file AS inviter_av,
                       b.username AS invitee_name, b.public_id AS invitee_pid, b.avatar_file AS invitee_av
                FROM invitations i JOIN rooms r ON r.id = i.room_id JOIN users a ON a.id = i.inviter_id JOIN users b ON b.id = i.invitee_id"""


@router.post("/rooms/{rid}/invitations")
def invite(rid: str, body: InviteIn, s=Depends(current_write)):
    conn, uid = connect(), s["user_id"]
    need(conn, rid, uid, invite_role(conn, rid))
    if not sec.LIMITER.hit(f"inv:{uid}", 20, 3600):
        err(429, "邀請太頻繁，請一小時後再試")
    target = user_by_pid(conn, body.public_id)
    if not target:
        err(404, "找不到這個 ID")
    if target["id"] == uid:
        err(400, "不能邀請自己")
    if role_of(conn, rid, target["id"]):
        err(409, "對方已經在聊天室裡")
    expire_invites(conn)
    tx(conn)
    try:
        if conn.execute("SELECT 1 FROM invitations WHERE room_id = ? AND invitee_id = ? AND status = 'pending'", (rid, target["id"])).fetchone():
            err(409, "已經邀請過了，等待對方回覆")
        if conn.execute("SELECT 1 FROM invitations WHERE room_id = ? AND invitee_id = ? AND status = 'rejected' AND responded_at > ?",
                        (rid, target["id"], sec.now() - REINVITE_COOLDOWN)).fetchone():
            err(429, "對方剛拒絕過邀請，24 小時後才能再邀請")
        n = conn.execute("SELECT (SELECT COUNT(*) FROM room_members WHERE room_id = ?) + (SELECT COUNT(*) FROM invitations WHERE room_id = ? AND status = 'pending')",
                         (rid, rid)).fetchone()[0]
        if n >= MAX_MEMBERS:
            err(409, f"聊天室最多 {MAX_MEMBERS} 人（含等待回覆的邀請）")
        t = sec.now()
        cur = conn.execute("INSERT INTO invitations (room_id, inviter_id, invitee_id, status, created_at, expires_at) VALUES (?,?,?,?,?,?)",
                           (rid, uid, target["id"], "pending", t, t + INVITE_TTL))
        conn.execute("COMMIT")
    except BaseException:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise
    inv = invite_out(conn.execute(INV_SELECT + " WHERE i.id = ?", (cur.lastrowid,)).fetchone())
    HUB.push([target["id"]], {"type": "invitation.new", "invitation": inv})
    notify(conn, target["id"], "invite_received", {"room_name": inv["room_name"], "from": inv["inviter"]["username"], "invitation_id": inv["id"]})
    broadcast_room(conn, rid)
    return {"invitation": inv}


@router.get("/invitations")
def list_invitations(s=Depends(current)):
    conn, uid = connect(), s["user_id"]
    expire_invites(conn)
    inc = conn.execute(INV_SELECT + " WHERE i.invitee_id = ? AND i.status = 'pending' ORDER BY i.id DESC", (uid,)).fetchall()
    out = conn.execute(INV_SELECT + " WHERE i.inviter_id = ? AND i.created_at > ? ORDER BY i.id DESC LIMIT 50", (uid, sec.now() - 30 * 86400)).fetchall()
    return {"incoming": [invite_out(r) for r in inc], "outgoing": [invite_out(r) for r in out]}


def _load_inv(conn, iid: int):
    expire_invites(conn)
    r = conn.execute(INV_SELECT + " WHERE i.id = ?", (iid,)).fetchone()
    if not r:
        err(404, "找不到這個邀請")
    return r


def _not_pending(r):
    err(409, {"accepted": "這個邀請已經接受了", "rejected": "這個邀請已經拒絕了", "cancelled": "這個邀請已經被取消", "expired": "這個邀請已經過期"}[r["status"]])


@router.post("/invitations/{iid}/accept")
def accept(iid: int, s=Depends(current_write)):
    conn, uid = connect(), s["user_id"]
    r = _load_inv(conn, iid)
    if r["invitee_id"] != uid:
        err(404, "找不到這個邀請")
    if r["status"] != "pending":
        _not_pending(r)
    rid = r["room_id"]
    tx(conn)
    try:
        cur = conn.execute("SELECT status FROM invitations WHERE id = ?", (iid,)).fetchone()
        if cur["status"] != "pending":
            err(409, "這個邀請的狀態已經改變，請重新整理")
        if conn.execute("SELECT COUNT(*) FROM room_members WHERE room_id = ?", (rid,)).fetchone()[0] >= MAX_MEMBERS:
            err(409, "聊天室人數已滿")
        t = sec.now()
        conn.execute("UPDATE invitations SET status = 'accepted', responded_at = ? WHERE id = ?", (t, iid))
        conn.execute("INSERT OR IGNORE INTO room_members (room_id, user_id, role, joined_at) VALUES (?,?,?,?)", (rid, uid, "member", t))
        m = add_message(conn, rid, "system", f"{r['invitee_name']} 加入了聊天室")
        conn.execute("COMMIT")
    except BaseException:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise
    HUB.push(member_ids(conn, rid), {"type": "message.new", "message": m})
    broadcast_room(conn, rid)
    HUB.push([uid], {"type": "invitation.updated", "invitation_id": iid, "status": "accepted"})
    notify(conn, r["inviter_id"], "invite_accepted", {"room_name": r["room_name"], "who": r["invitee_name"]})
    return {"room": room_out(conn, rid, uid)}


@router.post("/invitations/{iid}/reject")
def reject(iid: int, s=Depends(current_write)):
    conn, uid = connect(), s["user_id"]
    r = _load_inv(conn, iid)
    if r["invitee_id"] != uid:
        err(404, "找不到這個邀請")
    if r["status"] != "pending":
        _not_pending(r)
    conn.execute("UPDATE invitations SET status = 'rejected', responded_at = ? WHERE id = ? AND status = 'pending'", (sec.now(), iid))
    broadcast_room(conn, r["room_id"])
    HUB.push([uid], {"type": "invitation.updated", "invitation_id": iid, "status": "rejected"})
    notify(conn, r["inviter_id"], "invite_rejected", {"room_name": r["room_name"], "who": r["invitee_name"]})
    return {"ok": True}


@router.post("/invitations/{iid}/cancel")
def cancel(iid: int, s=Depends(current_write)):
    conn, uid = connect(), s["user_id"]
    r = _load_inv(conn, iid)
    role = role_of(conn, r["room_id"], uid)
    if r["inviter_id"] != uid and RANK.get(role, 0) < RANK["admin"]:
        err(404, "找不到這個邀請")
    if r["status"] != "pending":
        _not_pending(r)
    conn.execute("UPDATE invitations SET status = 'cancelled', responded_at = ? WHERE id = ? AND status = 'pending'", (sec.now(), iid))
    broadcast_room(conn, r["room_id"])
    HUB.push([r["invitee_id"]], {"type": "invitation.updated", "invitation_id": iid, "status": "cancelled"})
    return {"ok": True}


# ---------- 通知 ----------
@router.get("/notifications")
def list_notifications(s=Depends(current)):
    conn = connect()
    rows = conn.execute("SELECT * FROM notifications WHERE user_id = ? ORDER BY id DESC LIMIT 50", (s["user_id"],)).fetchall()
    # 收到邀請另外用「待回覆邀請」計數，這裡不重複算
    unread = conn.execute("SELECT COUNT(*) FROM notifications WHERE user_id = ? AND read_at IS NULL AND kind != 'invite_received'", (s["user_id"],)).fetchone()[0]
    return {"unread": unread, "notifications": [{"id": r["id"], "kind": r["kind"], "body": json.loads(r["body"]), "read": r["read_at"] is not None,
                                                  "created_at": r["created_at"]} for r in rows]}


@router.post("/notifications/read")
def read_notifications(s=Depends(current_write)):
    connect().execute("UPDATE notifications SET read_at = ? WHERE user_id = ? AND read_at IS NULL", (sec.now(), s["user_id"]))
    return {"ok": True}
