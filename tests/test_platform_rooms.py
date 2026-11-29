"""聊天室、邀請、權限、即時推送驗收測試（暫存資料夾，不碰正式資料庫）。"""
import os
import sqlite3
import tempfile

os.environ.setdefault("NEXUX_DATA_DIR", tempfile.mkdtemp(prefix="nx_rooms_test_"))
os.environ.setdefault("NEXUX_COOKIE_SECURE", "1")

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from server import db  # noqa: E402
from server import security as sec  # noqa: E402
from server.app import app  # noqa: E402

ORIGIN = "https://ai.nexuxai.net"


class U:
    """一位登入中的使用者（自己的 Cookie 與 CSRF）。"""

    def __init__(self, name):
        sec.LIMITER.hits.clear()
        self.c = TestClient(app, base_url="https://testserver")
        self.c.__enter__()
        self.c.headers["Origin"] = ORIGIN
        r = self.c.post("/api/auth/register", json={"username": name, "password": "password-123", "public_id": name + "_id"})
        assert r.status_code == 200, r.text
        self.pid = name + "_id"
        self.c.headers["X-CSRF-Token"] = r.json()["csrf"]

    def __getattr__(self, k):
        return getattr(self.c, k)


@pytest.fixture(scope="module")
def users():
    return {n: U(n) for n in ("rowner", "radmin", "rmem", "rout", "rspam")}


@pytest.fixture(autouse=True)
def _clear():
    sec.LIMITER.hits.clear()


def make_room(u, name="專案討論"):
    r = u.post("/api/rooms", json={"name": name})
    assert r.status_code == 200, r.text
    return r.json()["room"]["id"]


def invite_and_accept(owner, user, rid):
    inv = owner.post(f"/api/rooms/{rid}/invitations", json={"public_id": user.pid})
    assert inv.status_code == 200, inv.text
    r = user.post(f"/api/invitations/{inv.json()['invitation']['id']}/accept")
    assert r.status_code == 200, r.text


def test_create_invite_accept_and_chat(users):
    o, a, m, x = users["rowner"], users["radmin"], users["rmem"], users["rout"]
    rid = make_room(o)
    assert o.get("/api/rooms").json()["rooms"][0]["my_role"] == "owner"
    invite_and_accept(o, a, rid)
    invite_and_accept(o, m, rid)
    assert o.patch(f"/api/rooms/{rid}/members/{a.pid}", json={"role": "admin"}).status_code == 200
    room = m.get(f"/api/rooms/{rid}").json()["room"]
    assert [x["role"] for x in room["members"]] == ["owner", "admin", "member"]
    assert "pending_invitations" not in room                       # 一般成員看不到待回覆邀請
    assert m.post(f"/api/rooms/{rid}/messages", json={"content": "大家好"}).status_code == 200
    msgs = o.get(f"/api/rooms/{rid}/messages").json()["messages"]
    assert msgs[-1]["content"] == "大家好" and msgs[-1]["sender"]["public_id"] == m.pid
    assert any(x["kind"] == "system" and "加入了聊天室" in x["content"] for x in msgs)
    # 外人：看不到、不能發言、不能邀請（一律 404，不透露聊天室存在）
    assert x.get(f"/api/rooms/{rid}").status_code == 404
    assert x.get(f"/api/rooms/{rid}/messages").status_code == 404
    assert x.post(f"/api/rooms/{rid}/messages", json={"content": "hi"}).status_code == 404
    assert x.post(f"/api/rooms/{rid}/invitations", json={"public_id": x.pid}).status_code == 404
    assert x.get("/api/rooms/../rooms").status_code in (404, 405, 200)
    # 一般成員不能邀請、不能改名、不能移除人
    assert m.post(f"/api/rooms/{rid}/invitations", json={"public_id": x.pid}).status_code == 403
    assert m.patch(f"/api/rooms/{rid}", json={"name": "改"}).status_code == 403
    assert m.delete(f"/api/rooms/{rid}/members/{a.pid}").status_code == 403
    # 管理員不能移除建立者或其他管理員，可以移除一般成員
    assert a.delete(f"/api/rooms/{rid}/members/{o.pid}").status_code == 403
    assert a.patch(f"/api/rooms/{rid}/members/{m.pid}", json={"role": "admin"}).status_code == 403   # 只有建立者能設管理員
    assert a.delete(f"/api/rooms/{rid}/members/{m.pid}").status_code == 200
    assert m.get(f"/api/rooms/{rid}").status_code == 404
    assert any(n["kind"] == "removed" for n in m.get("/api/notifications").json()["notifications"])


def test_invitation_states(users):
    o, x = users["rowner"], users["rout"]
    rid = make_room(o, "邀請測試")
    inv = o.post(f"/api/rooms/{rid}/invitations", json={"public_id": x.pid}).json()["invitation"]
    assert inv["status"] == "pending"
    assert o.post(f"/api/rooms/{rid}/invitations", json={"public_id": x.pid}).status_code == 409    # 重複邀請
    assert o.post(f"/api/rooms/{rid}/invitations", json={"public_id": o.pid}).status_code == 400    # 邀請自己
    assert o.post(f"/api/rooms/{rid}/invitations", json={"public_id": "no_such_id"}).status_code == 404
    assert x.get("/api/invitations").json()["incoming"][0]["id"] == inv["id"]
    # 別人不能替被邀請者接受；邀請者不能自己接受
    assert o.post(f"/api/invitations/{inv['id']}/accept").status_code == 404
    # 取消 → 不能再接受
    assert o.post(f"/api/invitations/{inv['id']}/cancel").status_code == 200
    assert x.post(f"/api/invitations/{inv['id']}/accept").status_code == 409
    # 拒絕 → 24 小時內不能再邀請
    inv2 = o.post(f"/api/rooms/{rid}/invitations", json={"public_id": x.pid}).json()["invitation"]
    assert x.post(f"/api/invitations/{inv2['id']}/reject").status_code == 200
    assert x.post(f"/api/invitations/{inv2['id']}/accept").status_code == 409
    assert o.post(f"/api/rooms/{rid}/invitations", json={"public_id": x.pid}).status_code == 429
    # 過期：把到期時間改到過去
    con = sqlite3.connect(db.DB_PATH)
    con.execute("UPDATE invitations SET responded_at = responded_at - 90000 WHERE id = ?", (inv2["id"],)); con.commit()
    inv3 = o.post(f"/api/rooms/{rid}/invitations", json={"public_id": x.pid}).json()["invitation"]
    con.execute("UPDATE invitations SET expires_at = 1 WHERE id = ?", (inv3["id"],)); con.commit()
    assert x.post(f"/api/invitations/{inv3['id']}/accept").status_code == 409
    st = con.execute("SELECT status FROM invitations WHERE id = ?", (inv3["id"],)).fetchone()[0]
    assert st == "expired"
    assert x.get(f"/api/rooms/{rid}").status_code == 404


def test_rate_limits_and_validation(users):
    s = users["rspam"]
    rid = make_room(s, "限制測試")
    assert s.post("/api/rooms", json={"name": ""}).status_code == 400
    assert s.post("/api/rooms", json={"name": "x" * 41}).status_code == 400
    assert s.post(f"/api/rooms/{rid}/messages", json={"content": "   "}).status_code == 400
    assert s.post(f"/api/rooms/{rid}/messages", json={"content": "x" * 4001}).status_code == 400
    codes = [s.post(f"/api/rooms/{rid}/messages", json={"content": f"m{i}"}).status_code for i in range(31)]
    assert codes[:30] == [200] * 30 and codes[30] == 429
    codes = [s.post(f"/api/rooms/{rid}/invitations", json={"public_id": "nobody_" + str(i)}).status_code for i in range(21)]
    assert codes[20] == 429
    # 沒帶 CSRF
    h = dict(s.c.headers); h.pop("x-csrf-token", None)
    assert s.c.post(f"/api/rooms/{rid}/messages", json={"content": "hi"}, headers={"X-CSRF-Token": ""}).status_code == 403


def test_owner_leave_transfers(users):
    o, a = users["rowner"], users["radmin"]
    rid = make_room(o, "交接測試")
    invite_and_accept(o, a, rid)
    assert o.post(f"/api/rooms/{rid}/leave").status_code == 200
    room = a.get(f"/api/rooms/{rid}").json()["room"]
    assert room["my_role"] == "owner" and len(room["members"]) == 1
    assert a.post(f"/api/rooms/{rid}/leave").status_code == 200       # 最後一人離開 → 聊天室刪除
    con = sqlite3.connect(db.DB_PATH)
    assert con.execute("SELECT COUNT(*) FROM rooms WHERE id = ?", (rid,)).fetchone()[0] == 0


def wsh(u, origin=ORIGIN):
    # TestClient 的 WebSocket 不會自動帶 Secure Cookie，手動帶上（瀏覽器會自動帶）
    return {"Origin": origin, "Cookie": "nx_session=" + u.c.cookies["nx_session"]}


def recv_until(ws, typ, n=10, text=None):
    for _ in range(n):
        ev = ws.receive_json()
        if ev.get("type") == typ and (text is None or ev.get("message", {}).get("content") == text):
            return ev
    raise AssertionError(f"沒收到 {typ}")


def test_realtime_push(users):
    o, x = users["rowner"], users["rout"]
    with pytest.raises(Exception):     # 錯誤來源不能連
        with x.c.websocket_connect("/api/ws", headers=wsh(x, "https://evil.example")) as w:
            w.receive_json()
    with pytest.raises(Exception):     # 沒登入不能連
        with x.c.websocket_connect("/api/ws", headers={"Origin": ORIGIN}) as w:
            w.receive_json()
    rid = make_room(o, "即時測試")
    with x.c.websocket_connect("/api/ws", headers=wsh(x)) as wx, o.c.websocket_connect("/api/ws", headers=wsh(o)) as wo:
        recv_until(wx, "hello"); recv_until(wo, "hello")   # 上線狀態更新可能先到
        sec.LIMITER.hits.clear()
        inv = o.post(f"/api/rooms/{rid}/invitations", json={"public_id": x.pid}).json()["invitation"]
        assert recv_until(wx, "invitation.new")["invitation"]["id"] == inv["id"]
        x.post(f"/api/invitations/{inv['id']}/accept")
        assert "加入了聊天室" in recv_until(wo, "message.new")["message"]["content"]
        o.post(f"/api/rooms/{rid}/messages", json={"content": "即時訊息"})
        assert recv_until(wx, "message.new", text="即時訊息")["message"]["content"] == "即時訊息"
        # 登出後，這個 Session 的即時連線會被關掉
        x.post("/api/auth/logout")
        with pytest.raises(Exception):
            recv_until(wx, "never", n=5)


def test_ws_ticket(users):
    o = users["rmem"]
    sec.LIMITER.hits.clear()
    t = o.post("/api/ws-ticket").json()["ticket"]
    assert o.c.post("/api/ws-ticket", headers={"X-CSRF-Token": ""}).status_code == 403   # 換票要 CSRF
    with o.c.websocket_connect("/api/ws?ticket=" + t, headers={"Origin": ORIGIN}) as w:   # 不帶 Cookie，只用票證
        assert w.receive_json()["type"] == "hello"
    with pytest.raises(Exception):     # 票證只能用一次
        with o.c.websocket_connect("/api/ws?ticket=" + t, headers={"Origin": ORIGIN}) as w:
            w.receive_json()
    with pytest.raises(Exception):     # 票證正確但來源錯誤
        t2 = o.post("/api/ws-ticket").json()["ticket"]
        with o.c.websocket_connect("/api/ws?ticket=" + t2, headers={"Origin": "https://evil.example"}) as w:
            w.receive_json()


def test_client_ip_proxy_headers():
    from server.deps import client_ip

    class R:
        def __init__(self, host, headers): self.client = type("C", (), {"host": host})(); self.headers = headers
    assert client_ip(R("127.0.0.1", {"x-vercel-forwarded-for": "1.2.3.4"})) == "1.2.3.4"
    assert client_ip(R("127.0.0.1", {"x-forwarded-for": "5.6.7.8, 10.0.0.1"})) == "5.6.7.8"
    assert client_ip(R("9.9.9.9", {"x-forwarded-for": "1.1.1.1"})) == "9.9.9.9"     # 不是本機代理 → 不信標頭
    assert client_ip(R("127.0.0.1", {"cf-connecting-ip": "6.6.6.6"})) == "127.0.0.1"


def test_join_code_and_qr(users):
    o, m, x = users["rowner"], users["rmem"], users["radmin"]   # rout 在即時測試中已登出
    rid = make_room(o, "代碼測試")
    room = o.get(f"/api/rooms/{rid}").json()["room"]
    code = room["join_code"]
    assert len(code) == 8 and not set(code) & set("0O1I")
    # 用代碼加入（大小寫、連字號、空白都可以）
    r = m.post("/api/rooms/join", json={"code": f" {code[:4].lower()}-{code[4:]} "})
    assert r.status_code == 200 and r.json()["already"] is False
    assert m.post("/api/rooms/join", json={"code": code}).json()["already"] is True
    assert "join_code" not in m.get(f"/api/rooms/{rid}").json()["room"]          # 一般成員看不到代碼
    assert m.get(f"/api/rooms/{rid}/qr.svg").status_code == 403
    q = o.get(f"/api/rooms/{rid}/qr.svg", params={"base": "https://evil.example"})
    assert q.status_code == 200 and q.headers["content-type"].startswith("image/svg+xml") and b"<svg" in q.content
    assert x.get(f"/api/rooms/{rid}/qr.svg").status_code == 404
    # 重設後舊代碼失效
    new = o.post(f"/api/rooms/{rid}/code/reset").json()["room"]["join_code"]
    assert new != code
    assert x.post("/api/rooms/join", json={"code": code}).status_code == 404
    assert m.post(f"/api/rooms/{rid}/code/reset").status_code == 403
    # 猜代碼的頻率限制
    sec.LIMITER.hits.clear()
    codes = [x.post("/api/rooms/join", json={"code": "AAAAAAAA"}).status_code for _ in range(11)]
    assert codes[:10] == [404] * 10 and codes[10] == 429


def test_room_ai_members(users, monkeypatch):
    import time as _t
    from server import ai as AI
    calls = []
    monkeypatch.setattr(AI, "model_status", lambda: {"online": True, "loaded": {"general": True, "coder": True}})
    def fake(model, text):
        calls.append((model, text)); return f"[{model}] 回答", model
    monkeypatch.setattr(AI, "call_model", fake)
    o, m, x = users["rowner"], users["rmem"], users["radmin"]
    rid = make_room(o, "AI 測試")
    m.post("/api/rooms/join", json={"code": o.get(f"/api/rooms/{rid}").json()["room"]["join_code"]})
    # 一般成員也能加入／移除 AI；外人不行；只能用內建成員
    assert m.post(f"/api/rooms/{rid}/ai", json={"key": "code-engineer"}).status_code == 200
    assert m.post(f"/api/rooms/{rid}/ai", json={"key": "code-engineer"}).status_code == 409
    assert m.post(f"/api/rooms/{rid}/ai", json={"key": "evil-model"}).status_code == 400
    assert x.post(f"/api/rooms/{rid}/ai", json={"key": "general-assistant"}).status_code == 404
    assert o.post(f"/api/rooms/{rid}/ai", json={"key": "general-assistant"}).status_code == 200
    room = o.get(f"/api/rooms/{rid}").json()["room"]
    assert [a["name"] for a in room["ai_members"]] == ["程式人員", "通用人員"] and all(a["online"] for a in room["ai_members"])
    cat = o.get("/api/ai/catalog").json()
    assert cat["model_server_online"] and len(cat["members"]) == 9
    # 點名 → 只有被點名的回答
    r = o.post(f"/api/rooms/{rid}/messages", json={"content": "@程式人員 幫我寫 hello world"})
    assert r.json()["ai_queued"] == ["程式人員"]
    for _ in range(50):
        msgs = o.get(f"/api/rooms/{rid}/messages").json()["messages"]
        if any(x["kind"] == "ai" for x in msgs): break
        _t.sleep(0.1)
    ai_msgs = [x for x in msgs if x["kind"] == "ai"]
    assert ai_msgs and ai_msgs[-1]["ai_member"] == "程式人員" and ai_msgs[-1]["content"] == "[coder] 回答"
    assert calls[-1][0] == "coder" and "@" not in calls[-1][1] and "程式人員的角度" in calls[-1][1]
    # 沒點名 → 聊天室裡的 AI 依序回答
    assert o.post(f"/api/rooms/{rid}/messages", json={"content": "大家好"}).json()["ai_queued"] == ["程式人員", "通用人員"]
    assert m.delete(f"/api/rooms/{rid}/ai/code-engineer").status_code == 200
    assert m.delete(f"/api/rooms/{rid}/ai/code-engineer").status_code == 404


def test_shared_conversation_sync(users):
    o, m, x = users["rowner"], users["rmem"], users["radmin"]
    r = o.post("/api/rooms", json={"name": "一般對話標題", "kind": "conv"}).json()["room"]
    assert r["kind"] == "conv"
    rid = r["id"]
    m.post("/api/rooms/join", json={"code": r["join_code"]})
    a = o.post(f"/api/rooms/{rid}/sync", json={"client_id": "msg_1", "role": "user", "content": "幫我規劃網站", "data": {"files": []}}).json()["message"]
    b = o.post(f"/api/rooms/{rid}/sync", json={"client_id": "msg_2", "role": "assistant", "content": "好的，規劃如下",
                                                "data": {"memberId": "tpl:code-engineer", "memberName": "程式人員", "model": "coder"}}).json()["message"]
    assert a["kind"] == "user" and b["kind"] == "ai" and b["ai_member"] == "程式人員" and b["data"]["model"] == "coder"
    again = o.post(f"/api/rooms/{rid}/sync", json={"client_id": "msg_1", "role": "user", "content": "幫我規劃網站"}).json()["message"]
    assert again["id"] == a["id"]                                         # 重送不會重複
    got = m.get(f"/api/rooms/{rid}/messages", params={"after": a["id"] - 1}).json()["messages"]
    assert [g["client_id"] for g in got] == ["msg_1", "msg_2"]
    assert x.post(f"/api/rooms/{rid}/sync", json={"client_id": "z", "role": "user", "content": "hi"}).status_code == 404
    assert o.post(f"/api/rooms/{rid}/sync", json={"client_id": "z", "role": "system", "content": "hi"}).status_code == 400
    assert next(x for x in o.get("/api/rooms").json()["rooms"] if x["id"] == rid)["kind"] == "conv"
    # 共享對話：一般成員也能邀請、看得到代碼與 QR
    assert m.get(f"/api/rooms/{rid}").json()["room"]["join_code"]
    assert m.get(f"/api/rooms/{rid}/qr.svg").status_code == 200
    sec.LIMITER.hits.clear()
    assert m.post(f"/api/rooms/{rid}/invitations", json={"public_id": x.pid}).status_code == 200
