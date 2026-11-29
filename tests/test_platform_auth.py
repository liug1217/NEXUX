"""帳號系統驗收測試：用暫存資料夾，不碰正式資料庫。"""
import io
import os
import sqlite3
import tempfile

import pytest

TMP = tempfile.mkdtemp(prefix="nx_auth_test_")
os.environ["NEXUX_DATA_DIR"] = TMP
os.environ["NEXUX_COOKIE_SECURE"] = "1"

from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402

from server.app import app  # noqa: E402
from server import security as sec  # noqa: E402

ORIGIN = "https://ai.nexuxai.net"


def client():
    c = TestClient(app, base_url="https://testserver")
    c.headers["Origin"] = ORIGIN
    return c


def img_bytes(fmt="PNG", size=(400, 300)):
    b = io.BytesIO()
    Image.new("RGB", size, (200, 30, 30)).save(b, fmt)
    return b.getvalue()


@pytest.fixture(autouse=True)
def _reset_limits():
    sec.LIMITER.hits.clear()


def register(c, u="alice", pid="alice_01", pw="correct-horse-1"):
    sec.LIMITER.hits.clear()   # 註冊頻率限制另外測
    return c.post("/api/auth/register", json={"username": u, "password": pw, "public_id": pid})


def test_register_login_logout_flow():
    with client() as c:
        r = register(c)
        assert r.status_code == 200, r.text
        csrf = r.json()["csrf"]
        assert "password" not in r.text and "hash" not in r.text
        assert "nx_session" in c.cookies
        sc = r.headers["set-cookie"].lower()
        assert "httponly" in sc and "secure" in sc and "samesite=lax" in sc
        # 重新整理：Cookie 還在就維持登入
        me = c.get("/api/auth/me")
        assert me.status_code == 200 and me.json()["user"]["public_id"] == "alice_01"
        # 沒帶 CSRF 不能登出
        assert c.post("/api/auth/logout").status_code == 403
        assert c.post("/api/auth/logout", headers={"X-CSRF-Token": csrf}).status_code == 200
        assert c.get("/api/auth/me").status_code == 401
        # 再登入
        r = c.post("/api/auth/login", json={"username": "ALICE", "password": "correct-horse-1"})
        assert r.status_code == 200
        assert c.get("/api/auth/me").status_code == 200


def test_password_stored_as_argon2id():
    con = sqlite3.connect(os.path.join(TMP, "nexuxai.db"))
    h = con.execute("SELECT password_hash FROM users WHERE username_norm='alice'").fetchone()[0]
    assert h.startswith("$argon2id$") and "correct-horse-1" not in h
    sid = con.execute("SELECT id FROM sessions LIMIT 1").fetchone()[0]
    assert len(sid) == 64   # 只存 token 的 SHA-256


def test_duplicates_and_validation():
    with client() as c:
        assert register(c, "Alice", "other_id").status_code == 409          # 帳號大小寫不同也算重複
        assert register(c, "bob", "ALICE_01").status_code == 409            # ID 重複
        assert register(c, "b", "bob_001").status_code == 400               # 帳號太短
        assert register(c, "bob", "bob_001", pw="short").status_code == 400  # 密碼太短
        assert register(c, "bob", "admin").status_code == 400               # 保留字
        assert register(c, "bob", "9bob").status_code == 400                # ID 不能數字開頭
        assert c.get("/api/users/check-id", params={"id": "alice_01"}).json()["available"] is False
        assert c.get("/api/users/check-id", params={"id": "fresh_id"}).json()["available"] is True


def test_wrong_password_and_rate_limit():
    with client() as c:
        for _ in range(5):
            assert c.post("/api/auth/login", json={"username": "alice", "password": "wrong-pass-x"}).status_code == 401
        assert c.post("/api/auth/login", json={"username": "alice", "password": "correct-horse-1"}).status_code == 429
        assert c.post("/api/auth/login", json={"username": "nobody", "password": "whatever-1"}).status_code == 401


def test_bad_origin_rejected():
    with client() as c:
        c.headers["Origin"] = "https://evil.example"
        assert register(c, "eve", "eve_0001").status_code == 403


def test_avatar_upload_replace_and_reject():
    with client() as c:
        csrf = register(c, "carol", "carol_01").json()["csrf"]
        h = {"X-CSRF-Token": csrf}
        r = c.post("/api/me/avatar", files={"file": ("a.png", img_bytes("PNG"), "image/png")}, headers=h)
        assert r.status_code == 200, r.text
        url1 = r.json()["user"]["avatar_url"]
        got = c.get(url1)
        assert got.status_code == 200 and got.headers["content-type"] == "image/webp"
        assert Image.open(io.BytesIO(got.content)).size == (256, 256)
        # 換一張：舊檔刪除
        r = c.post("/api/me/avatar", files={"file": ("b.jpg", img_bytes("JPEG"), "image/jpeg")}, headers=h)
        url2 = r.json()["user"]["avatar_url"]
        assert url2 != url1 and c.get(url1).status_code == 404
        # 假圖片、SVG、GIF、超過 5MB 都拒絕
        svg = b'<svg xmlns="http://www.w3.org/2000/svg"><script>alert(1)</script></svg>'
        assert c.post("/api/me/avatar", files={"file": ("x.png", svg, "image/png")}, headers=h).status_code == 400
        assert c.post("/api/me/avatar", files={"file": ("x.gif", img_bytes("GIF"), "image/gif")}, headers=h).status_code == 400
        assert c.post("/api/me/avatar", files={"file": ("x.png", b"\x89PNG" + b"0" * (5 * 1024 * 1024), "image/png")}, headers=h).status_code == 400
        # 沒 CSRF 不能改
        assert c.post("/api/me/avatar", files={"file": ("a.png", img_bytes(), "image/png")}).status_code == 403
        # 路徑穿越
        assert c.get("/api/avatars/..%2Fnexuxai.db").status_code == 404
        # 移除頭像
        assert c.delete("/api/me/avatar", headers=h).json()["user"]["avatar_url"] is None


def test_lookup_requires_login_and_hides_private_fields():
    with client() as c:
        assert c.get("/api/users/lookup", params={"id": "alice_01"}).status_code == 401
        register(c, "dave", "dave_001")
        r = c.get("/api/users/lookup", params={"id": "alice_01"})
        assert r.status_code == 200 and set(r.json()) == {"username", "public_id", "avatar_url"}
        assert c.get("/api/users/lookup", params={"id": "nobody_x"}).status_code == 404


def test_register_rate_limit():
    sec.LIMITER.hits.clear()
    with client() as c:
        codes = [c.post("/api/auth/register", json={"username": "x", "password": "p", "public_id": "x"}).status_code for _ in range(6)]
        assert codes[:5] == [400] * 5 and codes[5] == 429
