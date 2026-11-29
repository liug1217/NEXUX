"""NEXUXAI 平台資料庫（SQLite，WAL 模式，外鍵開啟）。

資料檔：server/data/nexuxai.db（不進 Git）。結構用遞增版本號遷移，啟動時自動套用，不會刪除既有資料。
識別碼一律分開：users.id（內部主鍵，不對外）、users.public_id（使用者自訂、供邀請用）。
"""
from __future__ import annotations

import os
import sqlite3
import threading
from pathlib import Path

DATA_DIR = Path(os.environ.get("NEXUX_DATA_DIR", Path(__file__).resolve().parent / "data"))
DB_PATH = DATA_DIR / "nexuxai.db"
_local = threading.local()

MIGRATIONS = [
    # v1：帳號、Session、頭像
    """
    CREATE TABLE users (
        id INTEGER PRIMARY KEY,
        username TEXT NOT NULL,
        username_norm TEXT NOT NULL UNIQUE,          -- 小寫：大小寫不同不能重複註冊
        public_id TEXT NOT NULL,
        public_id_norm TEXT NOT NULL UNIQUE,         -- 公開 NEXUXAI ID（小寫唯一）
        password_hash TEXT NOT NULL,                 -- Argon2id，永不回傳
        avatar_file TEXT,                            -- server/data/avatars/ 內的檔名（伺服器產生）
        status TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'disabled')),
        created_at INTEGER NOT NULL,
        updated_at INTEGER NOT NULL
    );
    CREATE TABLE sessions (
        id TEXT PRIMARY KEY,                         -- Session token 的 SHA-256（資料庫不存原始 token）
        user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
        csrf_token TEXT NOT NULL,
        created_at INTEGER NOT NULL,
        last_seen INTEGER NOT NULL,
        expires_at INTEGER NOT NULL,
        user_agent TEXT,
        ip TEXT
    );
    CREATE INDEX idx_sessions_user ON sessions(user_id);
    CREATE INDEX idx_sessions_expires ON sessions(expires_at);
    """,
    # v2：多人聊天室、成員、邀請、訊息、通知
    """
    CREATE TABLE rooms (
        id TEXT PRIMARY KEY,                         -- 隨機字串，不用連號，避免被猜
        name TEXT NOT NULL,
        owner_id INTEGER NOT NULL REFERENCES users(id),
        created_at INTEGER NOT NULL,
        updated_at INTEGER NOT NULL
    );
    CREATE TABLE room_members (
        room_id TEXT NOT NULL REFERENCES rooms(id) ON DELETE CASCADE,
        user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
        role TEXT NOT NULL CHECK (role IN ('owner', 'admin', 'member')),
        joined_at INTEGER NOT NULL,
        PRIMARY KEY (room_id, user_id)
    );
    CREATE INDEX idx_members_user ON room_members(user_id);
    CREATE TABLE invitations (
        id INTEGER PRIMARY KEY,
        room_id TEXT NOT NULL REFERENCES rooms(id) ON DELETE CASCADE,
        inviter_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
        invitee_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
        status TEXT NOT NULL CHECK (status IN ('pending', 'accepted', 'rejected', 'cancelled', 'expired')),
        created_at INTEGER NOT NULL,
        responded_at INTEGER,
        expires_at INTEGER NOT NULL
    );
    CREATE INDEX idx_inv_invitee ON invitations(invitee_id, status);
    CREATE INDEX idx_inv_room ON invitations(room_id, status);
    CREATE TABLE messages (
        id INTEGER PRIMARY KEY,
        room_id TEXT NOT NULL REFERENCES rooms(id) ON DELETE CASCADE,
        kind TEXT NOT NULL CHECK (kind IN ('user', 'ai', 'system')),
        user_id INTEGER REFERENCES users(id) ON DELETE SET NULL,
        ai_member TEXT,                              -- AI 成員名稱（Phase 5 協作引擎使用）
        content TEXT NOT NULL,
        created_at INTEGER NOT NULL
    );
    CREATE INDEX idx_msg_room ON messages(room_id, id);
    CREATE TABLE notifications (
        id INTEGER PRIMARY KEY,
        user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
        kind TEXT NOT NULL,
        body TEXT NOT NULL,                          -- JSON
        read_at INTEGER,
        created_at INTEGER NOT NULL
    );
    CREATE INDEX idx_notif_user ON notifications(user_id, id);
    """,
    # v3：聊天室加入代碼（可重設；只有建立者與管理員看得到）
    """
    ALTER TABLE rooms ADD COLUMN join_code TEXT;
    CREATE UNIQUE INDEX idx_rooms_code ON rooms(join_code);
    """,
    # v4：聊天室裡的 AI 成員（只能是內建成員，見 server/ai.py）
    """
    CREATE TABLE room_ai (
        room_id TEXT NOT NULL REFERENCES rooms(id) ON DELETE CASCADE,
        ai_key TEXT NOT NULL,
        added_by INTEGER REFERENCES users(id) ON DELETE SET NULL,
        added_at INTEGER NOT NULL,
        PRIMARY KEY (room_id, ai_key)
    );
    """,
    # v5：共享對話（一般 AI 對話邀請別人加入，畫面不變；訊息同步）
    """
    ALTER TABLE rooms ADD COLUMN kind TEXT NOT NULL DEFAULT 'chat';
    ALTER TABLE messages ADD COLUMN data TEXT;
    ALTER TABLE messages ADD COLUMN client_id TEXT;
    CREATE INDEX idx_msg_client ON messages(room_id, client_id);
    """,
]


def connect() -> sqlite3.Connection:
    """每個執行緒一條連線。"""
    conn = getattr(_local, "conn", None)
    if conn is None:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(DB_PATH, timeout=15, isolation_level=None)   # autocommit；需要交易時自己 BEGIN
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA synchronous = NORMAL")
        _local.conn = conn
    return conn


def migrate() -> int:
    conn = connect()
    conn.execute("CREATE TABLE IF NOT EXISTS schema_version (version INTEGER NOT NULL)")
    row = conn.execute("SELECT version FROM schema_version").fetchone()
    ver = row["version"] if row else 0
    if not row:
        conn.execute("INSERT INTO schema_version (version) VALUES (0)")
    for i, sql in enumerate(MIGRATIONS[ver:], start=ver + 1):
        conn.execute("BEGIN")
        try:
            for stmt in [s for s in sql.split(";") if s.strip()]:
                conn.execute(stmt)
            conn.execute("UPDATE schema_version SET version = ?", (i,))
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
    return len(MIGRATIONS)
