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
