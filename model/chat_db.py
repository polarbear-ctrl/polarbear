import sqlite3


class ChatDB:
    """
    对话与消息持久层（SQLite）。
    conversation 表存对话元信息，message 表存每条消息。
    """

    _instance = None

    def __new__(cls, db_path: str = "chat.db"):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance.db_path = db_path
            cls._instance._init_db()
        return cls._instance

    def _get_conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self):
        with self._get_conn() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS conversation (
                    id         INTEGER PRIMARY KEY AUTOINCREMENT,
                    username   TEXT NOT NULL,
                    title      TEXT NOT NULL DEFAULT '新对话',
                    model      TEXT NOT NULL DEFAULT 'glm-4.7',
                    created_at TEXT NOT NULL DEFAULT (datetime('now')),
                    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
                );

                CREATE TABLE IF NOT EXISTS message (
                    id              INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id INTEGER NOT NULL REFERENCES conversation(id) ON DELETE CASCADE,
                    role            TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                    content         TEXT NOT NULL,
                    tokens          INTEGER NOT NULL DEFAULT 0,
                    created_at      TEXT NOT NULL DEFAULT (datetime('now'))
                );

                CREATE INDEX IF NOT EXISTS idx_conv_username ON conversation(username);
                CREATE INDEX IF NOT EXISTS idx_msg_conv      ON message(conversation_id);
            """)

    def create_conversation(self, username: str, title: str, model: str) -> dict:
        with self._get_conn() as conn:
            cur = conn.execute(
                "INSERT INTO conversation (username, title, model) VALUES (?, ?, ?)",
                (username, title, model),
            )
            row = conn.execute(
                "SELECT * FROM conversation WHERE id = ?", (cur.lastrowid,)
            ).fetchone()
        return dict(row)

    def get_conversations(self, username: str) -> list[dict]:
        with self._get_conn() as conn:
            rows = conn.execute(
                "SELECT * FROM conversation WHERE username = ? ORDER BY updated_at DESC",
                (username,),
            ).fetchall()
        return [dict(r) for r in rows]

    def delete_conversation(self, conv_id: int) -> bool:
        with self._get_conn() as conn:
            cur = conn.execute("DELETE FROM conversation WHERE id = ?", (conv_id,))
        return cur.rowcount > 0

    def touch_conversation(self, conv_id: int, title: str | None = None):
        with self._get_conn() as conn:
            if title:
                conn.execute(
                    "UPDATE conversation SET updated_at = datetime('now'), title = ? WHERE id = ?",
                    (title, conv_id),
                )
            else:
                conn.execute(
                    "UPDATE conversation SET updated_at = datetime('now') WHERE id = ?",
                    (conv_id,),
                )

    def add_message(self, conv_id: int, role: str, content: str, tokens: int = 0) -> dict:
        with self._get_conn() as conn:
            cur = conn.execute(
                "INSERT INTO message (conversation_id, role, content, tokens) VALUES (?, ?, ?, ?)",
                (conv_id, role, content, tokens),
            )
            row = conn.execute(
                "SELECT * FROM message WHERE id = ?", (cur.lastrowid,)
            ).fetchone()
        return dict(row)

    def get_messages(self, conv_id: int) -> list[dict]:
        with self._get_conn() as conn:
            rows = conn.execute(
                "SELECT * FROM message WHERE conversation_id = ? ORDER BY created_at ASC",
                (conv_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_history_for_llm(self, conv_id: int) -> list[dict]:
        messages = self.get_messages(conv_id)
        return [{"role": m["role"], "content": m["content"]} for m in messages]