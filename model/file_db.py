import sqlite3


class FileDB:
    """
    文件元数据持久层（SQLite）。
    只存文件的描述信息，实际二进制存在 uploads/ 目录。
    单例模式确保全局共用同一连接池。
    """

    _instance = None

    def __new__(cls, db_path: str = "files.db"):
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
                CREATE TABLE IF NOT EXISTS file (
                    id          INTEGER PRIMARY KEY AUTOINCREMENT,
                    username    TEXT    NOT NULL,
                    filename    TEXT    NOT NULL,
                    stored_name TEXT    NOT NULL UNIQUE,
                    size        INTEGER NOT NULL DEFAULT 0,
                    mime_type   TEXT    NOT NULL DEFAULT '',
                    created_at  TEXT    NOT NULL DEFAULT (datetime('now'))
                );
                CREATE INDEX IF NOT EXISTS idx_file_username ON file(username);
            """)

    # ── 查询 ──────────────────────────────────

    def get_files(self, username: str) -> list[dict]:
        with self._get_conn() as conn:
            rows = conn.execute(
                "SELECT * FROM file WHERE username = ? ORDER BY created_at DESC",
                (username,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_file_by_id(self, file_id: int) -> dict | None:
        with self._get_conn() as conn:
            row = conn.execute(
                "SELECT * FROM file WHERE id = ?", (file_id,)
            ).fetchone()
        return dict(row) if row else None

    # ── 写入 ──────────────────────────────────

    def create_file(
        self,
        username: str,
        filename: str,
        stored_name: str,
        size: int,
        mime_type: str,
    ) -> dict:
        with self._get_conn() as conn:
            cur = conn.execute(
                """INSERT INTO file (username, filename, stored_name, size, mime_type)
                   VALUES (?, ?, ?, ?, ?)""",
                (username, filename, stored_name, size, mime_type),
            )
            row = conn.execute(
                "SELECT * FROM file WHERE id = ?", (cur.lastrowid,)
            ).fetchone()
        return dict(row)

    # ── 删除 ──────────────────────────────────

    def delete_file(self, file_id: int) -> dict | None:
        """删除记录并返回被删除行（调用方凭此删磁盘文件和向量索引）"""
        file = self.get_file_by_id(file_id)
        if not file:
            return None
        with self._get_conn() as conn:
            conn.execute("DELETE FROM file WHERE id = ?", (file_id,))
        return file