import sqlite3


class UserDB:
    """
    用户账号持久层（SQLite）。
    """

    _instance = None

    def __new__(cls, db_path: str = "users.db"):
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
            conn.execute("""
                CREATE TABLE IF NOT EXISTS user (
                    id         INTEGER PRIMARY KEY AUTOINCREMENT,
                    username   TEXT NOT NULL UNIQUE,
                    password   TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT (datetime('now'))
                )
            """)

    def get_user_by_credentials(self, username: str, password: str) -> dict | None:
        with self._get_conn() as conn:
            row = conn.execute(
                "SELECT id, username, created_at FROM user WHERE username = ? AND password = ?",
                (username, password),
            ).fetchone()
        return dict(row) if row else None

    def get_user_by_username(self, username: str) -> dict | None:
        with self._get_conn() as conn:
            row = conn.execute(
                "SELECT id, username, created_at FROM user WHERE username = ?",
                (username,),
            ).fetchone()
        return dict(row) if row else None

    def create_user(self, username: str, password: str) -> bool:
        try:
            with self._get_conn() as conn:
                conn.execute(
                    "INSERT INTO user (username, password) VALUES (?, ?)",
                    (username, password),
                )
            return True
        except sqlite3.IntegrityError:
            return False