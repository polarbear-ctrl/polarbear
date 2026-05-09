import uuid
import mimetypes
from pathlib import Path

from fastapi import UploadFile

from model.file_db import FileDB

UPLOAD_DIR    = Path("uploads")
MAX_FILE_SIZE = 50 * 1024 * 1024  # 50 MB

UPLOAD_DIR.mkdir(exist_ok=True)


class FileService:
    """
    文件管理业务层。
    职责：文件上传（写磁盘 + 写 DB）、下载（返回磁盘路径）、删除（清磁盘 + 清 DB）。
    文件实际内容存储在 uploads/ 目录，文件名用 UUID 避免冲突和路径穿越。
    """

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance.file_db = FileDB()
        return cls._instance

    # ── 上传 ──────────────────────────────────

    async def upload_files(self, username: str, files: list[UploadFile]) -> dict:
        """
        批量上传文件，原子性保证：任意文件超限则回滚已写磁盘的文件。
        返回所有上传成功的文件元数据列表。
        """
        if not files:
            return {"code": 400, "message": "未选择任何文件", "data": None}

        saved = []

        for upload in files:
            content = await upload.read()

            if len(content) > MAX_FILE_SIZE:
                for item in saved:
                    _safe_remove(UPLOAD_DIR / item["stored_name"])
                return {
                    "code": 413,
                    "message": f"文件 {upload.filename} 超过 50 MB 限制",
                    "data": None,
                }

            ext         = Path(upload.filename or "").suffix
            stored_name = f"{uuid.uuid4().hex}{ext}"
            dest        = UPLOAD_DIR / stored_name
            dest.write_bytes(content)

            mime   = (
                upload.content_type
                or mimetypes.guess_type(upload.filename or "")[0]
                or "application/octet-stream"
            )
            record = self.file_db.create_file(
                username=username,
                filename=upload.filename or stored_name,
                stored_name=stored_name,
                size=len(content),
                mime_type=mime,
            )
            saved.append(record)

        return {"code": 200, "message": "上传成功", "data": saved}

    # ── 列表 ──────────────────────────────────

    def get_files(self, username: str) -> dict:
        if not username:
            return {"code": 400, "message": "缺少 username 参数", "data": None}
        files = self.file_db.get_files(username)
        return {"code": 200, "message": "ok", "data": files}

    # ── 下载 ──────────────────────────────────

    def get_download_info(self, file_id: int) -> tuple[Path | None, dict]:
        """
        返回 (磁盘路径, 文件记录) 或 (None, 错误响应)。
        Controller 拿到路径后构建 FileResponse。
        """
        record = self.file_db.get_file_by_id(file_id)
        if not record:
            return None, {"code": 404, "message": "文件不存在", "data": None}

        path = UPLOAD_DIR / record["stored_name"]
        if not path.exists():
            return None, {"code": 404, "message": "文件已丢失", "data": None}

        return path, record

    # ── 删除 ──────────────────────────────────

    def delete_file(self, file_id: int) -> tuple[dict, str | None]:
        """
        删除文件记录，并返回 stored_name 供调用方同步清理向量索引。
        返回 (响应 dict, stored_name | None)。
        """
        record = self.file_db.delete_file(file_id)
        if not record:
            return {"code": 404, "message": "文件不存在", "data": None}, None

        _safe_remove(UPLOAD_DIR / record["stored_name"])
        return {"code": 200, "message": "已删除", "data": None}, record["stored_name"]


def _safe_remove(path: Path):
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass