from pathlib import Path

from model.file_db import FileDB
from service.milvus_service import MilvusService

UPLOAD_DIR    = Path("uploads")
CHUNK_SIZE    = 500   # 每块最大字符数
CHUNK_OVERLAP = 50    # 相邻块重叠字符数（保留上下文连贯性）


class RAGService:
    """
    RAG 业务编排层。
    职责：
      1. index_file()   — 读取磁盘文件 → 提取文本 → 分块 → 调 MilvusService 写入向量库
      2. retrieve()     — 接收用户 query → 调 MilvusService 检索最相关片段
      3. build_context()— 将检索结果拼装为注入 LLM prompt 的上下文字符串
      4. delete_index() — 文件删除时同步清理向量
    """

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance.file_db = FileDB()
            cls._instance.milvus  = MilvusService()
        return cls._instance

    # ── 构建索引 ──────────────────────────────

    def index_file(self, file_id: int) -> dict:
        """
        对已上传的文件构建向量索引。
        幂等：重复调用先删旧索引再重建。
        """
        record = self.file_db.get_file_by_id(file_id)
        if not record:
            return {"code": 404, "message": "文件不存在", "data": None}

        path = UPLOAD_DIR / record["stored_name"]
        if not path.exists():
            return {"code": 404, "message": "文件已丢失", "data": None}

        # 提取纯文本
        try:
            text = self._extract_text(path, record["filename"])
        except Exception as e:
            return {"code": 422, "message": f"文本提取失败: {e}", "data": None}

        if not text.strip():
            return {"code": 422, "message": "文件内容为空，无法建立索引", "data": None}

        # 幂等保证：先删除旧索引
        self.milvus.delete_by_file_id(file_id)

        # 分块 + 写入向量库
        chunks = self._split_text(text)
        count  = self.milvus.insert_chunks(
            username=record["username"],
            file_id=file_id,
            filename=record["filename"],
            chunks=chunks,
        )

        return {
            "code": 200,
            "message": "索引构建成功",
            "data": {
                "file_id":  file_id,
                "filename": record["filename"],
                "chunks":   count,
            },
        }

    def delete_index(self, file_id: int) -> dict:
        """删除指定文件的所有向量（配合文件删除接口调用）"""
        self.milvus.delete_by_file_id(file_id)
        return {"code": 200, "message": "索引已删除", "data": None}

    def get_indexed_files(self, username: str) -> dict:
        """返回该用户已建索引的文件列表（附带文件基本信息）"""
        file_ids = self.milvus.get_indexed_file_ids(username)
        files    = []
        for fid in file_ids:
            record = self.file_db.get_file_by_id(fid)
            if record:
                files.append({
                    "file_id":  fid,
                    "filename": record["filename"],
                    "size":     record["size"],
                })
        return {"code": 200, "message": "ok", "data": files}

    # ── 检索 ──────────────────────────────────

    def retrieve(self, query: str, username: str, top_k: int = 5) -> list[dict]:
        """向量检索，返回最相关的 top_k 文本块"""
        return self.milvus.search(query, username, top_k=top_k)

    def build_context(self, hits: list[dict]) -> str:
        """
        将检索结果拼装为结构化上下文字符串，注入 LLM system prompt。
        每块标注来源文件名和相关度，帮助 LLM 精准引用。
        """
        if not hits:
            return ""
        parts = []
        for i, hit in enumerate(hits, 1):
            parts.append(
                f"[片段 {i} · 来源：{hit['filename']} · 相关度：{hit['score']}]\n{hit['text']}"
            )
        return "\n\n---\n\n".join(parts)

    # ── 文本提取（按文件类型分发） ─────────────

    def _extract_text(self, path: Path, filename: str) -> str:
        ext = Path(filename).suffix.lower()
        dispatchers = {
            ".pdf":  self._extract_pdf,
            ".docx": self._extract_docx,
            ".doc":  self._extract_docx,
            ".md":   self._extract_markdown,
        }
        handler = dispatchers.get(ext, self._extract_plain)
        return handler(path)

    @staticmethod
    def _extract_pdf(path: Path) -> str:
        from PyPDF2 import PdfReader
        reader = PdfReader(str(path))
        return "\n".join(page.extract_text() or "" for page in reader.pages)

    @staticmethod
    def _extract_docx(path: Path) -> str:
        from docx import Document
        doc = Document(str(path))
        return "\n".join(p.text for p in doc.paragraphs)

    @staticmethod
    def _extract_markdown(path: Path) -> str:
        import re
        text = path.read_text(encoding="utf-8", errors="ignore")
        text = re.sub(r"#{1,6}\s*", "", text)
        text = re.sub(r"\*{1,2}(.+?)\*{1,2}", r"\1", text)
        text = re.sub(r"`{1,3}[^`]*`{1,3}", "", text)
        text = re.sub(r"\[(.+?)\]\(.+?\)", r"\1", text)
        return text

    @staticmethod
    def _extract_plain(path: Path) -> str:
        return path.read_text(encoding="utf-8", errors="ignore")

    # ── 文本分块 ──────────────────────────────

    @staticmethod
    def _split_text(
        text: str,
        chunk_size: int = CHUNK_SIZE,
        overlap: int = CHUNK_OVERLAP,
    ) -> list[str]:
        """
        段落优先 + 滑动窗口分块策略：
        - 优先按换行段落聚合，不超过 chunk_size
        - 单段超长则强制滑窗切割，保留 overlap 字符的重叠
        - 过滤长度 < 20 的碎片
        """
        paragraphs = [p.strip() for p in text.split("\n") if p.strip()]
        chunks, current = [], ""

        for para in paragraphs:
            if len(para) > chunk_size:
                if current:
                    chunks.append(current)
                    current = ""
                for start in range(0, len(para), chunk_size - overlap):
                    chunk = para[start: start + chunk_size]
                    if chunk:
                        chunks.append(chunk)
                continue

            if len(current) + len(para) + 1 > chunk_size:
                if current:
                    chunks.append(current)
                current = para
            else:
                current = (current + "\n" + para).strip() if current else para

        if current:
            chunks.append(current)

        return [c for c in chunks if len(c) > 20]