import hashlib
from pymilvus import MilvusClient
from pymilvus.model.hybrid import BGEM3EmbeddingFunction

COLLECTION_NAME = "rag_knowledge"
MILVUS_URI      = "http://localhost:19530/"   # Milvus Lite 本地单文件模式，无需独立部署
VECTOR_DIM      = 1024                  # BGE-M3 dense 向量维度


class MilvusService:
    """
    向量数据库操作层。
    封装 BGE-M3 Embedding 模型 + Milvus Lite 的所有读写操作。
    单例模式，Embedding 模型只加载一次（首次约需下载 ~500MB 权重）。
    """

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._client   = None
            cls._instance._embedder = None
        return cls._instance

    # ── 懒初始化 ──────────────────────────────

    def _get_client(self) -> MilvusClient:
        if self._client is None:
            self._client = MilvusClient(MILVUS_URI)
            self._ensure_collection()
        return self._client

    def _get_embedder(self) -> BGEM3EmbeddingFunction:
        """首次调用时自动下载 BGE-M3 权重，之后复用"""
        if self._embedder is None:
            self._embedder = BGEM3EmbeddingFunction(
                model_name="BAAI/bge-m3",
                device="cpu",     # 有 GPU 可改为 "cuda"
                use_fp16=False,
            )
        return self._embedder

    def _ensure_collection(self):
        """Collection 不存在时自动建表，指定 COSINE 相似度"""
        client = self._client
        if not client.has_collection(COLLECTION_NAME):
            client.create_collection(
                collection_name=COLLECTION_NAME,
                dimension=VECTOR_DIM,
                metric_type="COSINE",
                auto_id=True,
            )

    # ── Embedding ─────────────────────────────

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """批量 embed 文档片段，返回 dense 向量列表"""
        output = self._get_embedder().encode_documents(texts)
        return output["dense"]

    def embed_query(self, text: str) -> list[float]:
        """embed 单条查询，返回 dense 向量"""
        output = self._get_embedder().encode_queries([text])
        return output["dense"][0]

    # ── 写入 ──────────────────────────────────

    def insert_chunks(
        self,
        username: str,
        file_id: int,
        filename: str,
        chunks: list[str],
    ) -> int:
        """
        将文本块批量 embed 后插入 Milvus。
        每条记录含向量、原文、来源信息、内容 hash（用于去重）。
        返回实际插入条数。
        """
        if not chunks:
            return 0

        vectors = self.embed_documents(chunks)
        client  = self._get_client()

        data = [
            {
                "vector":   vectors[i],
                "text":     chunks[i],
                "username": username,
                "file_id":  file_id,
                "filename": filename,
                "chunk_id": i,
                "hash":     hashlib.md5(chunks[i].encode()).hexdigest(),
            }
            for i in range(len(chunks))
        ]

        res = client.insert(collection_name=COLLECTION_NAME, data=data)
        return len(res.get("ids", []))

    # ── 检索 ──────────────────────────────────

    def search(
        self,
        query: str,
        username: str,
        top_k: int = 5,
        score_threshold: float = 0.4,
    ) -> list[dict]:
        """
        向量相似度检索，按用户隔离。
        返回格式：[{"text", "filename", "chunk_id", "score"}, ...]
        score_threshold 过滤低相关度结果。
        """
        vector = self.embed_query(query)
        client = self._get_client()

        results = client.search(
            collection_name=COLLECTION_NAME,
            data=[vector],
            limit=top_k,
            filter=f'username == "{username}"',
            output_fields=["text", "filename", "chunk_id"],
            search_params={"metric_type": "COSINE"},
        )

        hits = []
        for hit in results[0]:
            score = hit.get("distance", 0)
            if score >= score_threshold:
                hits.append({
                    "text":     hit["entity"]["text"],
                    "filename": hit["entity"]["filename"],
                    "chunk_id": hit["entity"]["chunk_id"],
                    "score":    round(score, 4),
                })
        return hits

    # ── 删除 ──────────────────────────────────

    def delete_by_file_id(self, file_id: int):
        """删除某文件的全部向量（文件删除时同步调用）"""
        client = self._get_client()
        client.delete(
            collection_name=COLLECTION_NAME,
            filter=f"file_id == {file_id}",
        )

    # ── 查询已索引文件 ────────────────────────

    def get_indexed_file_ids(self, username: str) -> list[int]:
        """返回该用户已有向量记录的 file_id 去重列表"""
        client  = self._get_client()
        results = client.query(
            collection_name=COLLECTION_NAME,
            filter=f'username == "{username}"',
            output_fields=["file_id"],
            limit=10000,
        )
        return list({r["file_id"] for r in results})