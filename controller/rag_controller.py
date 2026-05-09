from typing import Optional
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from service.rag_service import RAGService

router = APIRouter(prefix="/api/rag", tags=["rag"])
_svc   = RAGService()


class IndexRequest(BaseModel):
    file_id: int


class SearchRequest(BaseModel):
    query:    str
    username: str
    top_k:    int = 5


@router.post("/index")
def index_file(body: IndexRequest):
    """
    手动触发指定文件的向量索引构建。
    支持重复调用（幂等），会先清除旧索引再重建。
    返回分块数量等构建信息。
    """
    result = _svc.index_file(body.file_id)
    if result["code"] != 200:
        raise HTTPException(status_code=result["code"], detail=result["message"])
    return result


@router.delete("/index/{file_id}")
def delete_index(file_id: int):
    """删除指定文件的向量索引（不删除原文件）"""
    return _svc.delete_index(file_id)


@router.get("/files")
def get_indexed_files(username: Optional[str] = None):
    """
    查询指定用户已建立向量索引的文件列表。
    前端知识库管理页面可调用此接口展示已入库文件。
    """
    return _svc.get_indexed_files(username or "")


@router.post("/search")
def search(body: SearchRequest):
    """
    直接执行向量检索（调试 / 测试用）。
    返回最相关的 top_k 文本片段及其来源和相关度得分。
    """
    hits = _svc.retrieve(body.query, body.username, body.top_k)
    return {"code": 200, "message": "ok", "data": hits}