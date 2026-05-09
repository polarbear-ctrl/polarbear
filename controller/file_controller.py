from typing import Optional
from fastapi import APIRouter, UploadFile, File, HTTPException, Form
from fastapi.responses import FileResponse
from service.file_service import FileService
from service.rag_service import RAGService

router  = APIRouter(prefix="/api", tags=["file"])
_svc    = FileService()
_rag    = RAGService()


@router.post("/files/upload")
async def upload_files(
    username: Optional[str] = Form(None),
    files: list[UploadFile] = File(...),
):
    """
    批量上传文件（multipart/form-data）。
    上传成功后自动触发 RAG 索引构建（异步，不阻塞响应）。
    返回所有上传文件的元数据列表。
    """
    result = await _svc.upload_files(username or "anonymous", files)

    if result["code"] == 200:
        # 同步建索引（文件较小时耗时可接受；大文件建议改为后台任务）
        for record in result["data"]:
            try:
                _rag.index_file(record["id"])
            except Exception:
                pass  # 索引失败不影响上传结果

    if result["code"] not in (200, 413):
        raise HTTPException(status_code=result["code"], detail=result["message"])

    return result


@router.get("/files")
def get_files(username: Optional[str] = None):
    """获取指定用户的文件列表"""
    return _svc.get_files(username or "")


@router.get("/files/{file_id}/download")
def download_file(file_id: int):
    """
    下载指定文件，浏览器触发保存对话框（Content-Disposition: attachment）。
    """
    path, record = _svc.get_download_info(file_id)
    if path is None:
        raise HTTPException(status_code=record["code"], detail=record["message"])

    return FileResponse(
        path=str(path),
        filename=record["filename"],
        media_type=record["mime_type"],
    )


@router.delete("/files/{file_id}")
def delete_file(file_id: int):
    """
    删除文件，同步清理对应的 Milvus 向量索引。
    """
    result, _ = _svc.delete_file(file_id)
    if result["code"] == 200:
        try:
            _rag.delete_index(file_id)
        except Exception:
            pass  # 向量清理失败不影响删除结果

    if result["code"] != 200:
        raise HTTPException(status_code=result["code"], detail=result["message"])

    return result