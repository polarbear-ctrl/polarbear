from typing import Optional
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from service.chat_service import ChatService

router = APIRouter(prefix="/api", tags=["chat"])
_svc   = ChatService()


class ConversationCreate(BaseModel):
    username:  Optional[str] = None
    title:     str           = "新对话"
    model:     str           = "glm-4.7"


class SendMessageRequest(BaseModel):
    conversation_id: int
    content:         str
    model:           str           = "glm-4.7"
    username:        Optional[str] = None   # 用于 RAG 用户隔离
    use_rag:         bool          = True   # 是否启用 RAG 检索


@router.post("/conversations")
def create_conversation(body: ConversationCreate):
    """创建新对话，返回对话元数据"""
    return _svc.create_conversation(body.username, body.title, body.model)


@router.get("/conversations")
def get_conversations(username: Optional[str] = None):
    """获取指定用户的全部对话列表"""
    return _svc.get_conversations(username)


@router.delete("/conversations/{conv_id}")
def delete_conversation(conv_id: int):
    """删除对话及其所有消息"""
    return _svc.delete_conversation(conv_id)


@router.get("/conversations/{conv_id}/messages")
def get_messages(conv_id: int):
    """获取对话的完整消息历史"""
    return _svc.get_messages(conv_id)


@router.post("/messages")
def send_message(body: SendMessageRequest):
    """
    发送消息并获取 AI 回复。
    若 use_rag=True 且用户有知识库文件，回复会基于检索到的文档片段。
    响应 data 中包含 rag_sources 字段，列出引用的文件来源。
    """
    try:
        return _svc.send_message(
            conv_id=body.conversation_id,
            content=body.content,
            model=body.model,
            username=body.username or "anonymous",
            use_rag=body.use_rag,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"模型调用失败: {str(e)}")