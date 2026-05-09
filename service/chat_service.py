from model.chat_db import ChatDB
from service.llm_service import LLMService
from service.rag_service import RAGService


class ChatService:
    """
    对话业务层。
    核心流程 send_message()：
      用户消息 → RAG 检索 → 拼装 context → 注入 LLM → 存储回复 → 返回（含引用来源）
    use_rag=False 时退化为普通对话，不做检索。
    """

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance.chat_db = ChatDB()
            cls._instance.llm     = LLMService()
            cls._instance.rag     = RAGService()
        return cls._instance

    # ── 对话管理 ──────────────────────────────

    def create_conversation(self, username: str | None, title: str, model: str) -> dict:
        username = username or "anonymous"
        conv = self.chat_db.create_conversation(username, title, model)
        return {"code": 200, "message": "ok", "data": conv}

    def get_conversations(self, username: str | None) -> dict:
        if not username:
            return {"code": 200, "message": "ok", "data": []}
        convs = self.chat_db.get_conversations(username)
        return {"code": 200, "message": "ok", "data": convs}

    def delete_conversation(self, conv_id: int) -> dict:
        ok = self.chat_db.delete_conversation(conv_id)
        if not ok:
            return {"code": 404, "message": "对话不存在", "data": None}
        return {"code": 200, "message": "已删除", "data": None}

    def get_messages(self, conv_id: int) -> dict:
        msgs = self.chat_db.get_messages(conv_id)
        return {"code": 200, "message": "ok", "data": msgs}

    # ── 发送消息（核心） ──────────────────────

    def send_message(
        self,
        conv_id: int,
        content: str,
        model: str,
        username: str = "anonymous",
        use_rag: bool = True,
    ) -> dict:
        """
        完整的 RAG 问答流程：
        1. 存储用户消息
        2. 取历史上下文（不含本条）
        3. 若 use_rag=True，向量检索 + 拼装 context
        4. 调用 LLM（带或不带 context）
        5. 存储 AI 回复
        6. 更新对话标题（首条消息时）
        7. 返回 AI 消息 + rag_sources（前端可展示引用来源）
        """
        # 1. 存储用户消息
        self.chat_db.add_message(conv_id, "user", content)

        # 2. 历史上下文（去掉刚存入的这条）
        history              = self.chat_db.get_history_for_llm(conv_id)
        history_without_last = history[:-1]

        # 3. RAG 检索
        rag_context = ""
        rag_hits    = []
        if use_rag:
            rag_hits    = self.rag.retrieve(content, username, top_k=5)
            rag_context = self.rag.build_context(rag_hits)

        # 4. 调用 LLM
        result = self.llm.chat(
            model=model,
            history=history_without_last,
            user_message=content,
            rag_context=rag_context,
        )

        # 5. 存储 AI 回复
        ai_msg = self.chat_db.add_message(
            conv_id, "assistant", result["content"], result["tokens"]
        )

        # 6. 更新对话标题
        all_msgs  = self.chat_db.get_messages(conv_id)
        new_title = (
            content[:20] + ("…" if len(content) > 20 else "")
            if len(all_msgs) <= 2 else None
        )
        self.chat_db.touch_conversation(conv_id, new_title)

        # 7. 返回（附 rag_sources 供前端展示）
        return {
            "code":    200,
            "message": "ok",
            "data": {
                **ai_msg,
                "rag_sources": [
                    {"filename": h["filename"], "score": h["score"]}
                    for h in rag_hits
                ],
            },
        }