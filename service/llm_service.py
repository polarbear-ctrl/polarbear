import os
from openai import OpenAI

RAG_SYSTEM_PROMPT = """\
你是一个专业的文档问答助手。
回答时请优先基于下方【参考资料】中的内容作答。
如果资料中没有相关信息，请如实告知用户，不要编造内容。
引用内容时请注明来源文件名。

【参考资料】
{context}
"""


class LLMService:
    """
    大语言模型调用层（兼容 OpenAI 接口的智谱 GLM）。
    支持通过 rag_context 参数注入检索到的文档片段作为 system prompt，
    实现 RAG 增强问答。
    """

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._client = None
        return cls._instance

    GLM_CONFIG = {
        "base_url":    "https://open.bigmodel.cn/api/coding/paas/v4",
        "api_key_env": "ZHIPU_API_KEY",
    }

    def _get_client(self) -> OpenAI:
        if self._client is None:
            api_key = os.getenv(self.GLM_CONFIG["api_key_env"])
            if not api_key:
                raise ValueError("未设置 ZHIPU_API_KEY 环境变量")
            self._client = OpenAI(
                api_key=api_key,
                base_url=self.GLM_CONFIG["base_url"],
            )
        return self._client

    def chat(
        self,
        model: str,
        history: list[dict],
        user_message: str,
        max_tokens: int = 1024,
        rag_context: str = "",
    ) -> dict:
        """
        调用 GLM 模型。

        参数：
          model        — 模型名称，如 "glm-4.7"
          history      — 历史消息列表 [{"role": ..., "content": ...}]
          user_message — 当前用户输入
          rag_context  — RAG 检索到的文档片段（非空时作为 system prompt 注入）

        返回：
          {"content": str, "tokens": int}
        """
        messages = []

        # 有检索结果时注入 RAG system prompt
        if rag_context:
            messages.append({
                "role":    "system",
                "content": RAG_SYSTEM_PROMPT.format(context=rag_context),
            })

        messages += history + [{"role": "user", "content": user_message}]

        client = self._get_client()
        resp   = client.chat.completions.create(
            model=model,
            messages=messages,
            max_tokens=max_tokens,
        )

        content = resp.choices[0].message.content
        tokens  = getattr(getattr(resp, "usage", None), "total_tokens", 0)

        return {
            "content": content.strip() if content else "",
            "tokens":  tokens,
        }