"""可插拔检索重排器：支持 Cross-Encoder 本地模型与外部 Rerank HTTP API。"""
import asyncio
import json
import logging
import os
from abc import ABC, abstractmethod
from typing import Any, List, Optional

import httpx

logger = logging.getLogger(__name__)


def _item_to_text(item: Any) -> str:
    if isinstance(item, dict):
        title = str(item.get("title", "")).strip()
        content = str(item.get("content", "")).strip()
        if title or content:
            return f"{title}\n{content}".strip()
        return json.dumps(item, ensure_ascii=False)
    return str(item)


class BaseReranker(ABC):
    """重排器抽象基类。"""

    @abstractmethod
    async def rerank(self, query: str, items: List[Any], top_k: int) -> List[Any]:
        raise NotImplementedError


class CrossEncoderReranker(BaseReranker):
    """基于本地 Cross-Encoder（sentence-transformers）的轻量重排器。"""

    def __init__(self, model_name: str = "BAAI/bge-reranker-v2-m3", model: Optional[Any] = None):
        self.model_name = model_name
        self._model = model

    def _get_model(self) -> Any:
        if self._model is None:
            from sentence_transformers import CrossEncoder
            self._model = CrossEncoder(self.model_name)
        return self._model

    def _score_sync(self, query: str, docs: List[str]) -> List[float]:
        model = self._get_model()
        pairs = [(query, d) for d in docs]
        scores = model.predict(pairs)
        return [float(s) for s in scores]

    async def rerank(self, query: str, items: List[Any], top_k: int) -> List[Any]:
        if len(items) <= top_k:
            return items
        try:
            docs = [_item_to_text(x) for x in items]
            scores = await asyncio.to_thread(self._score_sync, query, docs)
            ranked = sorted(zip(items, scores), key=lambda pair: pair[1], reverse=True)
            return [item for item, _ in ranked[:top_k]]
        except Exception as ex:
            logger.warning(f"Cross-Encoder 重排失败，降级返回原顺序: {ex}")
            return items[:top_k]


class APIReranker(BaseReranker):
    """兼容 Cohere / Jina / SiliconFlow 格式的外部 Rerank HTTP API 重排器。"""

    def __init__(
        self,
        api_url: str,
        api_key: str = "",
        model: str = "BAAI/bge-reranker-v2-m3",
        timeout_s: float = 5.0,
    ):
        self.api_url = api_url
        self.api_key = api_key
        self.model = model
        self.timeout_s = timeout_s

    async def rerank(self, query: str, items: List[Any], top_k: int) -> List[Any]:
        if len(items) <= top_k:
            return items
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {
            "model": self.model,
            "query": query,
            "documents": [_item_to_text(x) for x in items],
            "top_n": top_k,
        }
        try:
            async with httpx.AsyncClient(timeout=self.timeout_s) as client:
                resp = await client.post(self.api_url, json=payload, headers=headers)
                resp.raise_for_status()
                body = resp.json()
            results = body.get("results", [])
            ranked = []
            for entry in results:
                idx = entry.get("index")
                if isinstance(idx, int) and 0 <= idx < len(items):
                    ranked.append(items[idx])
            return ranked[:top_k] if ranked else items[:top_k]
        except Exception as ex:
            logger.warning(f"API 重排失败，降级返回原顺序: {ex}")
            return items[:top_k]


def build_reranker(backend: Optional[str] = None) -> Optional[BaseReranker]:
    """
    根据 RERANK_BACKEND 环境变量构造重排器：
      - llm（默认）：返回 None，由 MCPToolManager 使用内置 LLM 重排
      - cross_encoder：本地 CrossEncoderReranker
      - api：外部 APIReranker（需配置 RERANK_API_URL）
    """
    mode = (backend if backend is not None else os.getenv("RERANK_BACKEND", "llm")).strip().lower()
    if mode == "cross_encoder":
        model_name = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-v2-m3").strip()
        return CrossEncoderReranker(model_name=model_name)
    if mode == "api":
        api_url = os.getenv("RERANK_API_URL", "").strip()
        if not api_url:
            logger.warning("RERANK_BACKEND=api 但未配置 RERANK_API_URL，回退为 LLM 重排")
            return None
        return APIReranker(
            api_url=api_url,
            api_key=os.getenv("RERANK_API_KEY", "").strip(),
            model=os.getenv("RERANK_MODEL", "BAAI/bge-reranker-v2-m3").strip(),
        )
    return None
