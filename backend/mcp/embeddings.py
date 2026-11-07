"""生产与评测共用的中文 Embedding Function。

ChromaDB 默认的 all-MiniLM-L6-v2 是纯英文模型，中文短查询的向量接近随机，
因此知识库在生产环境也必须显式注入中文 embedding，而不是依赖默认模型。

通过 EMBEDDING_BACKEND=zh 启用；模型可用 EMBEDDING_MODEL 覆盖。
"""
from __future__ import annotations

import logging
import os

# 国内环境 huggingface.co 不可达，默认走镜像；必须在 import sentence_transformers 前设置。
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

from chromadb.api.types import Documents, EmbeddingFunction, Embeddings

logger = logging.getLogger(__name__)

DEFAULT_ZH_MODEL = "BAAI/bge-small-zh-v1.5"


class ChineseEmbeddingFunction(EmbeddingFunction):
    """包装 sentence-transformers 的中文模型，供 ChromaDB 使用（懒加载）。"""

    def __init__(self, model_name: str = DEFAULT_ZH_MODEL):
        self._model_name = model_name
        self._model = None

    def _ensure_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            logger.info(f"加载中文 embedding 模型: {self._model_name}")
            self._model = SentenceTransformer(self._model_name)
        return self._model

    def __call__(self, input: Documents) -> Embeddings:  # noqa: A002 - ChromaDB 的签名
        model = self._ensure_model()
        vectors = model.encode(
            list(input),
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [v.tolist() for v in vectors]

    # ── ChromaDB 需要的元信息接口 ────────────────────────────────────────────

    @staticmethod
    def name() -> str:
        return "carepilot-chinese-embedding"

    def get_config(self) -> dict:
        return {"model_name": self._model_name}

    @staticmethod
    def build_from_config(config: dict) -> "ChineseEmbeddingFunction":
        return ChineseEmbeddingFunction(
            model_name=config.get("model_name", DEFAULT_ZH_MODEL)
        )


def make_zh_embedding(model_name: str | None = None) -> ChineseEmbeddingFunction:
    """构造中文 embedding；依赖缺失时立即失败，避免静默退回英文模型。"""
    try:
        import sentence_transformers  # noqa: F401
    except ImportError as ex:
        raise RuntimeError(
            "EMBEDDING_BACKEND=zh 需要 sentence-transformers，"
            "请先安装 requirements-embedding.txt"
        ) from ex
    return ChineseEmbeddingFunction(model_name or DEFAULT_ZH_MODEL)
