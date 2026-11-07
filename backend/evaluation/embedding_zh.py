"""评测侧中文 Embedding 入口。

实现已移到 mcp/embeddings.py，生产和评测共用同一份，避免两套逻辑漂移。
"""
from __future__ import annotations

import os

from mcp.embeddings import (  # noqa: F401 - 兼容旧的导入路径
    DEFAULT_ZH_MODEL,
    ChineseEmbeddingFunction,
    make_zh_embedding,
)


def make_eval_embedding_function() -> ChineseEmbeddingFunction:
    """按环境变量构造评测用 embedding；CAREPILOT_EVAL_EMBED_MODEL 可覆盖模型。"""
    model_name = os.getenv("CAREPILOT_EVAL_EMBED_MODEL", "").strip() or DEFAULT_ZH_MODEL
    return make_zh_embedding(model_name)
