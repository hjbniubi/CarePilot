"""知识库注入 embedding、切片与启动失败行为。"""
import sys

import pytest
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings

from mcp.knowledge_base import KnowledgeBase


class FakeEmbeddingFunction(EmbeddingFunction):
    def __call__(self, input: Documents) -> Embeddings:  # noqa: A002
        return [[float(len(text) % 11), 1.0, 2.0, 3.0] for text in input]

    @staticmethod
    def name() -> str:
        return "fake-test-embedding"

    def get_config(self) -> dict:
        return {"model_name": "fake"}

    @staticmethod
    def build_from_config(config: dict):
        return FakeEmbeddingFunction()


@pytest.fixture
def kb(tmp_path):
    return KnowledgeBase(
        chroma_host="127.0.0.1",
        chroma_port=1,
        chroma_path=str(tmp_path),
        embedding_function=FakeEmbeddingFunction(),
        collection_name="kb_test",
        load_defaults=False,
    )


def test_collection_name_and_no_default_docs(kb):
    assert kb._collection.name == "kb_test"
    assert kb.doc_count == 0


def test_add_search_and_idempotent_add(kb):
    doc = {"title": "退款政策", "content": "支持七天无理由退款。" * 60}
    first = kb.add_documents([doc])
    second = kb.add_documents([doc])

    assert first == second == 2
    assert kb.doc_count == 2

    hits = kb.search("退款怎么处理", top_k=3)
    assert len(hits) == 2
    assert hits[0]["title"] == "退款政策"
    assert {"title", "content", "score", "chunk"} <= set(hits[0])


def test_chunk_boundaries():
    kb = object.__new__(KnowledgeBase)
    assert kb._chunk_text("短文本") == ["短文本"]
    assert kb._chunk_text("   ") == []

    long_text = "。".join(f"第{i}句内容" for i in range(200))
    chunks = kb._chunk_text(long_text)
    assert len(chunks) > 1
    assert all(len(chunk) <= 500 for chunk in chunks)


def test_zh_backend_fails_fast_without_dependency(monkeypatch, tmp_path):
    monkeypatch.setenv("EMBEDDING_BACKEND", "zh")
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)

    with pytest.raises(RuntimeError, match="sentence-transformers"):
        KnowledgeBase(
            chroma_host="127.0.0.1",
            chroma_port=1,
            chroma_path=str(tmp_path),
            collection_name="kb_fail",
            load_defaults=False,
        )
