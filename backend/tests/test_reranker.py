"""阶段二测试：可插拔重排器（Cross-Encoder / API / 降级）、模型分层与 IntentRecognizer 复用。"""
import asyncio

import api.main as main
from agents.agent_orchestrator import AgentOrchestrator
from core.intent_recognizer import IntentRecognizer
from mcp.reranker import APIReranker, CrossEncoderReranker, build_reranker
from mcp.tool_manager import MCPToolManager


class FakeCrossEncoder:
    def predict(self, pairs):
        # 让包含 "退款" 的文档得分最高
        return [0.95 if "退款" in doc else 0.1 for _, doc in pairs]


class FailingCrossEncoder:
    def predict(self, pairs):
        raise RuntimeError("model error")


def test_cross_encoder_reranker_sorts_and_falls_back():
    items = [
        {"title": "物流", "content": "配送时间说明"},
        {"title": "退款政策", "content": "7天无理由退款"},
        {"title": "登录", "content": "401错误排查"},
    ]

    reranker = CrossEncoderReranker(model=FakeCrossEncoder())
    top2 = asyncio.run(reranker.rerank("怎么退款", items, top_k=2))
    assert len(top2) == 2
    assert top2[0]["title"] == "退款政策"

    # 异常时降级返回原始前 top_k
    broken = CrossEncoderReranker(model=FailingCrossEncoder())
    fallback = asyncio.run(broken.rerank("怎么退款", items, top_k=2))
    assert [x["title"] for x in fallback] == ["物流", "退款政策"]


def test_build_reranker_modes(monkeypatch):
    assert build_reranker("llm") is None
    assert isinstance(build_reranker("cross_encoder"), CrossEncoderReranker)

    monkeypatch.delenv("RERANK_API_URL", raising=False)
    assert build_reranker("api") is None

    monkeypatch.setenv("RERANK_API_URL", "https://rerank.example/v1/rerank")
    api_rr = build_reranker("api")
    assert isinstance(api_rr, APIReranker)


def test_tool_manager_delegates_to_custom_reranker():
    items = [
        {"title": "A", "content": "无关内容"},
        {"title": "B", "content": "退款说明"},
        {"title": "C", "content": "其他"},
    ]
    tm = MCPToolManager(
        api_key="test-key",
        model="fast-model",
        reranker=CrossEncoderReranker(model=FakeCrossEncoder()),
    )
    res = asyncio.run(tm._rerank("退款", items, top_k=1))
    assert len(res) == 1
    assert res[0]["title"] == "B"


def test_model_tiering_and_shared_intent_recognizer(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setenv("MAIN_MODEL", "main-pro")
    monkeypatch.setenv("FAST_MODEL", "fast-mini")

    cfg = main._anthropic_cfg()
    assert cfg["main_model"] == "main-pro"
    assert cfg["fast_model"] == "fast-mini"

    shared_recognizer = IntentRecognizer(api_key="test-key", model=cfg["fast_model"])
    orch = AgentOrchestrator(
        api_key="test-key",
        model=cfg["main_model"],
        intent_recognizer=shared_recognizer,
        fast_model=cfg["fast_model"],
    )
    assert orch._intent_recognizer is shared_recognizer
    assert orch._intent_recognizer.model == "fast-mini"
