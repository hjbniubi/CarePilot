"""API 契约与 CORS 白名单的回归测试（LLM 全部用 fake 替代）。"""
from fastapi.testclient import TestClient

import api.main as main
from agents.agent_orchestrator import AgentType
from core.intent_recognizer import IntentCategory


class FakeContext:
    recent_messages = []

    def to_prompt_text(self) -> str:
        return ""


class FakeMemory:
    async def get_context(self, *args, **kwargs):
        return FakeContext()

    async def add_message(self, *args, **kwargs):
        return None

    async def update_profile(self, *args, **kwargs):
        return None


class FakeIntentResult:
    intent = IntentCategory.REFUND
    intent_group = "billing"
    urgency = None
    confidence = 0.9
    entities = {"order_id": ["A1"]}
    source_scores = {"llm": 0.9}


class FakeOrchestratorResult:
    request_id = "req-1"
    response = "可以退款"
    intent = IntentCategory.REFUND
    agent_type = AgentType.BILLING
    agent_types = [AgentType.BILLING]
    primary_agent = AgentType.BILLING
    supporting_agents = []
    tools_used = ["search_knowledge_base"]
    routing_reason = "intent"
    routing_confidence = 0.9
    escalated = False
    latency_ms = 123.4


class FakeOrchestrator:
    async def recognize_intent(self, message, history=None):
        return FakeIntentResult()

    async def run(self, req):
        return FakeOrchestratorResult()


def test_chat_returns_503_when_not_ready(monkeypatch):
    monkeypatch.setattr(main, "_orchestrator", None)
    monkeypatch.setattr(main, "_memory", None)

    response = TestClient(main.app).post("/chat", json={"message": "你好"})

    assert response.status_code == 503


def test_chat_maps_orchestrator_result(monkeypatch):
    monkeypatch.setattr(main, "_orchestrator", FakeOrchestrator())
    monkeypatch.setattr(main, "_memory", FakeMemory())

    response = TestClient(main.app).post(
        "/chat", json={"message": "我要退款", "user_id": "u1"}
    )

    assert response.status_code == 200
    body = response.json()
    assert body["response"] == "可以退款"
    assert body["intent"] == IntentCategory.REFUND.value
    assert body["intent_group"] == "billing"
    assert body["agent_type"] == AgentType.BILLING.value
    assert body["knowledge_used"] is True
    assert body["entities"] == {"order_id": ["A1"]}


def test_cors_whitelist_blocks_unknown_origin():
    client = TestClient(main.app)
    allowed = main._cors_origins[0]

    blocked = client.get("/health", headers={"Origin": "http://evil.example"})
    assert blocked.headers.get("access-control-allow-origin") is None

    permitted = client.get("/health", headers={"Origin": allowed})
    assert permitted.headers.get("access-control-allow-origin") == allowed
