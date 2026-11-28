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


class FakeIdempRedis:
    def __init__(self):
        self.store = {}

    async def incr(self, key: str) -> int:
        return 1

    async def expire(self, key: str, ttl: int) -> bool:
        return True

    async def set(self, key: str, value: str, nx: bool = False, ex: int = 0):
        if nx and key in self.store:
            return False
        self.store[key] = value
        return True

    async def get(self, key: str):
        return self.store.get(key)

    async def delete(self, key: str):
        self.store.pop(key, None)


def test_chat_idempotency_deduplicates_retries(monkeypatch):
    calls = {"run": 0, "add_message": 0}

    class CountingOrchestrator(FakeOrchestrator):
        async def run(self, req):
            calls["run"] += 1
            return await super().run(req)

    class CountingMemory(FakeMemory):
        def __init__(self):
            self._redis = FakeIdempRedis()

        async def add_message(self, *args, **kwargs):
            calls["add_message"] += 1
            return None

    mem = CountingMemory()
    monkeypatch.setattr(main, "_orchestrator", CountingOrchestrator())
    monkeypatch.setattr(main, "_memory", mem)
    client = TestClient(main.app)

    payload = {"message": "我要退款", "user_id": "u1", "client_msg_id": "msg-001"}
    r1 = client.post("/chat", json=payload)
    r2 = client.post("/chat", json=payload)

    assert r1.status_code == 200
    assert r2.status_code == 200
    assert r1.json() == r2.json()
    assert calls["run"] == 1
    assert calls["add_message"] == 2  # 仅首次写入 user + assistant

    # 模拟正在处理中的重复提交 → 409
    mem._redis.store["idemp:chat:u1:msg-busy"] = "PROCESSING"
    r_busy = client.post("/chat", json={"message": "我要退款", "user_id": "u1", "client_msg_id": "msg-busy"})
    assert r_busy.status_code == 409


def test_chat_stream_sse_event_order(monkeypatch):
    monkeypatch.setattr(main, "_orchestrator", FakeOrchestrator())
    monkeypatch.setattr(main, "_memory", FakeMemory())
    client = TestClient(main.app)

    resp = client.post("/chat/stream", json={"message": "我要退款", "user_id": "u1"})
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")

    events = [
        line.split(":", 1)[1].strip()
        for line in resp.text.splitlines()
        if line.startswith("event:")
    ]
    assert events[0] == "intent"
    assert events[1] == "tool"
    assert "delta" in events
    assert events[-1] == "done"
    assert "可以退款" in resp.text
