"""管理接口鉴权、Redis 限流、输入长度校验与 /eval/run 并发锁测试。"""
import asyncio

from fastapi.testclient import TestClient

import api.main as main


class FakeSkillManager:
    def reload(self):
        return None

    def summary(self):
        return {"loaded": 3}


class FakeRedis:
    def __init__(self, fail: bool = False):
        self.fail = fail
        self.counts = {}
        self.expiries = {}

    async def incr(self, key: str) -> int:
        if self.fail:
            raise RuntimeError("redis down")
        self.counts[key] = self.counts.get(key, 0) + 1
        return self.counts[key]

    async def expire(self, key: str, ttl: int) -> bool:
        self.expiries[key] = ttl
        return True


class FakeMemoryWithRedis:
    def __init__(self, redis_client):
        self._redis = redis_client

    async def get_context(self, *args, **kwargs):
        class Ctx:
            recent_messages = []
            def to_prompt_text(self):
                return ""
        return Ctx()

    async def add_message(self, *args, **kwargs):
        return None

    async def update_profile(self, *args, **kwargs):
        return None


class FakeOrchestrator:
    async def recognize_intent(self, message, history=None):
        from core.intent_recognizer import IntentCategory
        class R:
            intent = IntentCategory.QUERY
            intent_group = "query"
            urgency = None
            confidence = 0.9
            entities = {}
            source_scores = {}
        return R()

    async def run(self, req):
        from agents.agent_orchestrator import AgentType
        class R:
            request_id = "req-sec"
            response = "ok"
            intent = None
            agent_type = AgentType.GENERAL
            agent_types = [AgentType.GENERAL]
            primary_agent = AgentType.GENERAL
            supporting_agents = []
            tools_used = []
            routing_reason = "intent"
            routing_confidence = 0.9
            escalated = False
            latency_ms = 10.0
        return R()


def test_admin_api_key_protection(monkeypatch):
    monkeypatch.setenv("CAREPILOT_ADMIN_API_KEY", "secret-123")
    monkeypatch.setattr(main, "_skill_manager", FakeSkillManager())
    monkeypatch.setattr(main, "_orchestrator", None)
    client = TestClient(main.app)

    assert client.post("/skills/reload").status_code == 401
    assert client.post("/skills/reload", headers={"X-API-Key": "wrong"}).status_code == 401
    ok = client.post("/skills/reload", headers={"X-API-Key": "secret-123"})
    assert ok.status_code == 200
    assert ok.json() == {"loaded": 3}


def test_chat_rate_limit_and_fail_open(monkeypatch):
    fake_redis = FakeRedis()
    monkeypatch.setattr(main, "_orchestrator", FakeOrchestrator())
    monkeypatch.setattr(main, "_memory", FakeMemoryWithRedis(fake_redis))
    client = TestClient(main.app)

    # 默认限流 20 次，第 21 次应返回 429
    for _ in range(20):
        r = client.post("/chat", json={"message": "hi"}, headers={"X-User-Id": "u_limit"})
        assert r.status_code == 200
    blocked = client.post("/chat", json={"message": "hi"}, headers={"X-User-Id": "u_limit"})
    assert blocked.status_code == 429

    # Redis 故障时应降级放行（fail-open）
    monkeypatch.setattr(main, "_memory", FakeMemoryWithRedis(FakeRedis(fail=True)))
    ok = client.post("/chat", json={"message": "hi"}, headers={"X-User-Id": "u_limit"})
    assert ok.status_code == 200


def test_chat_message_length_limit(monkeypatch):
    monkeypatch.setattr(main, "_orchestrator", FakeOrchestrator())
    monkeypatch.setattr(main, "_memory", FakeMemoryWithRedis(None))
    client = TestClient(main.app)

    too_long = client.post("/chat", json={"message": "a" * 2001})
    assert too_long.status_code == 422


def test_eval_run_concurrency_lock(monkeypatch):
    monkeypatch.delenv("CAREPILOT_ADMIN_API_KEY", raising=False)
    monkeypatch.setattr(main, "_evaluator", object())
    lock = asyncio.Lock()
    monkeypatch.setattr(main, "_eval_lock", lock)

    async def _acquire():
        await lock.acquire()

    asyncio.run(_acquire())
    try:
        client = TestClient(main.app)
        resp = client.post("/eval/run")
        assert resp.status_code == 429
    finally:
        lock.release()
