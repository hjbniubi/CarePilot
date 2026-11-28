"""监控指标与 Agent hook 的回归测试。"""
import asyncio

import pytest
from prometheus_client import CollectorRegistry

from agents.agent_orchestrator import AgentStats, EscalationAgent, GeneralAgent, Request
from monitor.performance_monitor import PerformanceMonitor, Severity


class FakeOrchestrator:
    def get_stats(self):
        return {
            "technical_0": {
                "total": 4,
                "success_rate": 0.75,
                "avg_ms": 2400.0,
                "monitor_penalty": 0.0,
                "routing_score": 0.7,
                "role": "技术",
                "workflow": [],
            }
        }

    def update_routing_penalties(self, penalties):
        self.penalties = penalties


class FakeToolManager:
    def get_stats(self):
        return {
            "knowledge_search": {
                "success_rate": 0.5,
                "avg_latency_ms": 900.0,
                "consecutive_fails": 4,
                "circuit_state": "open",
            }
        }


def _sample(reg, name, labels):
    return reg.get_sample_value(name, labels)


def test_record_request_counts_events_not_polls():
    reg = CollectorRegistry()
    monitor = PerformanceMonitor(None, None, registry=reg)

    monitor.record_request("technical", 1200.0, True)
    monitor.record_request("technical", 800.0, False)
    monitor.record_request("billing", 1500.0, True)

    assert _sample(reg, "requests_total", {"agent": "technical", "status": "success"}) == 1
    assert _sample(reg, "requests_total", {"agent": "technical", "status": "error"}) == 1
    assert _sample(reg, "agent_latency_ms_count", {"agent": "technical"}) == 2
    assert _sample(reg, "agent_latency_ms_sum", {"agent": "technical"}) == 2000


def test_polling_updates_gauges_only():
    reg = CollectorRegistry()
    monitor = PerformanceMonitor(FakeOrchestrator(), FakeToolManager(), registry=reg)

    asyncio.run(monitor._collect())

    assert _sample(reg, "agent_avg_ms", {"agent": "technical_0"}) == 2400.0
    assert _sample(reg, "agent_success_rate", {"agent": "technical_0"}) == 0.75
    assert _sample(reg, "tool_avg_ms", {"tool": "knowledge_search"}) == 900.0
    # 轮询不应产生 Histogram 观测，否则 P95 又会变成「平均值的分布」
    assert _sample(reg, "agent_latency_ms_count", {"agent": "technical_0"}) is None


def test_base_agent_hook_success_and_failure(monkeypatch):
    agent = GeneralAgent(client=None, model="test-model")
    calls = []
    agent.set_metrics_hook(lambda *args: calls.append(args))
    req = Request(message="你好", user_id="u1", conv_id="c1")

    async def ok(_req):
        return "好的"

    monkeypatch.setattr(agent, "_call_llm", ok)
    asyncio.run(agent.handle(req))

    async def boom(_req):
        raise RuntimeError("llm down")

    monkeypatch.setattr(agent, "_call_llm", boom)
    asyncio.run(agent.handle(req))

    assert [(c[0], c[2]) for c in calls] == [("general", True), ("general", False)]
    assert all(c[1] >= 0 for c in calls)


def test_escalation_agent_reports_metrics():
    agent = EscalationAgent(client=None, model="test-model")
    calls = []
    agent.set_metrics_hook(lambda *args: calls.append(args))

    asyncio.run(agent.handle(Request(message="转人工", user_id="u1", conv_id="c1")))

    assert [(c[0], c[2]) for c in calls] == [("escalation", True)]


def _histogram_quantile(reg, name, labels, q):
    """按 Prometheus histogram_quantile 的线性插值算法从 _bucket 计算分位数。"""
    buckets = []
    for metric in reg.collect():
        for sample in metric.samples:
            if sample.name != f"{name}_bucket":
                continue
            if any(sample.labels.get(k) != v for k, v in labels.items()):
                continue
            le = sample.labels["le"]
            buckets.append((float("inf") if le == "+Inf" else float(le), sample.value))

    buckets.sort()
    total = buckets[-1][1] if buckets else 0.0
    if not total:
        return 0.0

    rank = q * total
    prev_le, prev_count = 0.0, 0.0
    for le, count in buckets:
        if count >= rank:
            if le == float("inf") or count == prev_count:
                return le if le != float("inf") else prev_le
            return prev_le + (le - prev_le) * (rank - prev_count) / (count - prev_count)
        prev_le, prev_count = le, count
    return prev_le


def test_p95_reflects_slow_tail():
    reg = CollectorRegistry()
    monitor = PerformanceMonitor(None, None, registry=reg)

    for _ in range(9):
        monitor.record_request("technical", 100.0, True)
    monitor.record_request("technical", 5000.0, True)

    samples = [100.0] * 9 + [5000.0]
    average = sum(samples) / len(samples)
    p95 = _histogram_quantile(reg, "agent_latency_ms", {"agent": "technical"}, 0.95)

    # 平均值会被慢请求拉高但仍远低于 P95；改前 Histogram 只收到平均值，慢尾不可见
    assert average < 1000
    assert p95 > 3000


# ── 补测：工具侧 Gauge、告警触发、降权闭环、路由分公式 ────────────────────────


def test_polling_sets_tool_success_rate_and_triggers_alerts():
    """TC-M1/M2：轮询写入工具成功率；成功率低于阈值必须触发 ERROR 告警。"""
    reg = CollectorRegistry()
    monitor = PerformanceMonitor(FakeOrchestrator(), FakeToolManager(), registry=reg)

    asyncio.run(monitor._collect())

    assert _sample(reg, "tool_success_rate", {"tool": "knowledge_search"}) == 0.5
    # success_rate=0.75 < 0.90 阈值 → 必须产生 ERROR 告警，metric 带 label 后缀
    assert any(
        a.metric == "agent_success_rate:technical_0" and a.severity == Severity.ERROR
        for a in monitor._alerts
    )


def test_routing_penalty_boundaries():
    """TC-M3：降权系数的三个边界——双达标为 0、单项封顶 0.5、叠加触全局上限 0.9。"""
    penalty = PerformanceMonitor._routing_penalty
    assert penalty(0.95, 1000) == pytest.approx(0.0)
    assert penalty(0.5, 1000) == pytest.approx(0.5)
    assert penalty(0.5, 10000) == pytest.approx(0.9)


def test_monitor_feedback_reaches_orchestrator():
    """TC-M4：Monitor→路由闭环——采集循环必须把降权按 get_stats() 同源 key 回传。"""
    orch = FakeOrchestrator()
    monitor = PerformanceMonitor(orch, FakeToolManager(), registry=CollectorRegistry())

    asyncio.run(monitor._collect())

    assert set(orch.penalties) == {"technical_0"}
    # sr=0.75 → min(0.5, (0.90-0.75)*2) = 0.3；avg_ms=2400 未超阈值不加延迟惩罚
    assert orch.penalties["technical_0"] == pytest.approx(0.3)


def test_agent_stats_routing_score_boundaries():
    """TC-M5：routing_score 公式边界——满分 1.0 与最大惩罚 0.9 下的下限 0.1。"""
    perfect = AgentStats(total=10, success=10, total_ms=0.0)
    assert perfect.routing_score() == pytest.approx(1.0)

    perfect.monitor_penalty = 0.9
    assert perfect.routing_score() == pytest.approx(0.1)


def test_llm_token_and_cost_monitoring():
    """验证分阶段 Token 统计、费用换算、Prometheus 指标及 /monitor 摘要。"""
    from types import SimpleNamespace
    from core.llm_utils import (
        clear_usage_hooks,
        get_llm_usage_summary,
        record_llm_usage,
        register_usage_hook,
        reset_llm_usage,
    )

    reset_llm_usage()
    clear_usage_hooks()
    reg = CollectorRegistry()
    monitor = PerformanceMonitor(FakeOrchestrator(), FakeToolManager(), registry=reg)
    register_usage_hook(monitor.record_llm_usage)

    try:
        record_llm_usage("intent", "deepseek-chat", SimpleNamespace(input_tokens=1000, output_tokens=100))
        record_llm_usage("rag_rerank", "deepseek-chat", {"input_tokens": 2000, "output_tokens": 50})

        summary = monitor.summary()["token_usage"]
        assert summary["total_calls"] == 2
        assert summary["total_input_tokens"] == 3000
        assert summary["total_output_tokens"] == 150
        assert summary["total_cost_usd"] > 0
        assert set(summary["by_stage"].keys()) == {"intent", "rag_rerank"}

        assert _sample(
            reg,
            "carepilot_llm_tokens_total",
            {"stage": "intent", "model": "deepseek-chat", "direction": "input"},
        ) == 1000
        assert _sample(
            reg,
            "carepilot_llm_tokens_total",
            {"stage": "rag_rerank", "model": "deepseek-chat", "direction": "output"},
        ) == 50
        assert _sample(
            reg,
            "carepilot_llm_cost_usd_total",
            {"stage": "intent", "model": "deepseek-chat"},
        ) > 0
    finally:
        clear_usage_hooks()
        reset_llm_usage()
