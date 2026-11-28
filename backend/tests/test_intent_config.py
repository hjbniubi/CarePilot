"""阶段三测试：意图消融配置、LLM 故障注入降级与多 Agent 路由模式开关。"""
import asyncio

from agents.agent_orchestrator import AgentOrchestrator, AgentType, Request
from core.intent_recognizer import IntentCategory, IntentConfig, IntentRecognizer


def test_intent_config_defaults_match_production():
    cfg = IntentConfig()
    assert cfg.weights == (0.7, 0.2, 0.1)
    assert cfg.use_embedding is True
    assert cfg.use_pattern is True
    assert cfg.use_few_shot is True
    assert cfg.pattern_refine is True
    assert cfg.threshold == 0.5


def test_intent_llm_failure_injection_degrades_vs_llm_only():
    # A6: full + LLM down → 应通过 Embedding / Pattern 降级输出有效意图
    full_rec = IntentRecognizer(api_key="test-key", config=IntentConfig())
    res_full = asyncio.run(full_rec.recognize("我要申请退款", inject_llm_failure=True))
    assert res_full.intent != IntentCategory.OTHER
    assert res_full.confidence > 0

    # A7: llm_only + LLM down → 关闭 Embedding 与 Pattern，应退化为 OTHER
    llm_only_cfg = IntentConfig(weights=(1.0, 0.0, 0.0), use_embedding=False, use_pattern=False)
    llm_only_rec = IntentRecognizer(api_key="test-key", config=llm_only_cfg)
    res_only = asyncio.run(llm_only_rec.recognize("我要申请退款", inject_llm_failure=True))
    assert res_only.intent == IntentCategory.OTHER
    assert res_only.confidence == 0.0


def test_orchestrator_router_modes():
    req = Request(
        message="应用崩溃报500错误，而且刚才还重复扣款了，请帮我退款",
        user_id="u1",
        conv_id="c1",
        intent=IntentCategory.PAYMENT_ISSUE,
        intent_confidence=0.9,
    )

    # B0: single → 强制路由到 GeneralAgent 且无辅助 Agent
    orch_single = AgentOrchestrator(api_key="test-key", router_mode="single")
    d_single = orch_single._route_decision(req)
    assert d_single.primary_agent == AgentType.GENERAL
    assert d_single.supporting_agents == []

    # B1: intent → 按意图路由到专属 Agent，但禁用并行协作
    orch_intent = AgentOrchestrator(api_key="test-key", router_mode="intent")
    d_intent = orch_intent._route_decision(req)
    assert d_intent.primary_agent != AgentType.GENERAL
    assert d_intent.supporting_agents == []

    # B2: intent_parallel → 默认模式，复合问题触发多 Agent 并行协作
    orch_parallel = AgentOrchestrator(api_key="test-key", router_mode="intent_parallel")
    d_parallel = orch_parallel._route_decision(req)
    assert d_parallel.primary_agent != AgentType.GENERAL
    assert len(d_parallel.supporting_agents) >= 1
