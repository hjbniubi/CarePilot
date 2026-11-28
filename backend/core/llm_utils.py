"""LLM response helpers and token/cost usage tracking shared across providers."""
from typing import Any, Callable, Dict, Iterable, List, Tuple

# 每 100 万 Token 的估算单价（USD）：(input_price, output_price)
MODEL_PRICES: Dict[str, Tuple[float, float]] = {
    "deepseek-chat": (0.27, 1.10),
    "deepseek-reasoner": (0.55, 2.19),
    "claude-3-5-sonnet-20241022": (3.00, 15.00),
    "claude-3-5-haiku-20241022": (0.80, 4.00),
}

_USAGE_STATS: Dict[str, Dict[str, Any]] = {}
_USAGE_HOOKS: List[Callable[[str, str, int, int, float], None]] = []


def extract_text_content(content: Iterable[Any]) -> str:
    """Return text blocks from Anthropic-style response content."""
    texts: List[str] = []
    for block in content or []:
        if isinstance(block, str):
            texts.append(block)
            continue

        block_type = getattr(block, "type", None)
        text = getattr(block, "text", None)
        if isinstance(block, dict):
            block_type = block.get("type", block_type)
            text = block.get("text", text)

        if isinstance(text, str) and (block_type in (None, "text")):
            texts.append(text)

    return "\n".join(t for t in texts if t)


def register_usage_hook(hook: Callable[[str, str, int, int, float], None]) -> None:
    """注册 Token 使用回调（例如同步写入 Prometheus 指标）。"""
    if hook not in _USAGE_HOOKS:
        _USAGE_HOOKS.append(hook)


def clear_usage_hooks() -> None:
    """清空所有已注册的回调（主要用于测试隔离）。"""
    _USAGE_HOOKS.clear()


def reset_llm_usage() -> None:
    """重置内存中的 Token 与成本统计（主要用于测试隔离）。"""
    _USAGE_STATS.clear()


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    """按模型单价表估算本次调用费用（USD）。"""
    in_price, out_price = MODEL_PRICES.get(model, (0.0, 0.0))
    return (input_tokens / 1_000_000.0) * in_price + (output_tokens / 1_000_000.0) * out_price


def record_llm_usage(stage: str, model: str, usage: Any) -> Dict[str, Any]:
    """记录单次 LLM 调用的 Token 消耗与估算费用。"""
    if usage is None:
        return {"input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0}

    if isinstance(usage, dict):
        in_tok = int(usage.get("input_tokens", 0) or 0)
        out_tok = int(usage.get("output_tokens", 0) or 0)
    else:
        in_tok = int(getattr(usage, "input_tokens", 0) or 0)
        out_tok = int(getattr(usage, "output_tokens", 0) or 0)

    cost = estimate_cost_usd(model, in_tok, out_tok)

    bucket = _USAGE_STATS.setdefault(
        stage,
        {"calls": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0},
    )
    bucket["calls"] += 1
    bucket["input_tokens"] += in_tok
    bucket["output_tokens"] += out_tok
    bucket["cost_usd"] = round(bucket["cost_usd"] + cost, 8)

    for hook in list(_USAGE_HOOKS):
        try:
            hook(stage, model, in_tok, out_tok, cost)
        except Exception:
            pass

    return {"input_tokens": in_tok, "output_tokens": out_tok, "cost_usd": cost}


def get_llm_usage_summary() -> Dict[str, Any]:
    """返回分阶段 Token 与成本汇总，供 /monitor 暴露。"""
    total_in = sum(v["input_tokens"] for v in _USAGE_STATS.values())
    total_out = sum(v["output_tokens"] for v in _USAGE_STATS.values())
    total_cost = round(sum(v["cost_usd"] for v in _USAGE_STATS.values()), 6)
    total_calls = sum(v["calls"] for v in _USAGE_STATS.values())
    return {
        "total_calls": total_calls,
        "total_input_tokens": total_in,
        "total_output_tokens": total_out,
        "total_cost_usd": total_cost,
        "by_stage": {
            stage: {
                "calls": v["calls"],
                "input_tokens": v["input_tokens"],
                "output_tokens": v["output_tokens"],
                "cost_usd": round(v["cost_usd"], 6),
            }
            for stage, v in _USAGE_STATS.items()
        },
    }
