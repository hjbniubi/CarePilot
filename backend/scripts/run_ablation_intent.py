"""运行实验 A（意图识别三路融合消融实验）并输出 JSON 报告与 Markdown 表格。"""
import asyncio
import json
import os
import pathlib
import statistics
import sys
import time
from collections import Counter
from datetime import datetime
from typing import Any, Dict, List

_BACKEND = pathlib.Path(__file__).resolve().parent.parent
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from dotenv import load_dotenv
from core.intent_recognizer import IntentCategory, IntentConfig, IntentRecognizer

load_dotenv(_BACKEND / ".env")


def _macro_f1(y_true: List[str], y_pred: List[str]) -> float:
    labels = sorted(set(y_true))
    f1s = []
    for lbl in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == lbl and p == lbl)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != lbl and p == lbl)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == lbl and p != lbl)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        f1s.append(f1)
    return sum(f1s) / len(f1s) if f1s else 0.0


async def eval_variant(
    name: str,
    cases: List[Dict[str, Any]],
    config: IntentConfig,
    *,
    api_key: str,
    base_url: str,
    model: str,
    inject_llm_failure: bool = False,
    concurrency: int = 12,
) -> Dict[str, Any]:
    rec = IntentRecognizer(api_key=api_key, base_url=base_url, model=model, config=config)
    sem = asyncio.Semaphore(concurrency)

    async def _one(case: Dict[str, Any]):
        async with sem:
            t0 = time.monotonic()
            res = await rec.recognize(case["message"], inject_llm_failure=inject_llm_failure)
            ms = (time.monotonic() - t0) * 1000
            return case["expected_intent"], res.intent.value, res.confidence, ms

    outputs = await asyncio.gather(*(_one(c) for c in cases))
    y_true = [o[0] for o in outputs]
    y_pred = [o[1] for o in outputs]
    confs = [o[2] for o in outputs]
    latencies = [o[3] for o in outputs]

    acc = sum(1 for t, p in zip(y_true, y_pred) if t == p) / len(y_true)
    mf1 = _macro_f1(y_true, y_pred)
    usable = sum(1 for p, c in zip(y_pred, confs) if p != IntentCategory.OTHER.value and c > 0) / len(y_pred)
    p50 = statistics.median(latencies) if latencies else 0.0
    llm_calls = 1 if (config.weights[0] > 0) else 0

    return {
        "variant": name,
        "total": len(cases),
        "accuracy": round(acc, 4),
        "macro_f1": round(mf1, 4),
        "usable_rate": round(usable, 4),
        "llm_calls_per_case": llm_calls,
        "p50_ms": round(p50, 1),
    }


async def main() -> None:
    api_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    base_url = os.getenv("ANTHROPIC_BASE_URL", "https://api.deepseek.com/anthropic").strip()
    model = os.getenv("ANTHROPIC_MODEL", "deepseek-chat").strip()
    if not api_key:
        raise RuntimeError("请设置 ANTHROPIC_API_KEY")

    ds_path = _BACKEND / "evaluation" / "datasets" / "intent_cases.json"
    cases = json.loads(ds_path.read_text(encoding="utf-8"))

    # 先跑全量 304 条的 0 成本变体 + LLM 故障降级对比，再跑抽样/全量 LLM 变体
    sample_n = int(os.getenv("ABLATION_LLM_SAMPLES", "95"))  # 默认每类 5 条共 95 条，兼顾速度与代表性
    if sample_n < len(cases):
        by_cls: Dict[str, List[Dict[str, Any]]] = {}
        for c in cases:
            by_cls.setdefault(c["expected_intent"], []).append(c)
        per_cls = max(1, sample_n // len(by_cls))
        llm_cases = [c for cls_cases in by_cls.values() for c in cls_cases[:per_cls]]
    else:
        llm_cases = cases

    variants = [
        ("A1 llm_few_shot", llm_cases, IntentConfig(weights=(1.0, 0.0, 0.0), use_embedding=False, use_pattern=False), False),
        ("A2 embedding_only", llm_cases, IntentConfig(weights=(0.0, 1.0, 0.0), use_embedding=True, use_pattern=False, pattern_refine=False), False),
        ("A3 pattern_only", llm_cases, IntentConfig(weights=(0.0, 0.0, 1.0), use_embedding=False, use_pattern=True, pattern_refine=False), False),
        ("A4 llm+pattern", llm_cases, IntentConfig(weights=(0.85, 0.0, 0.15), use_embedding=False, use_pattern=True), False),
        ("A5 full", llm_cases, IntentConfig(weights=(0.7, 0.2, 0.1), use_embedding=True, use_pattern=True), False),
        ("A6 full_llm_down", llm_cases, IntentConfig(weights=(0.7, 0.2, 0.1), use_embedding=True, use_pattern=True), True),
        ("A7 llm_only_down", llm_cases, IntentConfig(weights=(1.0, 0.0, 0.0), use_embedding=False, use_pattern=False), True),
    ]

    results = []
    for name, subset, cfg, fail in variants:
        r = await eval_variant(
            name, subset, cfg, api_key=api_key, base_url=base_url, model=model, inject_llm_failure=fail
        )
        results.append(r)
        print(json.dumps(r, ensure_ascii=False), flush=True)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = _BACKEND / "reports" / f"ablation_intent_{ts}.json"
    out_path.write_text(json.dumps({"model": model, "samples": len(llm_cases), "results": results}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"SAVED: {out_path}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
