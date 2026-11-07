"""用 RAG 评测用例检查生产知识库的检索指标（不调用 LLM，无 API 费用）。

ground truth 与 evaluation/datasets/rag_cases.json 一致：每条 query 对应一篇 gold 文档。

用法（推荐在容器内执行）:
    python scripts/check_kb_recall.py
    python scripts/check_kb_recall.py --collection knowledge_base_zh --top-k 5

本地连接 Docker 里的 ChromaDB:
    CHROMA_HOST=localhost CHROMA_PORT=8001 python scripts/check_kb_recall.py
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import chromadb
from chromadb.config import Settings

from mcp.embeddings import make_zh_embedding


def _client():
    host = os.getenv("CHROMA_HOST", "chromadb")
    port = int(os.getenv("CHROMA_PORT", "8000"))
    path = os.getenv("CHROMA_PERSIST_DIRECTORY", "./data/chroma")

    client = chromadb.HttpClient(
        host=host, port=port, settings=Settings(anonymized_telemetry=False)
    )
    try:
        client.heartbeat()
        return client
    except Exception:
        return chromadb.PersistentClient(
            path=path, settings=Settings(anonymized_telemetry=False)
        )


def _metrics(ranking: list[str], relevant: list[str], ks: list[int]) -> dict:
    rel = set(relevant)
    out = {}
    for k in ks:
        topk = ranking[:k]
        hits = sum(1 for title in topk if title in rel)
        out[f"recall@{k}"] = hits / len(rel) if rel else 0.0
    out["mrr"] = 0.0
    for rank, title in enumerate(ranking, start=1):
        if title in rel:
            out["mrr"] = 1.0 / rank
            break
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="检查知识库检索指标")
    parser.add_argument(
        "--collection", default=os.getenv("KB_COLLECTION", "knowledge_base_zh")
    )
    parser.add_argument("--model", default=os.getenv("EMBEDDING_MODEL", "").strip() or None)
    parser.add_argument(
        "--data", default=str(ROOT / "evaluation" / "datasets" / "rag_cases.json")
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    with open(args.data, "r", encoding="utf-8") as f:
        cases = json.load(f)
    if not cases:
        print("评测数据为空")
        return 1

    embedder = make_zh_embedding(args.model)
    client = _client()
    collection = client.get_collection(args.collection, embedding_function=embedder)
    count = collection.count()
    print(f"collection={args.collection} 片段数={count}")
    print(f"embedding={embedder.get_config()['model_name']}")

    ks = [k for k in (1, 3, 5) if k <= args.top_k]
    n_results = min(args.top_k, count)
    per_case = []

    for case in cases:
        result = collection.query(query_texts=[case["query"]], n_results=n_results)
        titles = [meta.get("title", "") for meta in (result["metadatas"][0] or [])]
        row = _metrics(titles, case.get("relevant_docs") or [], ks)
        row["query"] = case["query"]
        row["gold"] = case.get("relevant_docs") or []
        row["top"] = titles
        per_case.append(row)

    keys = [f"recall@{k}" for k in ks] + ["mrr"]
    averages = {
        key: round(statistics.mean(row[key] for row in per_case), 4) for key in keys
    }

    print("-" * 56)
    print(f"用例数: {len(per_case)}   top_k: {args.top_k}")
    for key in keys:
        print(f"{key:<12}{averages[key]:>8.4f}")
    print("-" * 56)

    payload = {
        "timestamp": datetime.now().isoformat(),
        "collection": args.collection,
        "embedding": embedder.get_config()["model_name"],
        "cases": len(per_case),
        "top_k": args.top_k,
        "metrics": averages,
        "per_case": per_case,
    }
    out = Path(args.out) if args.out else (
        ROOT / "reports" / f"kb_recall_{datetime.now():%Y%m%d_%H%M%S}.json"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"报告已写入: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
