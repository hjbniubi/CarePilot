"""把旧知识库的文档迁移到使用中文 embedding 的新 collection。

只读取旧 collection 的文档与元数据，不复制旧向量；新向量由目标模型重新计算。
旧 collection 不删除，可用 KB_COLLECTION 切回实现回滚。

用法（推荐在容器内执行）:
    python scripts/migrate_kb_embedding.py
    python scripts/migrate_kb_embedding.py --source knowledge_base --target knowledge_base_zh

本地连接 Docker 里的 ChromaDB:
    CHROMA_HOST=localhost CHROMA_PORT=8001 python scripts/migrate_kb_embedding.py
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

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
        print(f"ChromaDB 服务: http://{host}:{port}")
        return client
    except Exception:
        print(f"ChromaDB 服务不可用，使用本地目录: {path}")
        return chromadb.PersistentClient(
            path=path, settings=Settings(anonymized_telemetry=False)
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="迁移知识库到中文 embedding")
    parser.add_argument("--source", default="knowledge_base")
    parser.add_argument(
        "--target", default=os.getenv("KB_COLLECTION", "knowledge_base_zh")
    )
    parser.add_argument("--model", default=os.getenv("EMBEDDING_MODEL", "").strip() or None)
    parser.add_argument("--batch", type=int, default=100)
    args = parser.parse_args()

    if args.source == args.target:
        print("源与目标 collection 不能相同；换模型必须建新 collection")
        return 2

    client = _client()
    source = client.get_collection(args.source)
    total = source.count()
    print(f"源 collection {args.source}: {total} 个片段")
    if total == 0:
        print("源 collection 为空，无需迁移")
        return 0

    embedder = make_zh_embedding(args.model)
    print(f"目标 embedding: {embedder.get_config()['model_name']}")

    target = client.get_or_create_collection(
        args.target,
        embedding_function=embedder,
        metadata={"description": "CarePilot RAG 知识库（中文 embedding）"},
    )

    data = source.get(include=["documents", "metadatas"])
    ids = data["ids"]
    documents = data["documents"]
    metadatas = [meta or {} for meta in data["metadatas"]]

    for start in range(0, len(ids), args.batch):
        end = min(start + args.batch, len(ids))
        target.upsert(
            ids=ids[start:end],
            documents=documents[start:end],
            metadatas=metadatas[start:end],
        )
        print(f"  upsert {end}/{len(ids)}", flush=True)

    print(f"目标 collection {args.target}: {target.count()} 个片段")
    print("完成。旧 collection 未删除。")
    print("回滚：KB_COLLECTION=knowledge_base 且 EMBEDDING_BACKEND=default（两者必须同时改）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
