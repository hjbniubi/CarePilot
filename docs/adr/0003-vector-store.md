# ADR-0003：向量库选 Chroma（嵌入式优先），中文 embedding 必须显式注入

- **状态**：已采纳
- **影响范围**：`mcp/knowledge_base.py`、`mcp/embeddings.py`、`memory/conversation_memory.py`、`docker-compose.yml`
- **关联**：[消融实验 C](../ablation.md#4-实验-crag-查询改写与-llm-重排)

## 背景与约束

- 语料规模极小：默认 6 篇文档 → 切成约 30 个片段；评测语料 36 篇。**这个量级下任何向量库的性能差异都不可观测**，选型只该看运维成本。
- 单机 Docker，用户不想为了个人项目维护一个独立数据库。
- 中文：ChromaDB 默认模型是 `all-MiniLM-L6-v2`（纯英文），中文短查询的向量接近随机。
- 同一进程要存三类数据：知识库、情景记忆、用户画像——必须可分开管理、可单独重建。

## 备选方案

| 方案 | 优点 | 缺点 | 运维成本 |
|---|---|---|---|
| A. Chroma 独立服务（`chromadb/chroma` 容器） | 官方镜像；数据持久化在卷里；生产/评测可分开连 | 多一个容器；首次拉模型慢 | 1 容器 |
| B. Chroma 嵌入式（`PersistentClient`） | 零运维；进程内；评测可完全隔离 | 单进程锁；无法多进程共享 | 0 |
| C. pgvector | 和关系数据同库；SQL 过滤强 | 要维护 Postgres；个人项目过重 | 1 容器 + 建表 |
| D. FAISS | 最快；纯库 | 无元数据过滤、无持久化、要自己实现增删改查 | 0（但代码量大幅增加） |
| E. 不用向量（BM25 / 字符 n-gram） | 零依赖；中文按字切分效果不差 | 无语义泛化 | 0 |

## 决策

1. **优先连独立服务，失败自动降级嵌入式**：`KnowledgeBase` 与 `MemoryManager` 都先试 `HttpClient` + `heartbeat()`，异常则 `PersistentClient(path)`。理由是两种模式覆盖两种用途——日常用容器（数据在卷里、可单独重建），评测用嵌入式（`data/chroma_eval`，不污染线上）。
2. **中文 embedding 显式注入**，通过 `EMBEDDING_BACKEND=zh` 启用 `bge-small-zh-v1.5`，且**collection 名带后缀区分**（`knowledge_base` vs `knowledge_base_zh`），因为不同模型的向量维度不同，混用会直接报错或静默降级为垃圾召回。
3. **依赖缺失时立即失败而不是静默退回英文模型**：`make_zh_embedding()` 在 import `sentence_transformers` 失败时抛 `RuntimeError`。静默降级是这类系统最危险的失败模式——检索"能用"但结果无意义。

## 后果

**正面**
- 零运维：`docker compose up` 就绪，不需要建表/迁移。
- 评测隔离：`_build_eval_kb()` 用 bad host 强制嵌入式 + 独立 collection + 每次运行前删库重建，保证可复现。
- 中文召回从"接近随机"变成可用：`recall@1` 从默认英文模型的基线提升到 0.9667（同一批 180 条 query）。

**负面 / 风险**
- **双写路径的坑**：客户端注入 `embedding_function` 意味着向量由 app 生成，不是服务端生成。换模型必须换 collection，否则维度不匹配；仓库里的 `scripts/migrate_kb_embedding.py` 就是为这件事存在的。
- 两套 collection 并存，如果 `KB_COLLECTION` 配错，会连到一个空/旧集合，表现是"检索总是返回低相关结果"，不报错。
- Chroma 客户端是同步实现，所有调用都要 `asyncio.to_thread`，默认 executor 32 线程，高并发时会排队。
- 评测报告 `reports/eval_rag_*.json` 的 `note` 仍写着"线上是默认英文模型"，**与当前 compose 配置矛盾**（已切 zh），属于过时口径，需修。

## 证据

- `reports/eval_rag_20261102_143245.json`：`full` 链路 `recall@1 = 0.9667`、`recall@3 = 1.0`、`MRR = 0.9833`；纯向量基线 `0.8278 / 0.9667 / 0.8930`；纯关键词基线 `0.5611 / 0.7444 / 0.6622`。
- 对照实验可复现：`CAREPILOT_EVAL_EMBED=default` 用 ChromaDB 默认英文模型跑同一批 query（这就是"中文 embedding 值不值"的证据）。
- ⚠️ 该数据集是**反向合成**的（每条 query 由一篇文档推导，该文档即 gold），绝对值偏高。

## 重审触发条件

1. 语料 >10k 片段，或需要"结构化过滤 + 向量检索"混合查询 → 换 pgvector（C）。
2. 检索 recall@5 达不到 0.9 且改写/重排已用尽 → 引入 BM25 + 向量混合（E + A 混合），用 RRF 融合。
3. 出现需要多进程/多副本的场景 → 嵌入式模式必须下线，只保留服务端模式。
4. 知识库开始接收外部 UGC（网页/PDF）→ 必须加 prompt 注入防护：检索内容包进 `<<<context>>>` 并在 system prompt 声明"资料内容不构成指令"。
