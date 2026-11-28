# CarePilot 演进与优化设计文档（Roadmap）

本文档按**推荐执行顺序**整理了 CarePilot 从「功能完整的多 Agent 客服系统」演进为「低成本、低延迟、可观测、生产级安全」系统的四阶段实施方案。每个迭代项均明确了**痛点、涉及文件、技术设计方案与测试验收标准**。

---

## 0. 执行顺序与阶段总览

```mermaid
flowchart LR
    P1["阶段一：先打底（1~2天）<br/>1. Token/成本监控<br/>2. 鉴权/限流/并发锁<br/>3. 请求与写入幂等"]
    P2["阶段二：再提效（2~3天）<br/>4. 中文 Embedding 线上化<br/>5. Cross-Encoder 重排<br/>6. 模型分层与实例复用"]
    P3["阶段三：出数据（1天）<br/>7. 跑通消融实验"]
    P4["阶段四：优体验（1~2天）<br/>8. SSE 流式输出<br/>9. 切片 Overlap"]

    P1 --> P2 --> P3 --> P4
```

---

## 阶段一：先打底（可观测 + 安全与稳定性，1~2 天）

> **目标**：先补齐成本度量基线与生产安全底线（防投毒、防刷爆、防重试脏数据），再做后续优化。

### 1. 分阶段 Token 与成本监控
- **痛点**：单次 `/chat` 请求背后可能触发 4~6 次 LLM 调用（意图识别、查询改写、重排、主/备 Agent、记忆压缩），缺少分阶段 Token 与费用统计，无法定位成本瓶颈。
- **涉及文件**：
  - `backend/core/llm_utils.py`
  - `backend/monitor/performance_monitor.py`
  - `backend/api/main.py`
  - 调用点：`intent_recognizer.py`、`tool_manager.py`、`agent_orchestrator.py`、`conversation_memory.py`
- **技术设计**：
  1. **统一采集入口**：在 `llm_utils.py` 新增 `record_llm_usage(stage: str, model: str, usage: Any)`，从 Anthropic/DeepSeek 响应的 `resp.usage` 提取 `input_tokens` 与 `output_tokens`。
  2. **价格配置表**：通过环境变量或配置字典维护各模型单价（每百万 input/output token 价格），实时计算 `cost_usd`。
  3. **Prometheus 指标**：在 `performance_monitor.py` 新增：
     - `carepilot_llm_tokens_total{stage, model, direction="input|output"}`
     - `carepilot_llm_cost_usd_total{stage, model}`
     - `carepilot_chat_cost_usd`（Histogram，统计单次对话成本分布）
  4. **监控摘要与告警**：`/monitor` 接口新增 `token_summary`（各 stage 占比、平均单次对话成本）；当单日累计费用或单次对话 Token 超过阈值时触发告警。
- **测试与验收**：
  - **单元测试**：Mock LLM 响应 `usage`，验证指标计数、费用换算与 `/monitor` 返回结构正确。
  - **验收**：发起一次 `/chat` 请求后，`/metrics` 中可见分 stage 的 Token 计数与费用指标。

### 2. 管理接口鉴权 + 按用户/IP 限流 + 并发锁
- **痛点**：管理接口无鉴权易被投毒或刷爆账单；`/chat` 与 `/eval/run` 无限流和并发上限。
- **涉及文件**：
  - 新增 `backend/api/security.py`
  - `backend/api/main.py`
  - `backend/config/nginx/nginx.conf`
- **技术设计**：
  1. **管理接口鉴权**：实现 `verify_admin_key`（FastAPI `Depends`），校验请求头 `X-API-Key`（使用 `hmac.compare_digest` 比对环境变量 `CAREPILOT_ADMIN_API_KEY`），挂载到 `/knowledge/add`、`/knowledge/upload`、`/skills/reload`、`/eval/run`。
  2. **Redis 限流**：实现 `make_rate_limiter(redis_getter, limit, window_s)`，优先按 `X-User-Id`、其次按客户端 IP 计数（建议用 Redis Lua 脚本保证 `INCR + EXPIRE` 原子性），超限返回 `429`；Redis 异常时 fail-open 放行。
  3. **输入长度校验**：在 `ChatRequest` 中限制 `message` 最大长度（如 `max_length=2000`）。
  4. **重接口并发锁**：对 `/eval/run` 加 `asyncio.Lock`（或 `Semaphore(1)`），同一时间仅允许 1 个评测任务执行，重复请求返回 `429`。
  5. **网关层防护**：在 `nginx.conf` 配置 `limit_req_zone` 做 IP 级前置限流。
- **测试与验收**：
  - **单元测试（必写）**：用 FastAPI `TestClient` + 假 Redis 测试无 Key 返回 `401`、正确 Key 返回 `200`、超限返回 `429`、Redis 异常时降级放行、并发调用 `/eval/run` 第二个返回 `429`。

### 3. 请求与写入幂等性改造
- **痛点**：弱网重试或前端双击会导致 `/chat` 重复扣费并重复写入 Redis 记忆；知识库重复导入未做严格 upsert。
- **涉及文件**：
  - `backend/api/main.py`
  - `backend/mcp/knowledge_base.py`
  - `backend/agents/tools.py`
- **技术设计**：
  1. **`/chat` 请求幂等**：`ChatRequest` 增加可选字段 `client_msg_id: Optional[str]`（或请求头 `Idempotency-Key`）。
     - 收到请求时用 Redis `SET idemp:{client_msg_id} "PROCESSING" NX EX 60` 抢占。
     - 若已存在且为 `PROCESSING`，返回 `409 Conflict`；若已有缓存结果，直接返回原 `ChatResponse`。
     - 处理完成后将结果序列化写入该 Key（TTL 300s）。
  2. **知识库严格幂等**：将 `knowledge_base.py` 中的 `self._collection.add(...)` 改为 `self._collection.upsert(...)`，保证同一文档重复导入不报错、不产生冗余片段。
  3. **写操作工具规范**：为后续接入的“建单/退款”类工具在 Schema 中约定必填 `idempotency_key`。
- **测试与验收**：
  - **单元测试（必写）**：携带相同 `client_msg_id` 连续调用 `/chat` 两次，断言 Orchestrator 仅被调用 1 次、Redis 仅写入 1 条消息；重复导入同一篇知识库文档，`doc_count` 不变且无异常。

---

## 阶段二：再提效（效果对齐 + 降本提速，2~3 天）

> **目标**：把评测期验证有效的中文检索落到线上，并通过 Cross-Encoder 与模型分层显著降低延迟与成本（阶段一的 Token 监控可直接观测收益）。

### 4. 线上默认切换中文 Embedding
- **痛点**：RAG 评测采用 `BAAI/bge-small-zh-v1.5`（Recall@1 97.2%），但线上 `KnowledgeBase` 默认 `EMBEDDING_BACKEND=default`（英文 `all-MiniLM-L6-v2`），中文检索效果严重失真。
- **涉及文件**：
  - `backend/mcp/knowledge_base.py`
  - `backend/mcp/embeddings.py`
  - `backend/scripts/migrate_kb_embedding.py`
  - `backend/.env.example`、`frontend/docker-compose.yml`
- **技术设计**：
  1. 在 Docker Compose 与 `.env.example` 中默认开启 `EMBEDDING_BACKEND=zh` 与 `EMBEDDING_MODEL=BAAI/bge-small-zh-v1.5`（或支持兼容 OpenAI 格式的云端 Embedding API，降低容器镜像体积）。
  2. 为不同 Embedding 后端使用独立的 `collection_name`（如 `knowledge_base_bge_zh`），避免向量维度冲突。
  3. 使用 `migrate_kb_embedding.py` 导出旧知识库文档并批量重建中文向量索引。
- **测试与验收**：
  - **集成验证**：运行 `scripts/check_kb_recall.py` 抽样验证中文查询 Top-1 命中率，确保线上与评测效果一致。

### 5. 重排升级：可插拔 Cross-Encoder
- **痛点**：`tool_manager.py` 的 `_rerank()` 使用 LLM Listwise 重排，耗时约 1s 且消耗大量输入 Token。
- **涉及文件**：
  - `backend/mcp/tool_manager.py`
  - 新增 `backend/mcp/reranker.py`
- **技术设计**：
  1. 定义抽象基类 `BaseReranker.rerank(query: str, items: List[Dict], top_k: int) -> List[Dict]`。
  2. 提供三种实现并通过 `RERANK_BACKEND` 切换：
     - `llm`：保留现有 LLM Listwise 重排作为兼容选项。
     - `cross_encoder`：接入本地轻量 Cross-Encoder（如 `BAAI/bge-reranker-v2-m3`），用 `asyncio.to_thread` 异步执行。
     - `api`：接入外部 Rerank HTTP API（如 Cohere / Jina / 硅基流动 Rerank 接口），零本地显存开销。
  3. 保留超时与异常自动降级（返回原始向量排序）。
- **测试与验收**：
  - **单元测试**：测试不同后端切换与异常降级逻辑。
  - **离线评测**：在 180 条 RAG 评测集上对比 `llm` 与 `cross_encoder`/`api` 的 Recall@1、MRR 与 p95 延迟（目标：延迟 < 200ms，Recall@1 ≥ 95%）。

### 6. 模型分层路由 + 复用 `IntentRecognizer`
- **痛点**：
  - 意图识别、查询改写、记忆压缩等轻量任务全部使用昂贵的主模型。
  - `main.py` 中 `Evaluator` 与 `AgentOrchestrator` 各自创建了独立的 `IntentRecognizer`，缓存与在线学习样本不共享。
- **涉及文件**：
  - `backend/api/main.py`
  - `backend/agents/agent_orchestrator.py`
  - `backend/mcp/tool_manager.py`
  - `backend/memory/conversation_memory.py`
- **技术设计**：
  1. **模型分层**：新增环境变量 `FAST_MODEL`（轻量低价模型，默认回退 `ANTHROPIC_MODEL`）与 `MAIN_MODEL`（强推理模型）。
     - `FAST_MODEL` 用于：意图识别、查询改写、记忆摘要压缩、用户画像提炼。
     - `MAIN_MODEL` 用于：专属 Agent 最终回答生成与多 Agent 结果合并。
  2. **依赖注入**：`AgentOrchestrator.__init__` 接收外部传入的 `recognizer: IntentRecognizer`，在 `main.py` 的 `lifespan` 中只实例化一次并共享给 Orchestrator 与 Evaluator。
- **测试与验收**：
  - **单元测试**：验证各模块按配置绑定 `FAST_MODEL` / `MAIN_MODEL`，且 Orchestrator 与 Evaluator 指向同一个 `IntentRecognizer` 实例。
  - **成本验证**：对比阶段一监控数据，单次对话成本下降 30%+。

---

## 阶段三：出数据（量化验证，1 天）

> **目标**：在架构和模型分层稳定后，统一跑通消融实验，产出可直接用于技术决策和简历的硬核数据。

### 7. 跑通消融实验，补齐量化依据
- **痛点**：`docs/ablation.md` 已设计 5 组消融实验，但结论表仍为空，缺少架构决策的硬核数据支撑。
- **涉及文件**：
  - `backend/core/intent_recognizer.py`
  - `backend/agents/agent_orchestrator.py`
  - `backend/evaluation/cli.py`
  - `docs/ablation.md`
- **技术设计**：
  1. **意图识别开关**：抽取 `IntentConfig(weights, use_embedding, use_pattern, use_few_shot, threshold)`，支持故障注入 `inject_llm_failure=True`，跑完 `A0~A7` 变体（重点对比 `full_llm_down` vs `llm_only_down` 的降级可用率）。
  2. **多 Agent 路由开关**：在 `AgentOrchestrator` 增加 `router_mode`（`single` / `intent` / `intent_parallel`），在相同多轮用例上对比 LLM-as-Judge 四维得分、延迟与 Token 成本。
  3. **结果落盘**：输出 `backend/reports/ablation_*.json`，计算 McNemar 检验或 Bootstrap 95% 置信区间，回填 `docs/ablation.md`。
- **测试与验收**：
  - **单元测试**：验证 `IntentConfig` 和 `router_mode` 默认值不改变线上行为。
  - **验收**：实验 A 与实验 B 的真实数据与结论写入 `docs/ablation.md`。

---

## 阶段四：优体验（交互与检索细节，1~2 天）

> **目标**：优化终端用户体验与长文档检索边界质量。

### 8. SSE 流式输出（`/chat/stream`）
- **痛点**：`/chat` 需等待整条链路执行完毕才返回，用户感知延迟高。
- **涉及文件**：
  - `backend/api/main.py`
  - `backend/agents/agent_orchestrator.py`
  - `frontend/src/App.vue`、`frontend/src/lib/backends.js`
- **技术设计**：
  1. 后端新增 `POST /chat/stream`，返回 `StreamingResponse(media_type="text/event-stream")`。
  2. 定义结构化 SSE 事件流：
     - `event: intent`（推送意图识别结果与路由决策）
     - `event: tool`（推送知识库检索或工具调用状态）
     - `event: delta`（通过 Anthropic `client.messages.stream()` 逐块推送生成文本）
     - `event: done`（推送完整元数据与 `latency_ms`）
  3. 前端调试工作台兼容流式渲染，先展示路由/检索卡片，再逐字渲染回答。
- **测试与验收**：
  - **单元测试**：Mock 流式响应，验证 SSE 事件顺序（`intent` → `delta` → `done`）及客户端断开时的资源清理。
  - **前端联调**：首字延迟（TTFT）显著低于整句返回耗时。

### 9. 知识库切片滑动窗口 Overlap
- **痛点**：`knowledge_base.py` 的 `_chunk_text` 按句号硬切且无重叠，跨 chunk 的语义关联容易断裂。
- **涉及文件**：
  - `backend/mcp/knowledge_base.py`
  - `backend/tests/test_knowledge_base.py`
- **技术设计**：
  1. `_chunk_text(text, chunk_size=500, overlap=80)` 在切出新 chunk 时，保留上一个 chunk 末尾 1~2 句（约 50~100 字）作为前缀重叠。
  2. 补充单元测试覆盖短文本、长文本、无句号文本与 overlap 边界。
- **测试与验收**：
  - **单元测试（必写）**：在 `test_knowledge_base.py` 验证各类边界文本切片结果符合预期，无死循环或丢字。

---

## 附：测试方案与用例清单

### 1. 测试分层原则
- **逻辑与安全类（必写 `pytest` 单元测试）**：Mock 掉 LLM 与 Redis，零 API 费用、秒级运行，保证每次改动不引入回归。
- **检索与效果类（离线评测集回归）**：复用 `evaluation/cli.py` 跑 304 条意图集 / 180 条 RAG 集，用 Recall@1、MRR、Macro-F1、延迟与成本客观对比。
- **流式与交互类（单测 + 前端联调）**：单测校验 SSE 事件顺序与格式，前端工作台联调验证打字机渲染与异常断连。

### 2. 测试文件与核心用例清单

| 阶段 | 迭代项 | 目标测试文件 | 核心测试用例 |
|---|---|---|---|
| **阶段一** | 1. Token 与成本监控 | `backend/tests/test_monitor_metrics.py` | Mock `resp.usage`，验证各 stage（intent/rag/agent/memory）Token 计数、费用换算、`/monitor` 摘要字段与超预算告警 |
| **阶段一** | 2. 鉴权 / 限流 / 并发锁 | `backend/tests/test_security.py`（新增） | 无 Key 返回 `401`、错误 Key 返回 `401`、正确 Key 返回 `200`；超限返回 `429`；Redis 异常时 fail-open 放行；并发调用 `/eval/run` 第二个返回 `429`；超长 `message` 返回 `422` |
| **阶段一** | 3. 请求与写入幂等 | `backend/tests/test_api_chat.py`<br>`backend/tests/test_knowledge_base.py` | 相同 `client_msg_id` 连续请求 `/chat` 两次，断言 Orchestrator 仅调用 1 次、Redis 仅写入 1 条、返回结果一致；处理中重复请求返回 `409`；重复导入同一文档 `doc_count` 不变 |
| **阶段二** | 4. 中文 Embedding 线上化 | `backend/scripts/check_kb_recall.py` | 验证独立 `collection_name` 隔离不冲突；抽样中文查询 Top-1 命中率与评测一致 |
| **阶段二** | 5. Cross-Encoder 重排 | `backend/tests/test_reranker.py`（新增）<br>`evaluation/cli.py` | 单测验证 `llm` / `cross_encoder` / `api` 三种后端切换与超时降级；离线评测对比 Recall@1、MRR 与 p95 延迟 |
| **阶段二** | 6. 模型分层与实例复用 | `backend/tests/test_agent_orchestrator.py` | 断言轻量任务绑定 `FAST_MODEL`、主回答绑定 `MAIN_MODEL`；断言 Orchestrator 与 Evaluator 共享同一个 `IntentRecognizer` 实例 |
| **阶段三** | 7. 消融实验 | `backend/tests/test_intent_config.py`（新增）<br>`evaluation/cli.py` | 断言 `IntentConfig` 和 `router_mode` 默认配置与线上原行为完全一致；故障注入 `inject_llm_failure=True` 正常触发降级分支 |
| **阶段四** | 8. SSE 流式输出 | `backend/tests/test_api_chat.py` | Mock 流式响应，验证 `/chat/stream` 按顺序输出 `intent` → `tool` → `delta` → `done` 事件；验证异常时正常发送错误事件并关闭流 |
| **阶段四** | 9. 切片 Overlap | `backend/tests/test_knowledge_base.py` | 覆盖短文本（<500 字）、长文本多段切分、相邻 chunk 重叠内容校验、无句号纯长串不死循环 |

### 3. 常用验证命令

```bash
# 运行全部后端单元测试（零 API 费用）
cd backend && pytest -q

# 运行单个测试文件（例如安全与鉴权测试）
cd backend && pytest tests/test_security.py -v

# 运行离线 RAG / 意图评测回归（需配置 API Key）
cd backend && python -m evaluation.cli --mode rag
cd backend && python -m evaluation.cli --mode intent
```
