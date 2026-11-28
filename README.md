# CarePilot · Production-Grade Multi-Agent Customer Service System

<p align="center">
  <strong>可路由 · 可降级 · 低成本 · 可观测 · 可评测的多 Agent 智能客服引擎</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/FastAPI-Async-009688?logo=fastapi&logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/Vue-3.5-4FC08D?logo=vuedotjs&logoColor=white" alt="Vue 3" />
  <img src="https://img.shields.io/badge/Redis-Working_Memory-DC382D?logo=redis&logoColor=white" alt="Redis" />
  <img src="https://img.shields.io/badge/ChromaDB-Vector_Store-FF6F00" alt="ChromaDB" />
  <img src="https://img.shields.io/badge/Prometheus-Observability-E6522C?logo=prometheus&logoColor=white" alt="Prometheus" />
  <img src="https://img.shields.io/badge/Tests-46_Passed-brightgreen" alt="Tests" />
</p>

CarePilot 是一个面向真实客服场景的**多 Agent 智能客服系统**。不同于简单的单轮 Prompt 封装，它将**三路融合意图识别、多 Agent 动态路由与协作、意图门控 RAG、快慢模型分层降本、三级分层记忆、Skills 热加载、生产级安全防护**与**离线评测/在线监控**串联成完整闭环。

---

## 核心架构

![CarePilot 总体架构](docs/architecture/01-overall-architecture.svg)

> 更多架构视图：[对话主链路](docs/architecture/02-chat-flow.svg) · [Agent 与 Skills](docs/architecture/03-agent-skills.svg) · [数据与记忆存储](docs/architecture/04-data-storage.svg) · [监控与评测](docs/architecture/05-monitor-eval.svg) · [容器化部署](docs/architecture/06-deployment.svg)

---

## 评测与实测数据

所有核心指标均基于自建评测集与端到端实验产出（原始报告保存在 `backend/reports/`）：

| 维度 | 核心指标 | 对照 / 收益 | 报告来源 |
|---|---|---|---|
| **意图识别（304 条 / 19 类）** | **Accuracy 90.5%** · **Macro-F1 0.90** | 覆盖 19 类细分业务意图与 4 级紧急度 | `eval_intent_20261102_141415.json` |
| **三路融合容错消融（95 条）** | **LLM 故障可用率 100%**（p50 **16.5ms**） | 纯 LLM 故障可用率 **0%**，三路兜底准确率 **53.7%** | [`docs/ablation.md`](docs/ablation.md) |
| **意图门控 RAG（180 条）** | **Recall@1 97.2%** · **MRR 0.986** | 较纯向量基线 **+14.4pp / +0.093**；寒暄 0 次检索 | `eval_rag_20261107_211713.json` |
| **快慢模型分层降本** | 单次对话均价 **\$0.00086**（vs \$0.00300） | 辅助环节费用降 **94.1%**，**整体成本直降 71.4%** | `e2e_cost_tiering_20261128_225539.json` |
| **自动化质量护栏** | **46 项单元测试全通过** | 覆盖鉴权、限流、幂等、重排、SSE 流式、切片与路由 | `backend/tests/` |

---

## 核心特性

- **多 Agent 动态路由与容错**：`LLM (70%) + Embedding (20%) + 规则 (10%)` 并行融合意图引擎；驱动 `General / Technical / Billing / Escalation` 四类领域 Agent，支持**意图匹配 + 成功率/延迟实时评分 + 故障降级**三层调度与主备并行协作。
- **意图门控 RAG 与可插拔重排**：按意图门控过滤无效检索；集成**中文 Embedding（独立 Collection 隔离）**、**500 字滑动窗口切片（Overlap）**、**多路 Query 改写并行召回**及**可插拔重排器（LLM / Cross-Encoder / Rerank API）**；工具层内置 TTL 缓存、超时、熔断与 Fallback 降级。
- **推理降本与可观测闭环**：支持 `FAST_MODEL`（意图/改写/重排/压缩）与 `MAIN_MODEL`（主回答）**快慢模型分层**；内置分阶段 **Token 与费用监控**，实时暴露 Prometheus 指标（`carepilot_llm_tokens_total`、`carepilot_llm_cost_usd_total`）及 `/monitor` 摘要。
- **三级分层记忆与 Skills 热加载**：Redis 工作记忆（达 15 条自动 LLM 压缩摘要、24h TTL）+ ChromaDB 情景记忆与用户画像；以 Markdown SOP 形式管理业务规则，支持运行时热重载。
- **生产级安全与流式体验**：新增 `POST /chat/stream`（SSE 阶段事件 + 逐块流式输出）；管理接口 `X-API-Key` 鉴权防投毒；Redis 按用户/IP 限流（fail-open 降级）与评测并发锁；`/chat` 请求幂等（`client_msg_id`）与知识库 `upsert` 幂等。

---

## 快速开始

### 1. Docker Compose 全栈启动

```bash
export ANTHROPIC_API_KEY=your_api_key
docker compose -f frontend/docker-compose.yml up -d --build
```

启动后访问：
- **前端调试工作台**：http://localhost
- **后端 API**：http://localhost:8000
- **Swagger 文档**：http://localhost:8000/docs

### 2. 本地开发与测试

```bash
# 后端安装与启动（参考 backend/.env.example 配置环境变量）
cd backend
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python -m uvicorn api.main:app --reload

# 运行全部 46 项单元测试（零 API 费用）
.venv/Scripts/python -m pytest -v

# 前端工作台
cd ../frontend && npm install && npm run dev   # http://localhost:5173
```

---

## 主要 API 接口

| 方法 | 路径 | 安全 / 治理 | 说明 |
|---|---|---|---|
| `POST` | `/chat` | Redis 限流 · 请求幂等 | 对话主链路（支持 `client_msg_id` / `Idempotency-Key`） |
| `POST` | `/chat/stream` | Redis 限流 | SSE 流式对话（`intent` → `tool` → `delta` → `done`） |
| `POST` | `/search` | 缓存 · 熔断 · 重排 | 知识库检索（改写 + 并行召回 + 可插拔重排） |
| `POST` | `/knowledge/add` · `/upload` | `X-API-Key` · `upsert` 幂等 | 批量导入 / 上传知识库文档 |
| `GET` | `/knowledge/stats` | — | 知识库片段统计 |
| `GET` / `POST` | `/skills` · `/skills/reload` | `X-API-Key`（reload） | Skills 列表查看与运行时热加载 |
| `GET` | `/monitor` · `/metrics` | — | 实时监控摘要（含分阶段 Token/成本）与 Prometheus 指标 |
| `POST` | `/eval/run` | `X-API-Key` · 并发锁 | 触发 LLM-as-Judge 离线评测与回归检测 |
| `GET` | `/health` | — | 健康检查 |

---

## 项目结构与工程文档

```text
CarePilot/
├── backend/
│   ├── api/                 FastAPI 入口（main.py）与安全组件（security.py）
│   ├── agents/              多 Agent 编排器与角色工具白名单
│   ├── core/                三路意图识别、Skill 热加载、Token/成本追踪
│   ├── memory/              Redis + ChromaDB 三级分层记忆
│   ├── mcp/                 RAG 知识库、可插拔 Reranker、工具治理框架
│   ├── monitor/             Prometheus 指标采集、异常检测与路由反馈闭环
│   ├── evaluation/          离线评测数据集与 LLM-as-Judge 套件
│   ├── skills/              Markdown SOP 动态技能文档
│   └── tests/               46 项自动化单元测试
├── frontend/                Vue 3 + Vite 单页调试工作台
└── docs/                    架构文档、ADR、消融实验、成本模型与演进路线
```

- **架构决策记录（ADR）**：[`docs/adr/`](docs/adr/)（意图融合、多 Agent 编排、向量存储、记忆分层、评测策略）
- **消融实验报告**：[`docs/ablation.md`](docs/ablation.md)
- **成本模型分析**：[`docs/cost-model.md`](docs/cost-model.md)
- **四阶段演进设计**：[`docs/roadmap.md`](docs/roadmap.md)
