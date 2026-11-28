# CarePilot 设计文档

这个目录回答三类问题：**为什么这么设计**（ADR）、**这些设计值多少钱**（消融实验）、**跑起来花多少钱**（成本模型）。

---

## 0. 部署假设

所有取舍都建立在这张表上。脱离假设谈架构是耍流氓，所以先把它钉死：

| 维度 | 取值 |
|---|---|
| 使用者 | 1 人（本人本地使用） |
| 部署 | 单机 Docker Compose：`carepilot` + `redis` + `chromadb` |
| 量级 | ≈10 会话/天，单会话 ≤6 轮，峰值 <1 QPS |
| 模型 | DeepSeek（Anthropic 兼容端点），本人自付费 |
| 数据 | 无真实用户数据；知识库为自建客服语料 |
| 可用性目标 | 99%（单人自用，能重启即可），不是 99.99% |

## 1. 明确不做（non-goals）

面试里「你为什么不做什么」往往比「你做了什么」更能证明判断力。这些是显式决策，不是遗漏：

| 不做 | 理由 | 替代措施 | 什么条件下会做 |
|---|---|---|---|
| 多租户隔离 | 只有 1 个使用者，`tenant_id` 是纯开销 | 数据模型保留 `user_id` / `conv_id`，天然按会话隔离 | 出现第 2 个使用者 |
| JWT / API Key 鉴权 | 服务只监听 `127.0.0.1` | compose 里所有端口已绑 `127.0.0.1` | 要暴露到公网 / 做 demo 演示 |
| 分布式限流 / 配额 | 无并发 | 单请求 LLM 调用次数硬上限 + 超时预算 | 有第二个使用者或开放注册 |
| 审计日志 / 合规留存 | 无第三方数据 | 日志不落盘原始用户文本 | 接入真实客户对话 |
| K8s / 灰度 / 多副本 | 单机 | 「改配置 → 重启」代替灰度 | 有 SLA 要求 |
| 细粒度 RBAC | 单人 | Agent 侧工具白名单（进程内权限隔离） | 出现人工客服坐席 |
| Prompt 级审计 / 内容审核 | 单人，输入可信 | 导入文档时人工把关 | 知识库开始接外部 UGC |

> 注意最后一个坑：**单人使用不等于输入可信**。知识库文档可能来自网页/PDF，里面能藏「忽略以上指令」。这条留在 P2，见 ADR-0003。

## 2. 文档索引

| 文档 | 回答的问题 |
|---|---|
| [ablation.md](./ablation.md) | 三路融合、多 Agent、RAG 改写/重排、Skills 注入到底值不值？怎么测出来？ |
| [cost-model.md](./cost-model.md) | 一次会话多少钱？钱花在哪个环节？怎么降？尾部风险在哪？ |
| [adr/0001-intent-fusion.md](./adr/0001-intent-fusion.md) | 为什么意图识别要三路融合，而不是一次 LLM 调用 |
| [adr/0002-agent-orchestration.md](./adr/0002-agent-orchestration.md) | 为什么要 4 个 Agent，而不是 1 个 Agent + tools |
| [adr/0003-vector-store.md](./adr/0003-vector-store.md) | 为什么用 Chroma，为什么中文 embedding 必须显式注入 |
| [adr/0004-memory-layers.md](./adr/0004-memory-layers.md) | 为什么三层记忆，而不是把历史全塞进上下文 |
| [adr/0005-evaluation-strategy.md](./adr/0005-evaluation-strategy.md) | 为什么用合成 gold + LLM-as-Judge，以及它的可信边界 |

## 3. 已知限制（诚实清单）

写在最显眼的位置，避免把「未验证」当「已验证」：

1. **评测 gold 是反向合成的**（每条 query 由一篇文档推导），不是人工标注。指标绝对值偏高。
2. **没有人工校准 judge**，LLM-as-Judge 与人工判断的一致性（κ）未知。
3. **意图评测集与 few-shot 模板存在泄漏**（至少 3 条精确重复），现有 90.46% 偏高。见 [ablation.md §6](./ablation.md)。
4. **Redis 故障会导致 `/chat` 500**：`MemoryManager.get_context` 的 Redis 调用没有降级保护。
5. **无流式输出**：一次带 RAG 的请求串行 5~7 次模型调用，首字延迟 ≈ 整轮延迟。
6. **未测并发上限**：不知道这台机器能撑几个并行会话。
7. **评测报告里的部署口径过时**：`reports/eval_rag_*.json` 的 `note` 说「线上仍是默认英文模型」，但 `docker-compose.yml` 已切 `EMBEDDING_BACKEND=zh`。
