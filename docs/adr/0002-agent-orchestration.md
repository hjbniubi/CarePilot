# ADR-0002：客服多 Agent 采用「意图路由 + 主辅协作」，而非单 Agent + 全工具

- **状态**：已采纳（核心论据待补）
- **影响范围**：`agents/agent_orchestrator.py`、`agents/tools.py`、`api/main.py` 的响应字段
- **关联**：[消融实验 B](../ablation.md#3-实验-b多-agent-路由)

## 背景与约束

- 任务不是单一问答：技术排障要「现象复述 → 排查步骤 → 验证方式」，账单要「核验字段 → 可判断内容 → 处理时效」。**输出契约不同**，塞进一个 prompt 会互相污染。
- 工具权限必须隔离：`lookup_error_code`、`compare_amounts` 这类工具在错误的场景调用会产生误导性结论。
- 单人自用，不能接受「多一次 LLM 调用只为了选 Agent」——路由本身必须免费。
- 升级（转人工）必须是**停止编造**的硬节点，不能只是 prompt 里的一句「建议转人工」。

## 备选方案

| 方案 | 优点 | 缺点 | 额外调用 |
|---|---|---|---|
| A. 单 Agent + 全工具 | 最简单；上下文统一 | 工具越权；输出契约混淆；无法按角色独立评测/降级 | 0 |
| B. 单 Agent + 按意图切换 system prompt | 便宜；无路由开销 | 仍是同一个"人格"，工具白名单无法按角色物理隔离 | 0 |
| C. 意图路由 + 主辅协作（现状） | 工具白名单按角色物理隔离；可独立评测/独立降级；升级是独立节点 | 4 套 profile 维护成本；并行时 +1 次 Composer 调用；路由分数是启发式 | 0（单 Agent 时） |
| D. LLM 自主 handoff（模型决定传给谁） | 灵活 | 每次多一轮 LLM 决策；不可预测；调试困难 | +1~2 |

## 决策

采用 **C**，具体：

1. **路由不用 LLM**：`_domain_scores()` 用「意图基分（专属 0.75 / 通用 0.55）+ 关键词命中（每命中 +0.18，封顶 0.45）+ 实体加权（`error_code` +0.2、`amount` +0.15）」打分，取最高为主 Agent，第二高若 `≥0.45` 且 `≥主分 × 0.55` 成为辅助 Agent。**零额外模型调用**。
2. **工具白名单按角色物理隔离**：`BaseAgent.get_tools()` 返回 shared RAG + 该角色专属工具，越权调用直接返回 `{"success": false, "error": "工具不在 X Agent 白名单中"}`。
3. **升级是独立节点**：`EscalationAgent.handle()` 不调用 LLM，只生成结构化交接信息，避免"继续编造已完成的后台操作"。
4. **在线反馈闭环**：Monitor 每 10s 把成功率/延迟折算成 `monitor_penalty` 回写，`_best_agent()` 据此降权。

## 后果

**正面**
- 权限隔离可验证：`test_agent_tool_scopes_are_real_and_isolated` 已经锁住"技术 Agent 拿不到账单工具"。
- 可独立降级：某个角色失败时 `_execute()` 降级到 GeneralAgent，不影响其他角色。
- 可独立评测：`/health` 按角色暴露 `routing_score`、`available_tools`、`model`，能看出是谁在拖后腿。
- 路由零成本，且行为可解释（`routing_reason` 里直接给出三个分数）。

**负面 / 风险**
- 4 套 `AgentProfile`（role/mission/workflow/input/output contract/tool_scope）维护成本高，改一处要同步 4 处。
- 路由权重是启发式，没有数据支撑；`_domain_scores` 里的关键词表与意图识别的关键词表**是两套**，存在不一致风险。
- 并行协作时 Composer 多 1 次调用，且 Composer 失败时降级为字符串拼接（`\n\n补充说明：`），观感一般。
- **降级重试会重复计数**：`_execute()` 里 fallback 再跑一次 GeneralAgent，一次用户请求在指标里算 2 次，成功率被"救援成功"抬高。

## 证据

- ✅ 已有：工具白名单隔离、升级节点非 LLM、路由原因可解释——都是**结构性质**的证据（测试可证），不依赖效果数据。
- ❌ 缺：单 Agent vs 多 Agent 的 judge 分数对照、**工具越权率**、升级召回/精确率。→ 待实验 B。
- ⚠️ 现有 `dialog_cases.json` 只有 16 条（多轮 8 条），不足以支撑结论，需先扩到 40 条多轮。

## 重审触发条件

1. 实验 B 显示单 Agent 的 judge 综合分差 `< 0.02` **且** 越权率 `< 5%` → 退化为单 Agent，砍掉 4 套 profile 与 Composer。
2. 实验 B 显示越权率 `> 20%` → 本 ADR 的论据从「效果更好」改为「安全边界」，并把越权率写进 CI 门禁。
3. 出现「同一请求需要 3 个以上角色」的真实用例 → 说明路由粒度太细，合并为「前台 / 专家 / 人工」三级。
4. 接入真实工单系统 → 升级节点改为真实 webhook，EscalationAgent 需要重新设计（当前明确不创建真实工单）。
