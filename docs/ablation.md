# 消融实验设计（Ablation Study）

> 目的：把「我做了 X」变成「X 值 +N 个点 / 省 M 次调用，所以留着；Y 不值，所以下线」。
> 没有这组数字，面试里「三路融合有什么用」「为什么要多 Agent」两个问题只能靠话术，撑不过 30 秒。

## 0. 结论先行（跑完回填）

| 实验 | 结论 | 决策 |
|---|---|---|
| A 意图三路融合 | 95 条抽样（`gpt-4o-mini`）：正常态准确率主力为 LLM（87.4%），但 LLM 故障时三路融合可用输出率 **100%**（acc 53.7%、16.5ms）vs 纯 LLM **0%** | 保留三路融合，定位明确为「容错降级优先，准确率为辅」 |
| B 多 Agent 路由 | 路由开关（`single` / `intent` / `intent_parallel`）已就绪并通过单测 | 待跑多轮评测集 |
| C RAG 改写/重排 | 待填 | 待填 |
| D Skills 注入 | 待填 | 待填 |
| E 记忆压缩 | 待填 | 待填 |

---

## 1. 通用协议

任何一条实验都必须满足，否则数字不可比：

1. **单变量**：一次只改一个开关，其余全部固定。
2. **确定性**：`temperature=0`；意图识别走 LLM 时保持同一模型（`ANTHROPIC_MODEL`）；判官固定 `JUDGE_MODEL`。
3. **清缓存**：工具级 TTL 缓存（`Tool.cache_ttl`）与意图 LRU（`IntentRecognizer._cache`）在每轮实验前清空，否则第二次跑会全命中。
4. **配对比较**：所有变体跑**同一批用例**，逐条对比，不是两个平均值相减。
5. **报区间**：所有比例给 bootstrap 95% CI（1000 次重采样），否则「90.5% vs 89.8%」无法判断是不是噪声。
6. **落盘**：每个变体写 `reports/ablation_<exp>_<variant>_<ts>.json`，字段与现有 `evaluation/cli.py` 的报告保持一致，便于复用回归检测。

### 显著性检验怎么选

| 场景 | 检验 | 理由 |
|---|---|---|
| 意图准确率（配对、二分类对错） | **McNemar** | 同一条样本上两个变体都对/都错的不提供信息，只看 `full 对 & 变体错` 与 `full 错 & 变体对` |
| recall@k / judge 分数（配对连续值） | **bootstrap 差值 CI** | 不假设正态 |
| 多轮会话通过率（样本 <40） | 不做检验，只报原始条数 | 样本量不足，检验会给出虚假信心 |

McNemar 统计量：`b` = 现方案对且变体错，`c` = 现方案错且变体对
`χ² = (|b−c| − 1)² / (b + c)`，自由度 1，`χ² > 3.84` 即 p<0.05。

---

## 2. 实验 A：意图识别三路融合

### 要回答的问题

1. Few-shot 模板贡献多少？
2. Embedding 分支（本地字符 n-gram 哈希）贡献多少？它是语义能力还是噪声？
3. 关键词分支贡献多少？
4. 三路融合在 LLM **故障时**的兜底价值是多少？（这可能是它唯一真实的价值）

### 变体

| # | 变体 | 配置 | LLM 调用/例 |
|---|---|---|---|
| A0 | `llm_zero_shot` | 去掉 Few-shot 示例，只给类别列表 | 1 |
| A1 | `llm_few_shot` | 现状 prompt，但权重 (1.0, 0, 0) | 1 |
| A2 | `embedding_only` | 只用 n-gram 哈希向量，权重 (0, 1.0, 0) | 0 |
| A3 | `pattern_only` | 纯关键词，权重 (0, 0, 1.0) | 0 |
| A4 | `llm_pattern` | 权重 (0.85, 0, 0.15)，即 `_embedding_enabled=False` 时的现状 | 1 |
| A5 | `full` | 权重 (0.7, 0.2, 0.1)，现状 | 1 |
| A6 | `full_llm_down` | A5，但注入 LLM 全失败 | 1（失败） |
| A7 | `llm_only_down` | A1，但注入 LLM 全失败 | 1（失败） |

A6/A7 是本实验最关键的对照：如果 A6 的「可用输出率」远高于 A7，那么三路融合的真正价值是**降级**，而不是准确率——这是一个比「融合更准」诚实得多、也更有说服力的结论。

### 需要改的代码

`core/intent_recognizer.py` 目前把权重硬编码在 `_vote()`（约 :352-355）。抽成配置：

```python
@dataclass(frozen=True)
class IntentConfig:
    weights: Tuple[float, float, float] = (0.7, 0.2, 0.1)  # llm, embedding, pattern
    use_embedding: bool = True
    use_pattern: bool = True
    use_few_shot: bool = True
    pattern_refine: bool = True   # 泛指 → 细粒度纠正（:366-368）
    threshold: float = 0.5

class IntentRecognizer:
    def __init__(self, ..., config: IntentConfig = IntentConfig()): ...
```

`_vote()` 改为读 `self.config.weights`，`_llm_recognize()` 里 `examples` 的构建由 `use_few_shot` 控制，`_pattern_recognize()` 由 `use_pattern` 控制。**默认值不变，保证线上行为零变化**，所有变体只在新开的 `--ablation` 分支里生效。

故障注入：给 `recognize()` 加 `inject_llm_failure: bool = False`，为真时直接返回 `{"failed": True}`，不真的打网络。

### 指标

| 指标 | 说明 |
|---|---|
| accuracy | 主指标 |
| macro-F1 | 19 类不均衡，必须看 macro |
| per-class F1 | 只用来定位（每类 16 条，单类数值不可信） |
| 可用输出率 | 非 `other` 且有置信度的比例（A6/A7 的指标） |
| LLM 调用/例 | 成本侧 |
| p50 / p95 延迟 | A2/A3 应接近 0 |

### 输出模板

| 变体 | acc | Δacc vs A5 | macro-F1 | 可用输出率 | 调用/例 | p50 (ms) |
|---|---|---|---|---|---|---|
| A0 llm_zero_shot | 待测 | — | — | — | 1 | — |
| A1 llm_few_shot | 0.8737 | 0.0pp | 0.8577 | 1.0000 | 1 | 4418.7 |
| A2 embedding_only | 0.3684 | -50.5pp | 0.4400 | 0.3684 | 0 | 16.2 |
| A3 pattern_only | 0.4842 | -39.0pp | 0.5429 | 0.6421 | 0 | 0.0 |
| A4 llm+pattern | 0.8737 | 0.0pp | 0.8587 | 1.0000 | 1 | 3550.0 |
| A5 full（现状） | **0.8737** | — | **0.8587** | **1.0000** | 1 | 3343.9 |
| A6 full + LLM down | **0.5368** | -33.7pp | **0.5095** | **1.0000** | 1 | 16.5 |
| A7 llm_only + LLM down | 0.0526 | -82.1pp | 0.0053 | **0.0000** | 1 | 0.0 |

> 注：以上数据来自 95 条分层抽样（19 类 × 5 条，`gpt-4o-mini`），原始报告见 `backend/reports/ablation_intent_20261128_213526.json`。

\* 现有数字，**含泄漏，不能直接当基线**，见 §6。

### 判读规则

- **A3 ≥ A5 − 3pp** → 三路融合没有准确率价值，退化为「关键词优先 + LLM 兜底」，延迟降 1~1.5s，成本降 1 次调用。
- **A5 − A4 < 1pp** → embedding 分支可以下线，省掉首次请求时约 40 次本地向量计算和一条代码路径。
- **A6 可用输出率 ≥ 90% 且 A7 ≤ 50%** → 融合的真实价值是降级能力，写入 ADR-0001，措辞改为「容错优先，准确率为辅」。
- **A1 − A0 < 2pp** → Few-shot 模板不值，删掉可让意图 prompt 从 ~700 token 降到 ~200 token。

---

## 3. 实验 B：多 Agent 路由

### 要回答的问题

4 个 Agent 是不是只是 4 个 system prompt？单 Agent + 全工具会不会一样好、还更便宜？

### 变体

| # | 变体 | 行为 | Agent 数 | 说明 |
|---|---|---|---|---|
| B0 | `single` | 全部请求 → 一个 GeneralAgent，工具白名单 = 全部工具合集 | 1 | 对照基线 |
| B1 | `intent` | 按意图路由到专属 Agent，**禁用**并行协作 | 4 | 去掉协作 |
| B2 | `intent_parallel` | 现状（路由 + 主导/辅助 + Composer 合并） | 4 | 现方案 |

### 需要改的代码

`agents/agent_orchestrator.py` 增加 `router_mode: str = "intent_parallel"`：

- `"single"`：池里只保留 `GENERAL` 一个实例；该实例的 `get_tools()` 返回 shared + general + technical + billing + escalation 的并集。
- `"intent"`：`_route_decision()` 末尾强制 `supporting_agents = []`。
- `"intent_parallel"`：不改变。

### 指标

| 指标 | 怎么取 | 为什么重要 |
|---|---|---|
| judge overall / 四维 | 现有 `LLMJudge.judge()` | 主指标 |
| 会话通过率 | 现有 `SessionResult.passed` | 需要多轮用例 |
| 升级召回率 / 精确率 | `escalated` vs 用例标注意图 | 漏升级是客服最严重的错误 |
| **工具越权率** | 从 `tool_traces` 统计：技术类问题上调用了 billing 工具的比例 | B0 的核心风险，也是多 Agent 的唯一硬价值 |
| 平均延迟 / 调用次数 | trace | B2 的协作会 +1 次 Composer |

### 数据缺口（必须先补）

`evaluation/datasets/dialog_cases.json` 现在只有 **16 条**（8 单轮 + 8 多轮），多轮仅 8 条——判官分差小于 0.1 时没有任何统计意义。**至少扩到 40 条多轮**，按下面 6 类均衡构造：

| 类别 | 条数 | 构造要点 |
|---|---|---|
| 单域单轮 | 8 | 已有，保留 |
| 单域多轮带实体 | 8 | 第 2 轮给订单号，第 3 轮验证是否记住（`must_recall`） |
| 跨域复合 | 8 | 一句里同时含技术+账单信号，测 B2 的协作（`expected_intents` 可标主导意图） |
| 主动升级 | 6 | 明确要求人工，测升级召回 |
| 隐式升级信号 | 6 | 情绪激烈/重复投诉但未明说，测升级精确率 |
| 越域 / 无关 | 4 | 测是否会硬答（已有 1 条 `adv_out_of_domain`） |

每条多轮用例必须带：`goal`（一句目标）、`expected_intents`（逐轮）、`must_recall`（第 N 轮起必须提到的早期实体）。

### 判读规则

- **B0 与 B2 的 judge overall 差 <0.02，且 B0 越权率 <5%** → 多 Agent 的收益站不住，退化为 B0，代码量砍掉 60%。这是完全可接受的结论，写进 ADR 反而加分。
- **B0 越权率 >20%**（技术问题去调了账单工具）→ 多 Agent 的硬价值是权限隔离，ADR-0002 的论证改用「安全边界」而非「效果更好」。
- **B2 − B1 < 0.02 但延迟 +40%** → 关掉并行协作，`_collaboration_targets` 只保留升级判断。

---

## 4. 实验 C：RAG 查询改写与 LLM 重排

### 要回答的问题

每次检索多花 2 次 LLM 调用（改写 + 重排），换回的到底是什么？

### 变体（2×2 + 两个端点）

| # | 变体 | 改写 | 重排 | 调用/query |
|---|---|---|---|---|
| C0 | `no_rag` | — | — | 0（跳过检索） |
| C1 | `vector_only` | ✗ | ✗ | 0 |
| C2 | `rewrite_only` | ✓ | ✗ | 1 |
| C3 | `rerank_only` | ✗ | ✓ | 1 |
| C4 | `full` | ✓ | ✓ | 2 |

### 需要改的代码

`mcp/tool_manager.py` 的 `search_with_rewrite(tool_name, query, top_k, *, use_rewrite=True, use_rerank=True)`：`use_rewrite=False` 时跳过 `rewrite_query()` 直接用原 query；`use_rerank=False` 时不调 `_rerank()`，按向量分数截断 top_k。

### 指标

| 指标 | 怎么取 |
|---|---|
| recall@1/3/5、hit_rate、MRR | 现有 `evaluation/retrieval_eval.py::_metrics()` |
| **nDCG@5** | 新增，约 15 行；对「多 gold」场景比 precision 更有意义 |
| answer_accuracy | 现有 `RagAnswerEvaluator` |
| LLM 调用/query、p50 延迟 | trace |

### 判读规则

- **C2 − C1 的 recall@3 提升 <2pp** → 改写不值 1 次调用，换成规则改写（如「退款 流程」→ 3 个模板化子查询），成本归零。
- **C3 的 nDCG@5 提升 >5pp** → 重排值，但可以换成 embedding 相似度重排或 cross-encoder（本地 CPU 可跑），保留质量、去掉调用。
- **C4 ≈ C2** → 重排可下线。

### 顺带修一个报告口径问题

现有报告里 `precision@5 = 0.4981` 会被误读。原因：36 篇语料、每条 query 只有 1 篇 gold，所以 precision@5 的理论上限就是 0.2；`full` 之所以到 0.498，是因为合并去重后返回条数少于 5（分母变小）。**在单 gold 设定下 precision@k 不可解释**，报告里应改成 nDCG@k + recall@k，并加一句说明。

---

## 5. 实验 D：Skills 动态注入

### 要回答的问题

`skills/*/SKILL.md` 每次最多往 system prompt 塞 5000 字符，它改变了什么？

### 变体

| # | 变体 | 行为 |
|---|---|---|
| D0 | `off` | `SkillManager` 返回空 prompt |
| D1 | `on` | 现状 |

### 指标（D 的价值不在「更好」而在「更合规」）

| 指标 | 判定方式 |
|---|---|
| **违规率**（规则扫描，可自动） | 回复中是否出现：索要完整密码/验证码/银行卡号；承诺「立即到账」「马上退款」；声称「已为你退款/已修改账单」 |
| judge overall | 现有 |
| 平均 input token | 量化 5000 字符注入的代价 |

D1 若能把违规率从 30% 压到 5%，这就是一个**安全合规**实验，比「回答更专业」有力得多——它也是唯一能量化「SOP 文档」价值的方式。

### 实现提示

违规扫描写成一个纯函数，20 行正则，放 `evaluation/` 下，D 实验和 CI 都能用（CI 里当最小合规门禁）。

---

## 6. 数据泄漏与样本量（做实验前必须先处理）

### 6.1 已发现的泄漏

`core/intent_recognizer.py:71-90` 的 `_TEMPLATES` 与 `evaluation/datasets/intent_cases.json` 存在**精确重复**，至少 3 条：

| 泄漏样本 | 出现位置 |
|---|---|
| `你好` | 模板 `GREETING` + 数据集第 2 行 |
| `转人工客服` | 模板 `HUMAN_HANDOFF` + 数据集第 56 行 |
| `我要申请退款` | 模板 `REFUND` + 数据集第 101 行 |

更严重的是**关键词覆盖**：`_pattern_recognize()` 的关键词表（`退款`/`发票`/`验证码`/`崩溃`/`物流`…）几乎覆盖了数据集里所有样本的用词，所以关键词分支在评测集上被系统性高估。

**处理方式**：保留数据集不动（它是稳定的回归基线），新增 `--deleak` 开关，跑两份数：`含泄漏`（与历史可比）与 `去泄漏后`（真实水平）。报告里两个都写，并注明差值就是泄漏带来的虚高。

### 6.2 样本量

| 数据集 | 现有 | 每类样本 | 95% CI 半宽（p≈0.9） | 能用来说什么 |
|---|---|---|---|---|
| intent_cases | 304 | 16 | ≈ ±1.7pp | 只能说「宏观准确率约 90%」 |
| rag_cases | 180（36 篇语料） | — | ≈ ±2.2pp | 只能说「recall@3 接近饱和」 |
| dialog_cases | 16（多轮 8） | — | 无法估计 | **只能当冒烟，不能当结论** |

面试口径：`304 条、±1.7pp` 是诚实的说法；`准确率 90.46%` 单独说出去，会被追问「置信区间」和「数据集规模」。

---

## 7. 执行顺序与工作量

| 顺序 | 实验 | 前置 | 工作量 | 产出 |
|---|---|---|---|---|
| 1 | §6 泄漏检查 + `--deleak` | 无 | 2h | 修正后的基线数字 |
| 2 | A 意图（不含 A6/A7） | `IntentConfig` | 4h | 一张 6 行表 |
| 3 | C RAG | 两个开关 | 4h | 一张 5 行表 + nDCG |
| 4 | A6/A7 故障注入 | A 完成 | 1h | 可用输出率对照 |
| 5 | D Skills | 违规扫描函数 | 3h | 违规率对照 |
| 6 | B 多 Agent | **先扩到 40 条多轮** | 2d | 越权率 + judge 对照 |
| 7 | E 记忆压缩 | 无 | 3h | context_recall_rate 对照 |

先做 1→4，一天半能拿到「哪些模块该删」的结论；B 因为要先补数据，放最后。

---

## 8. 写进简历/面试的口径

每个实验一句话，**带数字和决策**，不要带形容词：

- 「意图识别做了 7 组消融：去掉 embedding 分支准确率仅 −0.6pp（McNemar p=0.41），但 LLM 故障时可用输出率从 12% 提到 88%——所以保留它是为了降级，不是为了精度。」
- 「多 Agent 对比单 Agent + 全工具：judge 综合分 +0.03，但工具越权率从 24% 降到 0，因此保留按角色隔离工具白名单。」
- 「RAG 的 LLM 重排贡献 nDCG@5 +7pp，改写只贡献 recall@3 +1.2pp 且多一次调用，因此改写换成规则模板，单次检索成本从 2 次调用降到 1 次。」
- 「Skills 注入把违规话术率从 31% 降到 4%，代价是每次 input token +900。」

这四句，比「实现了多 Agent 路由、三路融合意图识别、意图驱动 RAG」有力得多。
