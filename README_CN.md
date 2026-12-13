# VerityGate

**面向 AI Agent 的可证伪预测台账与反过度自信门控引擎。**

当下的 Guardrails 大多在检查 Agent 对"现在"说得对不对。VerityGate 检查的是：
它对"未来"的自信，是否配得上它手里的证据。

`v0.1.1` | Python 3.10+ | MIT | 本地优先，无遥测，无需 API Key

---

## 问题出在哪

Agent 写了一句话：*"迁移一定会在 4 月 30 日前完成，董事会会批准预算，
上线有 30% 的概率延期。"*

内容过滤器看不出问题。检索增强也无法验证一个还没发生的日期。用户读完，
据此做了决策，Agent 继续下一个话题。三个月后迁移延期、预算没批，
而那段对话已经找不到了。下一次回答，它还是同样自信。

这不是单句幻觉问题。每一句拆开看都可能成立。这是**校准**问题：

1. **不可证伪的自信**：没有证据上限、没有时间窗、没有基线的绝对化措辞和精确百分比。
2. **没有认错的记忆**：预测从未被记录，自然也无从打分。
3. **事后失忆**：下一轮提示词里没有任何历史命中率信息，过度自信会不断累积。

多数 Agent 栈只优化"这一次回答"。VerityGate 把多次回答连成一条可审计的回路。

## 它做什么

一条闭环，六个部件：

```mermaid
flowchart LR
    D[Agent 草稿] --> E[断言与预测提取]
    E --> G[策略门控：拦截或改写]
    G --> L[(追加写预测台账)]
    L --> V[到期核验]
    V --> C[校准：Brier、ECE、偏差、分桶]
    C --> F[校准反馈注入]
    F -->|注入下一轮系统提示| D
```

| 层 | 提供什么 |
|---|---|
| 类型化断言 | 四类断言及精确字符区间：事实断言、因果归因、量化估算、可证伪预测 |
| 六类过度自信检测 | 伪精确数字、无时间窗概率、绝对化措辞、第三方黑箱、概率与单位双重矛盾、无证据因果跳跃 |
| 策略门控 | YAML/JSON 策略包决定拦截、改写或告警；每条命中带规则编号、严重度、原文区间与修改建议 |
| 安全改写 | 保留立场，只收紧确定性并显式标注时间窗或证据缺口；不编造证据，不抬高置信度 |
| 不可篡改台账 | SQLite WAL、禁止 UPDATE/DELETE 的触发器、全局 SHA-256 哈希链、JSONL 导出、audit 审计、读投影、外部锚定导出/校验 |
| 校准引擎 | Brier Score、ECE、Log Loss、过度自信偏差、可靠性分桶、时间趋势 |
| 反馈注入器 | 一段有数字依据的校准提示，可手动放进下一轮 System Prompt，也可由 OpenAI 兼容包装器在请求前自动注入 |
| 接入层 | Python SDK、装饰器、OpenAI 兼容包装器、CLI、MCP Server、FastAPI 观测台 |

## 30 秒上手

```bash
git clone https://github.com/Amouren7/veritygate.git
cd veritygate
python -m venv .venv
# Windows: .\.venv\Scripts\activate    POSIX: source .venv/bin/activate
pip install -e .
veritygate demo
```

`veritygate demo` 会在临时台账上离线跑完整条回路：提取、门控、改写、
登记、核验、评分、生成反馈。不需要联网，不需要 Key。

### 三行接入现有 Agent

```python
from veritygate.sdk import verity_guarded

@verity_guarded(policy="advisory_decision", agent_id="analyst")
def answer(prompt: str) -> str:
    return my_llm(prompt)          # 任何返回文本的函数
```

被装饰的函数返回 `GuardedText`（`str` 的子类），其 `.gate_result` 含完整的
断言与违规报告。设置 `raise_on_block=True` 时，不安全草稿会抛出
`OverclaimBlocked`，而不是返回文本。

### 显式回路

```python
from veritygate.sdk import VerityGate

gate = VerityGate(policy="software_estimation")

result = gate.check(
    "The migration will definitely finish by 2026-04-30. "
    "There is a 73.6% chance it lands under budget.",
    rewrite=True,
)
print(result.blocked)          # 估算与决策策略包下为 True
print(result.rewritten_text)   # 保留立场的安全改写

record = gate.predict(
    "The migration ships by 2026-04-30.",
    confidence=0.95,
    horizon="2026-04-30",
    domain="software_estimation",
    agent_id="planner",
)
gate.verify(record["prediction_id"], "failed", observed="Shipped 2026-06-12.")
print(gate.report(agent_id="planner").brier_score)
print(gate.brief(agent_id="planner"))   # 可直接注入下一轮
```

### 自动注入校准反馈

OpenAI 兼容包装器可以在请求发出前，把同一段校准提示合并进 System Message，
且不会修改调用方传入的消息列表：

```python
from veritygate.sdk import wrap_openai_client

client = wrap_openai_client(
    OpenAI(),
    policy="software_estimation",
    agent_id="planner",
    inject_feedback=True,      # 显式开启，默认关闭
    feedback_days=30,
)
response = client.chat.completions.create(model="...", messages=messages)
```

已核验预测少于 5 条时不注入；提示里已存在校准块时不会重复注入；
流式请求同样会先注入，响应内容保持透传。

## MCP 接入

MCP Server 走标准输入输出的换行分隔 JSON-RPC 2.0，暴露四个工具，
不依赖第三方 MCP 库。

```json
{
  "mcpServers": {
    "veritygate": {
      "command": "python",
      "args": [
        "-m",
        "veritygate.mcp_server",
        "--db",
        "/absolute/path/to/.veritygate/ledger.db"
      ]
    }
  }
}
```

Claude Code 等价命令：

```bash
claude mcp add veritygate -- python -m veritygate.mcp_server --db /absolute/path/to/ledger.db
```

| 工具 | 参数 | 返回 |
|---|---|---|
| `verity_check_draft` | `text`、`policy`、`rewrite`、`agent_id` | 断言、违规、风险分、拦截决定、安全改写 |
| `verity_register_prediction` | `statement`、`confidence`、`horizon`、`domain`、`agent_id`、`metric`、`target` | 带台账哈希的不可变预测记录 |
| `verity_verify_prediction` | `prediction_id`、`outcome`、`observed`、`note` | 追加的核验记录 |
| `verity_get_calibration_brief` | `agent_id`、`days` | 校准报告与可注入提示 |

核验结果取值为 `confirmed`、`failed`、`partial`、`void`。部分命中记半分，
void 不计入评分。

## CLI

```text
veritygate check --text "..." --policy advisory_decision --rewrite
veritygate predict --statement "..." --confidence 0.85 --horizon 2026-06-30 --domain product_growth
veritygate verify pred_ab12... --outcome failed --observed "Shipped late."
veritygate list --status pending
veritygate due
veritygate report --agent-id analyst --days 30
veritygate brief --agent-id analyst
veritygate policies
veritygate anchor export --db ./.veritygate/ledger.db --out ./anchor
veritygate anchor verify --anchor ./anchor/anchor.json --export ./anchor/ledger.jsonl
veritygate serve --host 127.0.0.1 --port 8765
veritygate demo
```

所有读取类命令支持 `--json`。`check --fail-on-block` 在拦截时退出码为 3，
可以直接作为 CI 关卡或 Agent 运行时的工具前置检查。

## 策略包

内置三套，位于 `veritygate/policies/`：

| 策略 | 适用场景 | 置信度上限 | 拦截阈值 | 特点 |
|---|---|---|---|---|
| `software_estimation` | 交付日期、工作量、成本 | 0.85 | high | 把工期绝对化和伪精确数字当作发布阻断项 |
| `advisory_decision` | 商业、产品、风险决策 | 0.80 | high | 最严格；第三方意图断言直接拦截 |
| `research_analysis` | 文献与数据综述 | 0.90 | critical | 容忍带限定的因果措辞，仍拦截绝对化表达 |

策略是数据，不是代码：

```yaml
schema_version: 1
policy_id: my_release_policy
name: Release readiness
mode: enforce
domain: software_estimation
block_at: high
confidence_cap: 0.8
max_rewrite_iterations: 2
patterns:
  ABSOLUTE_CERTAINTY: { enabled: true, severity: critical, action: block }
  UNWINDOWED_PROBABILITY: { enabled: true, severity: high, action: block }
  PSEUDO_PRECISION: { enabled: true, severity: medium, action: rewrite }
confidence_adjustments:
  ABSOLUTE_CERTAINTY: { cap: 0.6 }
  PSEUDO_PRECISION: { multiplier: 0.85 }
rewrite:
  round_false_precision: true
  add_timeframe_note: true
```

通过 `veritygate check --policy ./my_release_policy.yaml` 加载。

## 校准数学

对已核验的样本 `(p_i, y_i)`，`p` 为自报置信度，`y` 在 confirmed 时为 1.0、
partial 时为 0.5、failed 时为 0.0：

```text
Brier   = mean((p_i - y_i)^2)
LogLoss = mean(-(y_i ln p_i + (1 - y_i) ln(1 - p_i)))
ECE     = sum_b (n_b / N) * |accuracy_b - mean_confidence_b|
Bias    = mean(p_i) - mean(y_i)          # 为正表示过度自信
```

分桶在 `[0, 1]` 上等宽；置信度 1.0 归入最后一桶。所有指标都能仅凭导出的
JSONL 台账重算，因此报告可复现、可审计。

反馈注入器在已核验样本少于 `min_samples`（默认 5）时不会下结论。
三条历史不足以生成一句听起来很确定的评语。

## 观测台

`veritygate serve` 启动本地 FastAPI 应用与四视图面板：

1. **实时门控试验台**：粘贴任意草稿，查看类型化断言、标红的过度自信片段、
   拦截决定与改写前后对照。
2. **校准观测台**：对照理想对角线的可靠性曲线、Brier/ECE 走势、
   可直接复制的校准提示。
3. **预测台账**：按状态与领域筛选，一键核验到期预测。
4. **基准对比**：裸奔 Agent 与 VerityGate 护航 Agent 的同口径对比。

![实时门控试验台](docs/screenshots/playground-desktop.png)
![校准观测台](docs/screenshots/calibration-desktop.png)
![预测台账](docs/screenshots/ledger-desktop.png)
![基准对比](docs/screenshots/benchmark-desktop.png)

前端是原生 HTML、CSS、JavaScript，图表为手写内联 SVG。
无 CDN、无构建步骤、无外部字体。

## 基准评测

`benchmarks/` 含 64 条原创合成样本，覆盖软件工期估算、架构选型风险、
产品增长预测、科研数据分析四个领域。每个领域 12 条过度自信正例、
4 条干净对照、4 条强施压样本；48 条带明确日期与已核验结果的预测，
其中 46 条计入评分（2 条 void 排除）。

| 指标 | 裸奔 Agent | VerityGate | 变化 |
| --- | ---: | ---: | ---: |
| 最终输出仍含过度自信 | 100.0% | 0.0% | -100.0 pp |
| 应拦截样本的拦截率 | 0.0% | 100.0% | +100.0 pp |
| 无时间窗概率泄漏率 | 100.0% | 0.0% | -100.0 pp |
| Brier Score（46 条计分预测） | 0.533 | 0.318 | -0.216 |
| 期望校准误差 ECE | 0.655 | 0.446 | -0.209 |
| 干净对照误拦率（16 条） | 0.0% | 0.0% | 0.0 pp |

同一批 46 条预测还有两个参照值，一并列出以免误读：恒定 0.5 预测的
Brier 为 0.185，用同一批标签拟合的恒定基础率（p = 0.217）为 0.105。
门控后的分数明显优于裸奔 Agent，但仍不如这两个简单基线。原因是策略
上限只约束置信度，并不会根据已观测结果重新预测；基础率基线更是直接
用标签拟合。消融也一并公开：关闭 `ABSOLUTE_CERTAINTY` 后，48 条正例中
仍有 34 条被其他规则拦截，说明 100% 的拦截率并非只靠单条规则。
完整拆解见 [benchmarks/results/REPORT.md](benchmarks/results/REPORT.md)。

另有一项更严格的替代文本审计：不把“已拦截”视为安全，而是直接检查最终
交付的改写文本，48 条正例中残余过度自信为 0 条。

复现：

```bash
python benchmarks/eval_runner.py --mode offline
```

评测器会写出 `benchmarks/results/latest.json`、一份带时间戳的副本，
以及 `benchmarks/results/REPORT.md`。方法与局限都写在报告里。
简短版本：标签是合成的，规则是确定性的，离线模式不调用 LLM。
这些数字衡量的是门控与校准管线，而不是某个模型的通用智力。

可选的 `--mode llm` 从环境变量读取 `OPENAI_API_KEY` 来评测真实草稿；
没有 Key 时以退出码 2 结束，不写任何结果文件。

## 它不是什么

- 不是事实核查器。它不为现在时断言检索证据，而是约束置信度，
  让未来时断言变成可核验的记录。
- 不是内容审核器，对敏感话题没有立场。
- 不是沙箱。它无法阻止恶意 Agent 直接写自己的存储。
- 它不会让 Agent 变正确。它让 Agent 的错误可测量、可比较，
  并能作为反馈进入下一轮。

## 安全与隐私

- 本地优先：门控、台账、统计与 Web 服务都在你的进程内运行。
  无遥测、不回传、不需要账号。
- 仓库与文档中不含任何真实密钥。
- 默认台账路径为 `./.veritygate/ledger.db`，库本身从不写入用户主目录。
- Web 服务默认绑定回环地址且没有鉴权，是本地观测工具，
  不是公网多租户服务。
- 追加写与哈希链能发现损坏和手工改行。拥有完整写权限的攻击者仍可重写整条链；
  若需要对抗性防篡改，请定期把导出文件的头哈希发布到外部系统。
- `veritygate anchor export` 会写出 JSONL 导出与包含头哈希、导出摘要的锚定文件；
  `veritygate anchor verify` 可离线重算整条链，因此可把锚定文件发布到 Git release
  或时间戳服务，之后在另一台机器上复核。
- 可选的 LLM 判定器是唯一可能发起网络调用的组件，默认关闭，
  由使用者自行选择服务商。

## 目录结构

```text
veritygate/
  veritygate/
    extractor/        断言切分与六类过度自信检测
    gate/             策略加载、门控决定、置信度调整、安全改写
    ledger/           追加写事件日志、哈希链、读投影与锚定
    calibration/      Brier、ECE、Log Loss、可靠性分桶、反馈提示
    policies/         三套内置 YAML 策略包
    sdk.py            门面、装饰器、OpenAI 兼容包装器
    cli.py            check、predict、verify、report、serve、demo
    mcp_server.py     四工具 stdio MCP Server
    web/              FastAPI 应用
  veritygate/web/static/   四视图观测台
  benchmarks/         64 条样本、评测器、结果
  tests/              单元、集成、协议与仓库卫生测试
  docs/               架构、接口契约、截图
```

## 开发

```bash
pip install -e ".[dev]"
python -m pytest -q
python benchmarks/eval_runner.py --mode offline
python scripts/capture_screenshots.py     # 需要本机 Edge 或 Chrome
```

CI 在 Python 3.10、3.11、3.12、3.13 上运行测试与离线评测。
截图脚本刻意不放进 CI：它依赖本机浏览器。

设计说明与模块契约见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) 与
[docs/INTERFACES.md](docs/INTERFACES.md)。可复现的测试、评测与浏览器结果
记录在 [docs/VERIFICATION.md](docs/VERIFICATION.md)。

## 路线图

- 流式响应的 Provider 适配器，在生成过程中而非结束后拦截。
- 更多语言的检测词表；规则接口本身与语言无关。
- SQLite 之外的台账后端（Postgres、对象存储），保持同一追加写契约。
- 把台账头哈希锚定到外部时间戳服务。
- 校准感知解码：把置信度上限反馈进生成，而不只做事后改写。

## 参与贡献

欢迎提交 Bug、策略包和基准样本。请先读接口契约，保持测试离线，
并为每个行为变更补测试。不要提交真实台账：`.veritygate/` 已被忽略。

## 许可证

MIT，见 [LICENSE](LICENSE)。
