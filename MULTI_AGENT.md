# 多智能体架构与框架优先开发约定

项目以 LangChain 实现智能体执行、原生工具调用和结构化报告，以 LangGraph 实现主检测图及后台团队协作。业务代码负责来源核验、规则依据、用户隔离和数据库结果，不自建模型工具协议、执行循环或 JSON 补全器。

## 框架与业务的职责

| 能力 | 实现 |
| --- | --- |
| 智能体工具循环 | `langchain.agents.create_agent`，框架内部执行工具节点 |
| 原生工具协议 | ChatModel 的 `bind_tools`，保留 `AIMessage.tool_calls` 与 `ToolMessage` |
| 报告解析和字段校验 | `ToolStrategy(PydanticSchema)`，最终读取 `structured_response` |
| 结构／业务错误反馈 | ToolStrategy 错误处理；业务前置条件通过 Pydantic 校验器接入 |
| 模型决策限额 | `ModelCallLimitMiddleware`；下一轮只分配剩余预算 |
| 工具调用限额 | `ToolCallLimitMiddleware`；包含结构化提交调用 |
| 模型网络重试 | `ModelRetryMiddleware`，仅连接失败、限流及暂时性服务端错误 |
| 团队编排 | LangGraph `StateGraph`、条件边、`Send` 与报告合并 reducer |
| 主检测重试与检查点 | LangGraph `RetryPolicy` 与 PostgreSQL saver |
| 来源、规则与任务权限 | 业务工具、Pydantic 业务校验及 `SessionRepository` |
| 调度与结果保存 | 有界后台执行器、PostgreSQL 任务表及前端独立查询 |

已删除文本动作适配器及其 JSON 解析／补括号逻辑。原生调用与结构化结果由框架处理，模型返回文本 JSON 不会被程序解释为工具调用。

## 三个角色怎样协作

1. 协调者调用 `inspect_team`，读取实际报告、未答问题和预算，提交 `CoordinationDecision`。
2. 首轮 `action=delegate` 必须同时分派两位专家；团队图通过动态 `Send` 并行执行。
3. 指令边界专家调查控制企图、指令来源与信任边界，提交 `BoundaryFinding`。
4. 行为风险专家查阅真实规则、按需检索案例，调查请求行为与允许范围，提交 `BehaviorFinding`。
5. 协调者审查本轮报告，选择只让一位或两位补查，或以 `action=finish` 结束并保留未解决事项。

两位专家可调用 `ask_peer` 留下实际问题；协调者决定是否安排下一轮，并在分派中附真实 `question_ids`。专家使用 `read_peer_report` 读取上一轮同伴报告；补查完成后，程序将报告摘要关联为问题回复。当前是按轮交接，不是即时自由聊天。每轮重新建立模型消息历史，跨轮传递结构化报告和问题。

报告由框架临时生成的 Schema 工具提交，分别名为 `CoordinationDecision`、`BoundaryFinding` 和 `BehaviorFinding`。不再额外注册手写的提交、分派或结束工具，也不根据解析出的文本自行调函数。

## 结构正确之外还校验什么

Pydantic 模型集中在 `agent/review_schemas.py`，禁止未知字段。业务校验器还要求：

- 专家实际读取输入；行为专家实际调用规则查阅，明确判断需读相关规则全文。
- 引用已用 `verify_evidence` 核验为真实原文；边界专家只能引用输入。
- 行为风险规则编号属于实际查阅的服务端规则；案例相似不能替代违规依据。
- 风险报告缺少输入证据或规则依据时保留不确定性。
- 协调者先查看团队，首轮不跳过专家，不超轮数，不把不存在或已答问题作为待答分派。

校验失败由 ToolStrategy 返回可修正反馈，重新调查仍计入原预算。反馈只包含服务端定义的提示，不回显原始模型响应、校验输入或 API Key。工具仅开放原文、规则、检索与同伴报告操作，不提供任意命令、代码或 URL 执行。

## 主请求与后台团队的边界

主检测图输入命中即 `input_detection → END`。API 只创建并提交后台任务，不等待调查；正常 SSE 为 `input_detection → done`，随后关闭。前端通过 `GET /api/review_tasks/{task_id}` 独立查询，用户可以继续下一轮会话。

后台使用独立并发闸门，不占主聊天名额；队列满或调查失败只使研判降级。任务、进度和结果存于 `security_review_tasks`，查询和回写均按登录用户隔离，旧 `pending` 不覆盖服务端完成结果。后台任何结论均不改变已经返回的输入拦截裁决。

当前只有输入拦截触发团队研判，输出拦截不额外提交任务。

## 模型能力与运行预算

后台必须连接支持原生 `tools` 的模型服务，沿用 `CHAT_API_URL`、`CHAT_MODEL`、`CHAT_API_KEY` 及请求级聊天连接配置。本仓库的本地文本推理服务尚未实现该协议，会在加载模型之前明确拒绝工具请求，不能以普通聊天成功推断后台能力可用。

| 配置 | 默认值 | 语义 |
| --- | --- | --- |
| `REVIEW_MAX_WORKERS` | 2 | 单个 API 进程运行任务数，范围 1～32 |
| `REVIEW_MAX_PENDING` | 16 | 额外等待容量，范围 0～1024，满载立即降级 |
| `REVIEW_TASK_TIMEOUT` | 300 秒 | 含排队的任务有效期，必须大于 0 |
| `REVIEW_MODEL_TIMEOUT` | 45 秒 | 每次请求超时，结合剩余任务有效期，必须大于 0 |
| `REVIEW_MODEL_MAX_RETRIES` | 2 | 框架暂时性网络错误重试次数，范围 0～3；鉴权和参数错误不重试 |
| `REVIEW_AGENT_MAX_STEPS` | 8 | 每位智能体跨轮累计模型决策上限，范围 1～30 |
| `REVIEW_MAX_ROUNDS` | 2 | 调查轮数上限，包含首轮，范围 1～5 |

`model_decision_counts` 记录完成的模型决策，结构校验反馈后的再次决策也计入；`model_request_attempts` 记录底层模型请求尝试，包括网络重试。SDK 重试关闭，由框架统一管理；最多重试 N 次表示一次决策最多 N+1 次请求尝试。每位智能体累计工具预算为决策上限的四倍，含结构化提交；禁止对有副作用的工具统一自动重试。

## 可观察性与故障

公开结果包含阶段、轮次、协调报告、两份专家报告、实际工具活动、分派问答和执行统计。自定义框架中间件只接入任务有效期、审计、安全错误和统计，不重写循环、模型重试或工具路由。前端兼容历史报告，新字段采用可选扩展。

整体状态为 `complete/partial/unavailable`。专家均提交后仍可能因未解决问题而为 `partial`；这与执行失败不同。失败的 `execution_stats.error_code/error_message` 区分模型能力不足、连接或鉴权错误、缺少结构化结果和预算耗尽，原始响应与凭据不公开。

队列在 API 进程内，重启不自动续跑；过期未完成任务在查询时转为不可用。期限检查不强制杀死正在执行的线程。独立名额不代表独立 GPU，多实例也没有统一的全局限流。这些是当前部署边界，不能宣称框架自动提供了持久队列和完整生产保障。

## 其他模型链路的审查结果

- 普通聊天已有 LangChain ChatModel、PromptTemplate、消息裁剪与流式接口，保留这些标准实现。
- 输出审核已有 `with_structured_output(SafetyVerdict)` 与 `JsonOutputParser`，保留其既定故障策略，不因重构改变安全语义。
- 输入检测利用 `safe/unsafe` 首 token 的 logprob 做置信门控，继续使用 ChatModel 元数据，不能机械地改为 JSON 首 token。
- 主图已有 LangGraph RetryPolicy、事件流和 PostgreSQL 检查点；研判任务不复用主会话检查点。
- 业务仓储、认证、并发隔离和 HTTP/SSE 生命周期不由 LangChain 代替。

## 源码与验证

### 代码导航

| 模块 | 职责 |
| --- | --- |
| `agent/review_agents.py` | 构建 LangChain Agent、配置提示词和读取结构化报告 |
| `agent/review_schemas.py` | 协调决策、专家报告及其业务校验契约 |
| `agent/review_tools.py` | 专家和协调者可调用的业务工具、权限上下文与工具反馈 |
| `agent/review_runtime.py` | 单个任务的运行空间、预算、活动记录和轮间问答状态 |
| `agent/review_middleware.py` | 任务期限、安全反馈、权限与审计中间件 |
| `agent/review_graph.py` | LangGraph 团队图装配、分派与汇合路径 |
| `agent/review_state.py` | 团队状态、并行报告合并与对外结果结构 |
| `agent/review_nodes.py` | 协调、专家调查、条件路由与结果汇总 |
| `agent/review_support.py` | 运行空间工厂、规则加载与错误映射 |
| `services/review_tasks.py` | 后台有界调度、任务持久化和状态查询服务 |
| `agent/pipeline.py` | 主防御图执行入口；输入命中后结束主图，不等待后台研判 |
| `agent/pipeline_nodes.py` | 主图检测、RAG、输出审查节点与条件路由 |
| `agent/pipeline_generation.py` | 回复生成、流式增量输出检测与取消处理 |
| `agent/pipeline_graph.py` | 主图装配、追踪和检测重试策略 |

主检测流水线与后台研判是分离的两条执行路径。主流水线拆分职责和其他 API / 推理模块布局见根目录 [README「目录结构」](README.md#目录结构)。

```bash
pytest tests/test_framework_agents.py tests/test_review_agents.py tests/test_review_team.py tests/test_review_tasks.py tests/test_agent_pipeline.py
ruff check src tests
cd frontend && npm run lint && npm run type-check && npm test && npm run build
```

单测使用原生 `AIMessage.tool_calls` 测试桩，真实运行框架工具节点、结构化解析与中间件，不依赖 GPU 或真实模型。真实模型冒烟仅验证接入和流程，不代表识别准确率、生产 SLA 或全部业务场景已被验证。完整协作时序见本地文档 [docs/multi-agent.md](docs/multi-agent.md)。
