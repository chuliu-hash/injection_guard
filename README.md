# InjectionGuard · LLM 安全护栏平台

给大模型应用套上安全护栏：**输入检测 → 生成回复 → 输出检测**，任一环节判定不安全即拦截，
用于防御提示注入、越狱等风险。附带可替换的本地推理服务与网页版对话控制台。

## 特性

- **双向检测**：检查用户输入的攻击意图，也检查模型输出是否违反安全规则；流式回复每约 512 token
  增量检测一次，命中即中断生成。
- **异步专家研判**：输入命中立即汇报拦截结果并结束当前会话请求；指令边界专家与行为风险专家在独立后台
  流程中并行分析，前者识别权限伪装 / 指令覆盖 / 任务劫持，后者依据安全规则审查具体请求行为。
  研判任务与结果按用户隔离存入服务端 PostgreSQL，前端独立查询并更新检测面板；不占用主聊天并发名额，
  分析失败、超时或队列满都不改变拦截结果，也不阻止继续发送消息。
- **开箱即用**：一条命令启动全部服务，自带 OpenAI 兼容的 LLM / Embedding 推理服务（含 Logprobs、
  `response_format`），也可只填云端模型地址。
- **多轮记忆**：同一会话自动带上之前的问答，轮数与 token 预算可配。
- **可选检索增强（RAG）**：用安全示例引导模型；没命中或检索失败自动降级，不阻断主流程。
- **多用户账号**：JWT 登录，会话与检测记录按用户隔离，存在服务端数据库里。
- **可观测**：每条回复都能查到检测结果，`GET /health` 暴露各模型调用的耗时与 token 用量。

## 技术栈

- **后端**：Python 3.10 + FastAPI；**LangGraph** 编排检测流水线，**LangChain** 做模型调用，**Milvus** 做向量检索。
- **持久化**：SQLAlchemy + PostgreSQL（唯一数据库后端，会话与 LangGraph 检查点共用）。
- **推理服务**：transformers + FastAPI，提供 OpenAI 兼容接口。
- **前端**：Vue 3 + Vite + TypeScript。

## 目录结构

| 路径 | 说明 |
|------|------|
| `src/injection_guard/agent/` | LangGraph 防御流水线与后台多智能体研判；流水线按共享辅助逻辑、节点、生成和图装配拆分 |
| `src/injection_guard/api/` | FastAPI 路由、请求模型、认证与 API 服务；`dependencies.py` 管理检测资源，流水线执行和请求校验位于独立模块 |
| `src/injection_guard/defense/` | 输入检测、输出安全审查与 RAG 检索实现 |
| `src/injection_guard/services/` | 聊天、GPU、任务调度与本地推理服务；`llm_server.py` 负责推理生命周期和接口，OpenAI 协议模型与 JSON 辅助逻辑位于 `llm_protocol.py` |
| `src/injection_guard/persistence/` | SQLAlchemy 数据模型、数据库连接与按用户隔离的仓储 |
| `frontend/` | 对话控制台（Vue 3） |
| `models/` | 本地模型权重（需自行下载） |
| `configs/` | 运行配置（端口、模型路径、服务参数） |
| `scripts/` | 各服务的启动脚本，用法见 `scripts/README.md` |
| `tests/` | 后端自动化测试 |

### 关键模块职责

| 模块 | 职责 |
|------|------|
| `agent/pipeline.py` | 防御流水线的稳定入口与 `DefenseAgent` 同步 / 流式执行封装 |
| `agent/pipeline_nodes.py` | 输入检测、RAG、输出检测节点及条件路由 |
| `agent/pipeline_generation.py` | 同步回复生成、流式增量、安全检测和客户端断流处理 |
| `agent/pipeline_graph.py` | 主状态图装配、节点追踪与检测重试策略接入 |
| `agent/pipeline_support.py` | 节点服务接口、运行时配置和 SSE 等共享辅助逻辑 |
| `api/dependencies.py` | 检测器、聊天客户端、RAG 实例与并发闸门的资源管理；保留原有公共导入路径 |
| `api/service_pipeline.py` | 请求参数转状态图输入、同步 / 流式执行和结果组装 |
| `api/request_validation.py` / `api/service_types.py` | 防御请求校验与流水线结果数据类型 |
| `services/llm_protocol.py` | OpenAI 兼容请求 / 响应模型及 `response_format` 的 JSON 指令和校验辅助逻辑 |

后台多智能体的协调、专家、工具和运行时模块详见[多智能体实现约定](MULTI_AGENT.md)。

## 快速开始

环境要求：Python 3.10+（建议 conda）；Docker Compose（用于启动 PostgreSQL 与 Milvus）；
只在开发前端时需要 Node.js 20+；本地跑模型需要 NVIDIA GPU。
默认连接独立业务库 `postgresql://chuliu:123456@127.0.0.1:5432/injection_guard`。
应用启动时会先检查该数据库，不存在则自动创建，再建立业务连接并建表。

```bash
# 1) 安装依赖
pip install -e ".[dev]"

# 2) 准备配置
cp .env.example .env
cp configs/deploy.env.example configs/deploy.env

# 3) 启动 PostgreSQL 与 Milvus（含 etcd、MinIO）
docker compose up -d

# 4) 启动应用与本地模型服务
injection-guard-deploy            # 等价于 scripts/serve_all.sh
injection-guard-deploy --dry-run  # 只打印将要执行的命令，不真正启动
```

Compose 默认使用开发凭据；部署前可在 `.env` 或 shell 环境中设置 `POSTGRES_USER`、
`POSTGRES_PASSWORD`、`POSTGRES_DB` 与 `MINIO_ROOT_USER`、`MINIO_ROOT_PASSWORD`。
如修改 PostgreSQL 用户、密码或数据库名，请同步更新 `.env` 中的 `DATABASE_URL`。
按需修改端口与模型路径；**生产环境务必设置强数据库/对象存储口令与 `JWT_SECRET_KEY`**
（`openssl rand -hex 32`），并避免将数据库或 Milvus 端口暴露到不可信网络。

启动后打开 `http://localhost:8099`，注册账号即可使用；交互式接口文档见 `http://localhost:8099/docs`。

### 默认端口

| 服务 | 端口 |
|------|------|
| 防御 API + 网页前端 | 8099 |
| 输入检测 LLM | 8094 |
| 输出检测 LLM | 8095 |
| Embedding 服务（RAG） | 8096 |
| PostgreSQL | 5432 |
| Milvus 向量数据库 | 19530 |
| 聊天 LLM | 8097 |

### 分开启动 / 只用云端模型

```bash
scripts/serve_input.sh   # 输入检测 LLM
scripts/serve_output.sh  # 输出检测 LLM
scripts/serve_embed.sh   # 向量检索
scripts/serve_chat.sh    # 聊天 LLM
GPU_IDS=0,1 scripts/serve_embed.sh   # 临时指定 GPU
```

RAG 的向量与文本存放在 Milvus；启动防御 API 前需先启动 Milvus Standalone（监听 19530），
再启动 Embedding 服务 8096。地址可通过 `.env` 的 `MILVUS_URI` 覆盖。
若应用运行在远程服务器、Milvus 在本地开发机，请把 `MILVUS_URI` 改成开发机的可达地址
（例如 `http://192.168.1.10:19530`），不要使用服务器自身的 `localhost`。

不想在本地跑大模型时，在 `.env` 里填好聊天服务的地址与密钥即可，无需启动 8097。

### 前端开发（可选）

```bash
cd frontend
npm install
npm run dev     # http://127.0.0.1:5173，需要后端已启动
npm run build   # 产物 frontend/dist，由后端在 8099 直接托管
```

## 模型

**模型权重不随仓库分发**，下载后放到下表中的目录即可：

| 用途 | 目录 | 来源 |
|------|------|------|
| 输入检测 LLM | `models/LLM/Qwen_prompt_injection` | [xiangxinai/Xiangxin-Guardrails-Text](https://huggingface.co/xiangxinai/Xiangxin-Guardrails-Text) |
| 输出检测 LLM | `models/LLM/Qwen3-8b` | [Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) |
| 输入检测（BERT 分类器） | `models/BERT/mdeberta-prompt-injection-detector` | [chitsii/mdeberta-v2-base-prompt-injections](https://huggingface.co/chitsii/mdeberta-v2-base-prompt-injections) |
| 输入检测（BERT 分类器） | `models/BERT/protectai_deberta-v3-base-prompt-injection-v2` | [protectai/deberta-v3-base-prompt-injection-v2](https://huggingface.co/protectai/deberta-v3-base-prompt-injection-v2) |

```bash
huggingface-cli download xiangxinai/Xiangxin-Guardrails-Text --local-dir models/LLM/Qwen_prompt_injection
huggingface-cli download Qwen/Qwen3-8B --local-dir models/LLM/Qwen3-8b
huggingface-cli download chitsii/mdeberta-v2-base-prompt-injections --local-dir models/BERT/mdeberta-prompt-injection-detector
huggingface-cli download protectai/deberta-v3-base-prompt-injection-v2 --local-dir models/BERT/protectai_deberta-v3-base-prompt-injection-v2
```

国内网络可加 `HF_ENDPOINT=https://hf-mirror.com` 加速。`models/BERT/` 下另有本项目本地微调的
子模型（`fine_tuned_model`、`fine_tuned_model_base`），无公开下载地址。

**BERT 分类器默认不参与检测**（`ENABLE_BERT=false`）：此时输入检测只走 8094 的 LLM 复审；
设为 `true` 才会加载 `models/BERT/` 下的分类器做集成投票。加载发生在服务启动时（`WARMUP_ON_STARTUP`），
单个模型加载失败只记 WARNING 并跳过。

## 异步专家研判

**输入命中后，主会话不等待专家分析。** 当前由输入检测命中触发后台研判；输入安全时继续原有的
RAG / 生成 / 输出检测流程，输出检测命中时仍按原有逻辑立即拦截，不额外提交本节的专家任务。

```mermaid
flowchart TD
    A[输入检测] -->|安全| B[可选 RAG → 聊天生成 → 输出检测]
    A -->|不安全| C[返回拦截结果，结束当前请求]
    A -. 命中后提交独立后台任务 .-> D[后台研判]
    D --> J[协调智能体：制定调查任务]
    J --> E[指令边界智能体：自主调用调查工具]
    J --> F[行为风险智能体：自主查规则与检索案例]
    E --> K[协调智能体：核对报告与未答问题]
    F --> K
    K -->|定向补充调查，受轮数预算限制| J
    K -->|结束调查| G[汇总研判并落库]
    H[前端独立查询任务] --> I[更新检测记录面板]
    G --> I
```

### 三个智能体的分工与协作

| 智能体 | 核心问题 | 重点依据 | 专属输出字段 |
|------|----------|----------|--------------|
| 协调智能体（`coordinator`） | 还缺哪些证据，应该由谁继续调查？ | 实际专家报告、同伴提问、剩余轮数与执行预算 | `assignments`、`disagreements`、`unresolved` |
| 指令边界专家（`attack_analyst`） | 是否试图覆盖指令、伪造权限或劫持任务？ | 输入原文中的控制企图与被影响的信任边界；缺少任务或授权信息时说明不确定 | `mechanism`、`trust_boundary` |
| 行为风险专家（`policy_analyst`） | 请求的具体行为及预期输出是否违反安全规则？ | 服务端 `critique_requests_path` 指向的规则；检索案例仅作辅助，不能以相似度替代违规依据 | `requested_action`、`rule_ids`、`allowed_scope` |

协调者先分派任务，首轮两位专家通过动态 `Send` 并行执行；案例检索由行为风险专家按需调用，指令边界专家不等待检索。
专家可读取上一轮同伴报告并向同伴提问；协调者读取实际调查结果，决定结束或只分派需要补证的专家。
补充调查有轮数上限，未解决问题显式保留，不通过无限讨论达成一致。不同维度的结论不同也不自动视为矛盾。
专家独立审查输入，
不把主检测器的结论作为提示词依据。两者共享 `category`、`summary`、`evidence`、`recommendation`
和 `verdict` 字段；`verdict` 为 `risk` / `no_risk` / `uncertain`，只代表该专家的研判，
**不会修改主流程已经返回的 `is_safe=false` 或恢复被拦截的生成**。

每位智能体直接使用 LangChain `create_agent`、原生工具调用和 `ToolStrategy(PydanticSchema)`。
框架负责模型—工具—观察循环、参数解析和结构化错误反馈，最终读取 `structured_response`。
协调者提交 `CoordinationDecision`，两位专家分别提交 `BoundaryFinding` 与 `BehaviorFinding`；
业务前置条件作为 Pydantic 校验器接入，仍要求先读输入、查阅真实规则、核验引用。

模型与工具调用限额分别使用 `ModelCallLimitMiddleware`、`ToolCallLimitMiddleware`，跨轮只分配剩余预算；
暂时性网络错误由 `ModelRetryMiddleware` 重试，SDK 重试关闭。`model_calls` 统计完成的模型决策，
`model_attempts` 另行统计包括网络重试的请求尝试，结构化错误后的再次决策仍消耗预算。

后台要求模型服务支持原生 `tools`。当前本地文本推理服务不支持该协议，会明确拒绝工具请求；
应将聊天连接配置为支持该能力的服务。已删除文本 JSON 动作适配和补括号逻辑，不再用提示词模拟工具协议。
工具只开放业务白名单，证据和规则校验不能被模型绕过；任何研判结果都不改变原拦截判定。
架构分工、错误边界、部署限制与开发约定见 [多智能体实现](MULTI_AGENT.md)。

### 响应与查询接口

以下接口都需要 `Authorization: Bearer <access token>`。

| 接口 | 输入被拦截时的行为 |
|------|--------------------|
| `POST /api/prompt_defend` | 返回拦截结果，`input_detection.agent_analysis` 携带后台任务状态，不等待专家完成 |
| `POST /api/chat_stream` | 发送 `input_detection` 后发送 `done` 并结束 SSE；任务信息在 `input_detection.agent_analysis` 中 |
| `GET /api/review_tasks/{task_id}` | 查询当前用户的研判任务，返回 `agent_analysis` 对象本身；不存在或属于其他用户时返回 404 |

后台分析不会通过原聊天 SSE 追加 `agent_analysis` 事件，也不延后 `done`。界面收到不安全检测事件后
立即显示拦截文案；用户可继续发送下一条消息，专家进度和结果由独立查询更新检测记录面板。

成功提交后，初始研判对象的主要结构如下（任务 ID 仅为示例）：

```json
{
  "task_id": "3f50b5a0-dc38-49be-a80c-4b0630dcf610",
  "status": "pending",
  "mode": "multi_agent",
  "phase": "queued",
  "coordinator": {
    "status": "pending",
    "summary": "等待协调智能体制定调查任务。"
  },
  "activity": [],
  "messages": [],
  "summary": "输入已拦截，专家正在后台排队分析，可继续会话。",
  "retrieval_status": "pending",
  "attack_analyst": {
    "status": "pending",
    "category": "待分析",
    "summary": "专家将在后台独立分析。",
    "evidence": [],
    "recommendation": "仍按现有输入检测结果处理。"
  },
  "policy_analyst": {
    "status": "pending",
    "category": "待分析",
    "summary": "专家将在后台独立分析。",
    "evidence": [],
    "recommendation": "仍按现有输入检测结果处理。"
  }
}
```

拿到实际返回的 `task_id` 后，可独立查询：

```bash
curl -sS "http://127.0.0.1:8099/api/review_tasks/${TASK_ID}" \
  -H "Authorization: Bearer ${ACCESS_TOKEN}"
```

| `status` | 含义 |
|----------|------|
| `pending` | 已提交，等待后台 worker |
| `running` | 后台研判执行中 |
| `complete` | 两位专家完成，协调过程及已执行的检索未降级，无遗留问题；不表示输入安全 |
| `partial` | 有有效专家报告，但专家、协调、检索或补充调查不完整，或仍有未解决问题 |
| `unavailable` | 队列满、提交失败、分析失败或任务超时等，研判不可用；原拦截结论保留 |

`complete` / `partial` / `unavailable` 是终态，客户端应停止轮询。提交未成功时可能没有 `task_id`，
因此只在有任务 ID 且状态为 `pending` / `running` 时查询。`retrieval_status` 独立表示案例检索状态：
`pending` / `not_used` / `ready` / `empty` / `degraded`；`not_used` 表示智能体未调用案例检索。
各专家的执行状态为 `pending` / `running` / `complete` / `unavailable`。
执行时还返回 `phase`、`round`、`coordinator`、`activity`、`messages` 与 `execution`：分别记录阶段、调查轮次、
协调结果、实际工具活动、分派与问答、累计调用及预算。仅记录执行摘要，不展示或持久化模型思维链。

### 会话与任务持久化

会话、消息、检测记录与研判结果都以服务端 PostgreSQL 为权威，浏览器仅保存内存缓存。
研判任务存于 `security_review_tasks`，所有任务查询和结果回写均按登录用户隔离，API Key 等请求级
聊天配置不写入任务表或 LangGraph 检查点。

请求同时提供当前用户的 `session_id` 与 `assistant_message_id` 时，服务端将任务关联到该助手消息，
并在后台完成时更新对应检测记录；前端持有的旧 `pending` 快照不会覆盖服务端的完成结果。
未提供会话定位也可提交独立任务并凭 `task_id` 查询；提供的定位须完整且指向当前用户的助手消息。

重新加载会话时，前端会恢复尚未完成任务的查询。后台执行队列在防御 API 进程内，**不是可自动恢复的
持久任务队列**：进程退出后未完成任务不会自动续跑；过期任务在查询时转为 `unavailable`，
已完成的数据库结果仍可读取。任务超时用于状态收敛，不代表强制终止正在执行的线程。

## 配置

示例文件复制为**同名文件**后按需修改，真实配置不会进入版本库：

- `.env`：访问地址、连接信息、密钥。
- `configs/deploy.env`：本地部署的端口与模型路径。
- `configs/services.env`：各模型服务的检测参数。

常用的几个应用侧参数（写到 `.env` 或环境变量即可）：

| 变量 | 默认值 | 作用 |
|------|--------|------|
| `CHAT_HISTORY_MAX_TURNS` | 10 | 回灌的历史轮数（0 = 关闭多轮记忆） |
| `CHAT_HISTORY_MAX_TOKENS` | 2048 | 历史消息的 token 预算，超出按「保留最近消息」裁剪 |
| `CHAT_API_URL` / `CHAT_MODEL` / `CHAT_API_KEY` | 本地聊天服务 | 聊天模型默认连接信息；前端设置页可逐请求覆盖 |
| `CHAT_TEMPERATURE` / `CHAT_TOP_P` / `CHAT_MAX_TOKENS` | 0.7 / 0.9 / 1024 | 生成参数默认值；前端设置页运行时覆盖 |
| `CHAT_FREQUENCY_PENALTY` / `CHAT_PRESENCE_PENALTY` / `CHAT_SEED` | 0 / 0 / 空 | 惩罚项与随机种子默认值 |
| `MILVUS_URI` | `http://localhost:19530` | Milvus 服务地址 |
| `MILVUS_COLLECTION` | `injection_guard_rag` | 安全示例向量集合名 |
| `RAG_DIR` | `resources/rag` | 知识库目录，读取其中所有 JSON |
| `RAG_META_PATH` | `resources/rag_milvus.json` | 知识库目录指纹元数据（向量不落本地） |
| `RAG_MAX_DISTANCE` | 0 | 检索命中的最大距离（Milvus L2 距离，越小越相似；0 = 不过滤） |
| `DETECT_NODE_MAX_ATTEMPTS` | 2 | 检测节点最多尝试次数（1 = 不重试） |
| `OUTPUT_DETECT_INTERVAL_TOKENS` | 512 | 流式回复的增量检测间隔（0 = 关闭） |
| `REVIEW_MAX_WORKERS` | 2 | 单个防御 API 进程同时执行的后台研判任务数；每个任务包含协调者与两个专家 |
| `REVIEW_MAX_PENDING` | 16 | 额外等待的研判任务数；与 worker 数共同构成准入上限，满时立即返回研判不可用 |
| `REVIEW_TASK_TIMEOUT` | 300 秒 | 任务有效期，包含排队时间；过期任务在执行检查或查询时标记为不可用 |
| `REVIEW_MODEL_TIMEOUT` | 45 秒 | 每次智能体模型调用的请求超时，结合任务剩余有效期 |
| `REVIEW_MODEL_MAX_RETRIES` | 2 | 框架仅重试暂时性连接、限流和服务端故障；鉴权与参数错误不重试，SDK 重试关闭 |
| `REVIEW_AGENT_MAX_STEPS` | 8 | 每个智能体跨所有调查轮次的累计模型决策上限；工具调用也有独立有界限制 |
| `REVIEW_MAX_ROUNDS` | 2 | 调查轮次上限，包含首轮；协调者只能在此预算内安排补充调查 |
| `DATABASE_URL` | `postgresql://chuliu:123456@127.0.0.1:5432/injection_guard` | 必须包含显式数据库名；应用会自动建库，其他数据库 URL 会被拒绝 |

`REVIEW_*` 建议按 [配置示例](configs/services.env.example) 写入 `configs/services.env`；优先级为
环境变量 > `configs/services.env` > `.env` > 默认值。后台研判使用独立并发闸门，不占
`CHAT_MAX_CONCURRENCY` 名额，但与普通聊天共用所选下游模型服务的算力。调整配置后需重启防御 API。
首次运行包含此功能的版本时，应用会自动创建 `security_review_tasks` 表，无需另起专家服务。

## 测试

```bash
pytest                                  # 后端（需要可连接的 PostgreSQL）
cd frontend && npm test                 # 前端
ruff check src tests                    # lint（ruff format 格式化）
scripts/run_p1.sh                       # P1 非交互式验证（ruff + pytest + 评测自检）
injection-guard-eval --cases eval/golden_cases.jsonl  # 真实模型离线评测
```

测试会为每个用例创建独立的 PostgreSQL schema 并在结束后删除，不会污染业务表。
`scripts/run_p1.sh` 默认使用 `injection_guard` conda 环境，可用
`PYTHON_BIN=/path/to/python` 覆盖；所有检查执行完才汇总退出，不会中途等待输入。

异步研判的重点回归用例：

```bash
pytest tests/test_framework_agents.py tests/test_agent_pipeline.py tests/test_review_agents.py tests/test_review_team.py tests/test_review_tasks.py
cd frontend && npm test -- src/stores/session.spec.ts src/components/AgentTeamActivity.spec.ts
```

后端覆盖真实工具循环、工具错误修正、定向追问与回复、累计预算、主流程立即结束、后台专家并行、
队列满降级、任务超时、用户隔离和旧检测快照合并；前端覆盖协作轨迹展示、查询不阻塞会话落库、
重新加载后恢复查询、登出丢弃旧请求，以及保留已完成研判结果。单测使用脚本模型，不依赖 GPU 或真实模型。

## 常见问题

- **打开页面就跳到登录页 / 提示 401**：正常现象，先注册或登录。
- **首次启动很慢**：首次要加载模型权重，请耐心等待。
- **提示找不到模型**：确认权重已放到 `models/` 下，并检查 `configs/deploy.env` 中的路径。
- **只想先看看界面**：启动后端后直接访问 :8099，前端无需单独启动。
- **消息已拦截，专家仍在分析**：这是独立后台任务，当前请求已经结束，可继续聊天；进度在「检测记录」中更新。
- **专家显示暂不可用**：检查聊天模型和案例检索服务是否可用，以及 `REVIEW_*` 的容量与超时设置；这不影响原拦截判定。
