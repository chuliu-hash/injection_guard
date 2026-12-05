# scripts/ —— 各服务启动脚本

每个服务一个脚本，便于**分终端单独起**（排查 / 只起重训所需的那一个）。
端口、模型路径、workers 等统一取自 `configs/deploy.env`（唯一来源），无需在此重复配置。

## 脚本一览

| 脚本 | 服务 | 默认端口 | 说明 |
|------|------|----------|------|
| `serve_all.sh` | 全部（一键） | — | 等价于 `injection-guard-deploy`；按 `DEPLOY_LOCAL_EMBED` / `DEPLOY_LOCAL_CHAT` 决定是否拉起 embed / chat |
| `serve_defense.sh` | 防御 API | 8099 | 按端口派生并注入 `APP_PORT` 与各 `*_API_URL` |
| `serve_input.sh` | 输入检测 LLM | 8094 | `--service input`（读 `INPUT_API_SERVER_*`） |
| `serve_output.sh` | 输出检测 LLM | 8095 | `--service output`（读 `OUTPUT_API_SERVER_*`） |
| `serve_chat.sh` | 普通聊天 LLM | 8097 | `--service chat`（读 `CHAT_API_SERVER_*`） |
| `serve_embed.sh` | Embedding | 8096 | RAG 增强所需 |
| `_common.sh` | — | — | 公共部分（**勿直接执行**）：定位仓库根、激活 conda、载入 `deploy.env` |
| `run_p1.sh` | P1 验证 | — | 非交互式执行 ruff / pytest / 评测自检；失败汇总后退出 |

RAG 使用 Milvus 存储向量与文本，默认地址 `http://localhost:19530`。启动防御 API 前需先运行
Milvus Standalone；`serve_embed.sh` 只负责 Embedding 模型服务（8096），不包含 Milvus。

## 用法

```bash
# 一键起全部（推荐）
scripts/serve_all.sh
scripts/serve_all.sh --dry-run                 # 只打印派生环境变量与命令
scripts/serve_all.sh --only input,output       # 只起指定服务

# 单独起某一个
scripts/serve_input.sh
scripts/serve_embed.sh

# 任何服务脚本都可用环境变量临时覆盖（优先级：环境变量 > configs/deploy.env > 默认值）
GPU_IDS=0,1 scripts/serve_input.sh             # 指定 GPU
INPUT_PORT=9001 scripts/serve_input.sh         # 改端口
HOST=0.0.0.0 scripts/serve_defense.sh          # 对外监听

# 额外参数透传（后写覆盖前写）
scripts/serve_input.sh --public                # 起 cloudflared 隧道
scripts/serve_defense.sh --help

# P1 自动验证（无交互；默认使用 injection_guard conda 环境）
scripts/run_p1.sh
PYTHON_BIN=/path/to/python scripts/run_p1.sh
RUN_FRONTEND=1 scripts/run_p1.sh
```

脚本会：

1. `cd` 到仓库根（`.env` 相对 CWD 读取，必须从仓库根运行）；
2. 激活 conda 环境 `injection_guard`（用 `CONDA_ENV=<名>` 覆盖，`CONDA_ENV=` 置空则跳过激活）；
3. 若存在 `configs/deploy.env` 则载入其端口 / 模型路径等（已设置的环境变量优先）。

## 与 `injection-guard-deploy` 的关系

`serve_all.sh` 就是 `injection-guard-deploy` 的包装。分终端手动起多个服务时，用上面的
单服务脚本即可；`serve_defense.sh` 派生 `*_API_URL` 的逻辑与 `cli/deploy.py` 保持一致。

## 后台专家研判

协调智能体、指令边界智能体与行为风险智能体由防御 API 在进程内调度，**无需单独的启动脚本或专家服务**。
输入命中后立即返回拦截结果，专家分析在独立后台执行，不延长聊天 SSE，也不阻止下一轮会话。

- 专家使用聊天模型连接配置（`CHAT_API_URL` / `CHAT_MODEL` / `CHAT_API_KEY`，支持请求级覆盖）；
  行为风险专家自主决定是否检索安全案例。后台检索与主流程的 `use_rag` 开关独立，检索失败时降级。
  后台经 LangChain 原生工具调用和 ToolStrategy 提交报告；模型服务须支持 tools，
  本仓库本地文本推理接口会明确拒绝此类请求，不能用提示词模拟能力。
- `REVIEW_MAX_WORKERS=2`、`REVIEW_MAX_PENDING=16`、`REVIEW_TASK_TIMEOUT=300`、
  `REVIEW_MODEL_TIMEOUT=45`、`REVIEW_MODEL_MAX_RETRIES=2`、`REVIEW_AGENT_MAX_STEPS=8`、`REVIEW_MAX_ROUNDS=2` 为默认值。
  每位智能体的模型调用预算跨轮累计，调查轮数包含首轮；可在现有 `configs/services.env` 或环境变量中调整，
  详见 [配置示例](../configs/services.env.example)。这些是防御 API 参数，不是模型推理 worker 参数。
- 更新代码后重启防御 API，启动建表流程会自动创建 `security_review_tasks`；若需更新网页，
  先执行 `npm --prefix frontend run build`。
- 已完成的结果存于 PostgreSQL；执行队列不跨进程重启恢复。未完成任务过期后，在查询时转为不可用，
  原拦截判定不变。接口及状态说明见[异步专家研判](../README.md#异步专家研判)。

## 相关

- `test_api.py` —— 防御 API 的手工联调脚本（需先起服务）。
- 配置说明见仓库根 `README.md` 的「配置」章节与 `configs/*.env.example`。
