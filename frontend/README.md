# InjectionGuard 前端 · LLM 安全护栏控制台

Vue 3 + Vite + TypeScript 的对话控制台，接入后端**安全护栏**（`POST /api/chat_stream`，SSE 流式）：

- 逐字流式输出；
- **输入检测 / RAG 增强 / 输出检测**结果可视化，但**不在聊天区自动内联显示**，
  统一在会话级 **「检测记录」抽屉** 中查看；
- RAG 开关、多会话历史（**服务端持久化**：`/api/sessions`，按用户隔离、多端同步）。
- **后台多智能体研判**：输入拦截立即结束本次聊天请求；协调者分派指令边界与行为风险智能体异步调查，
  进度和结果在「检测记录」抽屉更新，用户无需等待专家即可继续发送消息。

## 环境要求

- Node.js ≥ 18（本机 v20）、npm ≥ 9。
- 依赖镜像已在 `.npmrc` 中固定为 `https://registry.npmmirror.com`。

## 开发

```bash
cd frontend
npm install
npm run dev          # http://127.0.0.1:5173，/api 与 /health 代理到后端 127.0.0.1:8099
```

后端需先启动：`python -m injection_guard.cli.serve_defense`（见仓库根 README）。
首次访问会跳转登录页（`/login`）：可直接**注册**（后端 `ALLOW_REGISTRATION=false` 时需管理员建号）。

## 构建与部署

```bash
npm run build        # 类型检查 + 产出 frontend/dist
```

构建产物由**防御 API 直接托管**（`frontend_dist_dir`，默认 `frontend/dist`）：
启动后端后访问 `http://127.0.0.1:8099/` 即可。前后端同源，无需 CORS。

若前端与后端不同源部署，可设置 `VITE_API_BASE_URL`（构建期）并在后端配置 `CORS_ORIGINS`。

## 质量工具

```bash
npm run lint         # ESLint（flat config）
npm run type-check   # vue-tsc 严格类型检查
npm test             # Vitest（jsdom）
npm run format       # Prettier
```

## 目录结构

```
src/
├── api/          # http 封装 / POST-SSE 解析 / 认证与会话接口 / reviews.ts 后台研判查询
├── components/   # 会话列表、消息、输入框、检测记录抽屉等
├── layouts/      # 应用外壳
├── router/       # 路由（/login、/chat、/settings）+ 登录守卫
├── stores/       # Pinia：认证（内存 access token）、会话（服务端权威 + 内存缓存）、设置（localStorage）
├── types/        # 与后端 schemas / SSE 事件契约对应的类型
├── utils/        # Markdown 渲染（含 XSS 消毒）、格式化
└── views/        # LoginView / ChatView / SettingsView
```

## SSE 事件契约

`POST /api/chat_stream` 按分支推送事件；安全输入走完整流程，被拦截时提前结束：

| event | data |
| --- | --- |
| `input_detection` | `{is_safe, risk_level, category, confidence, p_safe, p_attack, decision_by, agent_analysis?}`；后台任务信息在 `agent_analysis` 中 |
| `rag` | `{enabled, final_prompt, retrieved_contexts:[{prompt,response}]}` |
| `delta` | `{content}`（多次） |
| `output_detection` | `{is_safe, failed_rules, total_rules}`（12 条规则单次判定；`failed_rules` = 命中类别编码如 `["S5"]`） |
| `done` | `{is_safe, stopped_at, model_response}` |
| `error` | `{error}`（`service_busy` 或异常文本） |

> 因端点为 POST，浏览器原生 `EventSource` 不适用，故使用 `fetch` + `ReadableStream` 手动解析 SSE
> （见 `src/api/sse.ts`）。

输入被拦截时，主流只发送 `input_detection → done`，不会等待专家，也不会通过原流追加专家完成事件。
`ChatView.vue` 收到不安全输入事件后立即显示拦截文案；聊天的 `sending` 状态随本次主请求结束而释放，
与专家任务状态独立。安全输入的 `rag` / `delta` / `output_detection` 分支保持原有行为。

## 后台研判查询

- `api/reviews.ts` 调用受保护的 `GET /api/review_tasks/{task_id}`，返回 `AgentAnalysis` 本身。
- `stores/session.ts` 只在 `task_id` 存在且状态为 `pending` / `running` 时启动独立查询；正常情况下
  每次返回后间隔约 1.5 秒继续查询，遇到 `complete` / `partial` / `unavailable` 停止。
- 当前单次查询跟踪最长约 330 秒，连续三次查询失败也会停止；网络恢复后可切换会话或刷新页面重新加载状态。
- `complete` 表示专家分析完成，**不表示原输入安全**；`DetectionRecord.isSafe` 和原拦截结果不由专家覆盖。
- 重新加载会话详情后恢复未完成任务的查询；轮询只合并相应消息的研判字段，不重载整段对话，
  不覆盖分析期间新增的消息。
- 登出 / 切换账号时取消查询并丢弃旧账号在途结果；删除会话时取消该会话的查询。
- `DetectionPanel.vue` 分别展示指令边界专家的攻击机制 / 信任边界，以及行为风险专家的请求行为 /
  规则编号 / 允许范围。执行状态与 `verdict`（`risk` / `no_risk` / `uncertain`）是不同字段。
- `AgentTeamActivity.vue` 展示协调者的总结、未解决问题、调查阶段与轮次，以及真实工具调用、
  任务分派和定向问答。`execution` 中的模型次数按智能体跨轮累计，不显示模型思维链。
  `model_calls` 表示完成决策，`model_attempts` 表示包含框架网络重试的请求尝试；两者不混用。
  历史记录没有 `mode=multi_agent` 时仅展示原有专家报告，不补造协作记录。

状态与响应结构详见[后端异步专家研判说明](../README.md#异步专家研判)。

## 会话持久化

会话 / 消息 / 检测记录保存在**服务端**（`/api/sessions`，见[会话与任务持久化](../README.md#会话与任务持久化)），
浏览器不再持有权威数据：切换会话时按需拉取详情，流式增量只改本地缓存、结束时统一落库。
`attachDetection` 使用服务端返回的权威记录；后台任务会自行落库，轮询结果只更新本地缓存，
不会再反向 PUT 专家结果，避免旧 `pending` 快照覆盖已完成的分析。不得新增 localStorage 保存业务记录。

## 登录鉴权

- 登录 / 注册后，**access token 只存内存**（`api/authToken.ts`），随 `Authorization` 头发送；
  **refresh token 在 httpOnly Cookie**（JS 不可读），刷新页面时由 `stores/auth.ts` 自动恢复会话。
- `api/http.ts` 收到 401 会触发一次自动刷新并重试原请求；失败则清空登录态。
- 路由守卫（`router/index.ts`）拦截未登录访问并跳 `/login?redirect=...`；
  `App.vue` 对公开路由不套应用外壳，避免未登录时发起受保护请求。
