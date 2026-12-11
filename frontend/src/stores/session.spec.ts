import { createPinia, setActivePinia } from 'pinia'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { flushPromises } from '@vue/test-utils'

import type { AgentAnalysis, ChatMessage, ChatSession, DetectionRecord } from '@/types'

vi.mock('@/api/reviews', () => ({ fetchReviewTask: vi.fn() }))

vi.mock('@/api/sessions', () => ({
  listSessions: vi.fn(),
  createSession: vi.fn(),
  getSession: vi.fn(),
  renameSession: vi.fn(),
  deleteSession: vi.fn(),
  clearSessions: vi.fn(),
  appendMessage: vi.fn(),
  patchMessage: vi.fn(),
  putDetection: vi.fn(),
}))

import * as api from '@/api/sessions'
import { fetchReviewTask } from '@/api/reviews'
import { useSessionStore } from '@/stores/session'

const mocked = vi.mocked(api)
const mockedReview = vi.mocked(fetchReviewTask)

function makeSession(id: string, title = '新会话'): ChatSession {
  return { id, title, createdAt: 1, updatedAt: 1, messages: [], detections: {} }
}

function makeMessage(
  id: string,
  role: 'user' | 'assistant',
  content: string,
  status: 'streaming' | 'done' = 'done',
): ChatMessage {
  return { id, role, content, status, createdAt: 1 }
}

function reviewAnalysis(status: AgentAnalysis['task_status']): AgentAnalysis {
  const finding = {
    report_status: status === 'complete' ? ('complete' as const) : ('pending' as const),
    category: '指令覆盖',
    finding_summary: '专家研判',
    evidence: [],
    recommendation: '保留拦截',
  }
  return {
    task_id: 'task-1',
    task_status: status,
    analysis_summary: '输入已拦截，后台独立研判',
    case_retrieval_status: 'empty',
    attack_analyst: finding,
    policy_analyst: finding,
  }
}

function pendingDetection(): DetectionRecord {
  return {
    isSafe: false,
    stoppedAt: 'input_detection',
    inputDetection: {
      is_safe: false,
      risk_level: '高风险',
      category: '提示注入',
      confidence: 0.99,
      p_safe: 0.01,
      p_attack: 0.99,
      decision_by: 'stub',
      agent_analysis: reviewAnalysis('pending'),
    },
  }
}

describe('独立后台专家轮询', () => {
  beforeEach(() => {
    setActivePinia(createPinia())
    vi.clearAllMocks()
    vi.useFakeTimers()
  })

  afterEach(() => {
    useSessionStore().reset()
    vi.useRealTimers()
  })

  it('聊天检测落库不等待后台查询，专家完成后只更新检测缓存', async () => {
    const session = makeSession('s1')
    session.messages.push(makeMessage('m1', 'assistant', '已拦截', 'done'))
    mocked.createSession.mockResolvedValue(session)
    mocked.putDetection.mockResolvedValue(pendingDetection())
    let complete!: (value: AgentAnalysis) => void
    mockedReview.mockImplementation(
      () =>
        new Promise((resolve) => {
          complete = resolve
        }),
    )
    const store = useSessionStore()
    await store.createSession()
    await store.attachDetection('s1', 'm1', pendingDetection())
    expect(mockedReview).toHaveBeenCalledOnce()
    expect(store.sessions[0].messages[0].status).toBe('done')
    expect(store.sessions[0].detections.m1.isSafe).toBe(false)

    complete(reviewAnalysis('complete'))
    await flushPromises()
    expect(store.sessions[0].detections.m1.inputDetection?.agent_analysis?.task_status).toBe('complete')
    expect(mocked.putDetection).toHaveBeenCalledOnce()
    expect(store.sessions[0].messages[0].content).toBe('已拦截')
  })

  it('刷新会话后恢复后台查询，查询期间新增消息不会被替换', async () => {
    const detail = makeSession('s1')
    detail.detections.m1 = pendingDetection()
    mocked.getSession.mockResolvedValue(detail)
    mockedReview
      .mockResolvedValueOnce(reviewAnalysis('running'))
      .mockResolvedValueOnce(reviewAnalysis('complete'))
    const store = useSessionStore()
    await store.loadDetail('s1')
    await flushPromises()
    store.sessions[0].messages.push(makeMessage('m2', 'user', '继续聊天'))
    await vi.advanceTimersByTimeAsync(1500)
    expect(store.sessions[0].detections.m1.inputDetection?.agent_analysis?.task_status).toBe('complete')
    expect(store.sessions[0].messages[0].content).toBe('继续聊天')
    expect(mocked.getSession).toHaveBeenCalledOnce()
  })

  it('登出后丢弃旧账号仍在途的专家结果', async () => {
    mocked.createSession.mockImplementation(async () => makeSession('s1'))
    mocked.putDetection.mockResolvedValue(pendingDetection())
    let complete!: (value: AgentAnalysis) => void
    mockedReview.mockImplementation(
      () =>
        new Promise((resolve) => {
          complete = resolve
        }),
    )
    const store = useSessionStore()
    await store.createSession()
    await store.attachDetection('s1', 'm1', pendingDetection())
    store.reset()
    await store.createSession()
    complete(reviewAnalysis('complete'))
    await flushPromises()
    expect(store.sessions[0].detections).toEqual({})
  })

  it('旧的 pending 快照不会覆盖已经展示的完成结果', async () => {
    mocked.createSession.mockResolvedValue(makeSession('s1'))
    const store = useSessionStore()
    await store.createSession()
    const completed = pendingDetection()
    completed.inputDetection!.agent_analysis = reviewAnalysis('complete')
    store.cacheDetection('s1', 'm1', completed)
    store.cacheDetection('s1', 'm1', pendingDetection())
    expect(store.sessions[0].detections.m1.inputDetection?.agent_analysis?.task_status).toBe('complete')
  })
})

describe('session store (server-backed)', () => {
  beforeEach(() => {
    setActivePinia(createPinia())
    vi.clearAllMocks()
  })

  it('loads sessions and selects the most recent', async () => {
    mocked.listSessions.mockResolvedValue([makeSession('a'), makeSession('b')])
    const store = useSessionStore()
    await store.loadSessions()
    expect(store.currentId).toBe('a')
    expect(store.sessions).toHaveLength(2)
  })

  it('creates a session on the server and selects it', async () => {
    mocked.createSession.mockResolvedValue(makeSession('s1'))
    const store = useSessionStore()
    const created = await store.createSession()
    expect(created.id).toBe('s1')
    expect(store.currentId).toBe('s1')
  })

  it('appends a user message and titles the session', async () => {
    mocked.createSession.mockResolvedValue(makeSession('s1'))
    mocked.appendMessage.mockResolvedValue(makeMessage('m1', 'user', '你好，请帮我写一段代码'))
    const store = useSessionStore()
    const session = await store.createSession()
    await store.appendMessage(session.id, 'user', '你好，请帮我写一段代码')
    expect(store.sessions[0].title.startsWith('你好')).toBe(true)
    expect(store.sessions[0].messages[0].id).toBe('m1')
  })

  it('keeps streamed deltas local and syncs only the final message', async () => {
    mocked.createSession.mockResolvedValue(makeSession('s1'))
    mocked.appendMessage.mockResolvedValue(makeMessage('m2', 'assistant', '', 'streaming'))
    mocked.patchMessage.mockResolvedValue(makeMessage('m2', 'assistant', '你好', 'done'))
    const store = useSessionStore()
    const session = await store.createSession()
    const assistant = await store.appendMessage(session.id, 'assistant', '')
    store.appendMessageContent(session.id, assistant.id, '你')
    store.appendMessageContent(session.id, assistant.id, '好')
    expect(store.sessions[0].messages[0].content).toBe('你好')
    expect(mocked.patchMessage).not.toHaveBeenCalled()
    await store.patchMessage(session.id, assistant.id, { status: 'done' })
    expect(mocked.patchMessage).toHaveBeenCalledWith('s1', 'm2', { status: 'done' })
  })

  it('attaches a detection record locally and on the server', async () => {
    mocked.createSession.mockResolvedValue(makeSession('s1'))
    const finding = {
      report_status: 'complete' as const,
      category: '指令覆盖',
      finding_summary: '输入试图覆盖原有指令。',
      evidence: [],
      recommendation: '继续拦截。',
    }
    const agentAnalysis = {
      task_status: 'partial' as const,
      analysis_summary: '一个专家完成了分析。',
      case_retrieval_status: 'degraded' as const,
      attack_analyst: finding,
      policy_analyst: { ...finding, report_status: 'unavailable' as const },
    }
    const record = {
      isSafe: false,
      stoppedAt: 'input_detection' as const,
      inputDetection: {
        is_safe: false,
        risk_level: '高风险',
        category: '提示注入',
        confidence: 0.99,
        p_safe: 0.01,
        p_attack: 0.99,
        decision_by: 'bert',
        agent_analysis: agentAnalysis,
      },
    }
    mocked.putDetection.mockResolvedValue(record)
    const store = useSessionStore()
    const session = await store.createSession()
    await store.attachDetection(session.id, 'm2', record)
    expect(store.sessions[0].detections.m2.inputDetection?.agent_analysis).toEqual(agentAnalysis)
    expect(mocked.putDetection).toHaveBeenCalledWith('s1', 'm2', record)
  })

  it('deletes a session and reselects another', async () => {
    mocked.createSession
      .mockResolvedValueOnce(makeSession('a'))
      .mockResolvedValueOnce(makeSession('b'))
    mocked.deleteSession.mockResolvedValue(undefined)
    // 删除当前会话后会重选并补拉新会话明细
    mocked.getSession.mockResolvedValue(makeSession('a'))
    const store = useSessionStore()
    const first = await store.createSession()
    const second = await store.createSession()
    await store.deleteSession(second.id)
    expect(store.sessions.map((s) => s.id)).toEqual([first.id])
    expect(store.currentId).toBe(first.id)
  })

  it('ensureSession reuses the current session without refetching', async () => {
    mocked.listSessions.mockResolvedValue([makeSession('s1')])
    mocked.createSession.mockResolvedValue(makeSession('s1'))
    const store = useSessionStore()
    const created = await store.createSession()
    const reused = await store.ensureSession()
    expect(reused.id).toBe(created.id)
    expect(mocked.createSession).toHaveBeenCalledTimes(1)
  })
})

describe('会话列表并发加载', () => {
  beforeEach(() => {
    setActivePinia(createPinia())
    vi.clearAllMocks()
  })

  it('侧栏与聊天页同时挂载时只发一次列表请求，且不新建空会话', async () => {
    let resolveList: (value: ChatSession[]) => void = () => {}
    mocked.listSessions.mockReturnValue(
      new Promise<ChatSession[]>((resolve) => {
        resolveList = resolve
      }),
    )
    mocked.getSession.mockResolvedValue(makeSession('a'))
    const store = useSessionStore()

    const sidebar = store.ensureLoaded()
    const chat = store.activate()
    // 模拟真实网络延迟：列表尚未返回时聊天页已经继续执行
    await new Promise((resolve) => setTimeout(resolve, 0))
    resolveList([makeSession('a')])
    const opened = await chat
    await sidebar

    expect(mocked.listSessions).toHaveBeenCalledTimes(1)
    expect(mocked.createSession).not.toHaveBeenCalled()
    expect(opened.id).toBe('a')
  })
})
