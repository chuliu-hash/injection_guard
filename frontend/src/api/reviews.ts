import type { AgentAnalysis } from '@/types'

import { getJson } from './http'

/** 后台研判独立于聊天 SSE，查询不影响当前会话的发送状态。 */
export function fetchReviewTask(taskId: string, signal?: AbortSignal): Promise<AgentAnalysis> {
  return getJson<AgentAnalysis>(`/api/review_tasks/${encodeURIComponent(taskId)}`, signal)
}
