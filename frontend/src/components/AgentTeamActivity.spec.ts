import { mount } from '@vue/test-utils'
import { describe, expect, it } from 'vitest'

import type { AgentAnalysis } from '@/types'
import AgentTeamActivity from './AgentTeamActivity.vue'

function analysis(): AgentAnalysis {
  const finding = {
    report_status: 'complete' as const,
    category: '待核查',
    finding_summary: '独立调查完成',
    evidence: [],
    recommendation: '保留拦截',
  }
  return {
    mode: 'multi_agent',
    task_status: 'running',
    review_phase: 'followup',
    review_round: 2,
    analysis_summary: '补充调查',
    case_retrieval_status: 'not_used',
    attack_analyst: finding,
    policy_analyst: finding,
    coordination_report: {
      report_status: 'complete',
      coordination_summary: '请行为风险智能体核对引用语境。',
      unresolved: ['缺少真实授权信息'],
    },
    handoff_messages: [
      {
        id: 'message-1',
        from_agent: 'attack_analyst',
        to_agent: 'policy_analyst',
        kind: 'question',
        content: '该行为是在引用还是请求执行？',
        review_round: 1,
      },
    ],
    activity_events: [
      {
        id: 1,
        agent: 'policy_analyst',
        kind: 'tool',
        name: 'lookup_policy',
        activity_status: 'complete',
        activity_description: '工具已执行并返回真实观察',
        review_round: 1,
      },
    ],
    execution_stats: {
      model_decision_counts: { coordinator: 4, attack_analyst: 3, policy_analyst: 5 },
      max_model_decisions_per_agent: 8,
      max_review_rounds: 2,
    },
  }
}

const slots = { template: '<div><slot name="header" /><slot /></div>' }
const global = {
  stubs: { 'el-tag': slots, 'el-card': slots, 'el-collapse': slots, 'el-collapse-item': slots },
}

describe('多智能体协作执行面板', () => {
  it('展示协调任务、定向通信、真实工具记录和预算，而不仅是两段结论', () => {
    const wrapper = mount(AgentTeamActivity, { props: { analysis: analysis() }, global })
    expect(wrapper.text()).toContain('协调智能体')
    expect(wrapper.text()).toContain('第 2 轮')
    expect(wrapper.text()).toContain('该行为是在引用还是请求执行？')
    expect(wrapper.text()).toContain('lookup_policy')
    expect(wrapper.text()).toContain('缺少真实授权信息')
    expect(wrapper.text()).toContain('每位上限 8 次')
  })

  it('历史双专家记录不伪造多智能体执行历史', () => {
    const legacy = analysis()
    delete legacy.mode
    const wrapper = mount(AgentTeamActivity, { props: { analysis: legacy }, global })
    expect(wrapper.text()).toBe('')
  })
})
