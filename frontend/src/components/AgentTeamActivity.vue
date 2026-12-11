<script setup lang="ts">
import type { AgentAnalysis, AgentRole } from '@/types'

defineProps<{ analysis: AgentAnalysis }>()

const agentNames: Record<AgentRole, string> = {
  coordinator: '协调智能体',
  attack_analyst: '指令边界智能体',
  policy_analyst: '行为风险智能体',
}
const phaseNames = {
  queued: '等待调度',
  planning: '规划任务',
  investigating: '并行调查',
  coordinating: '审查报告',
  followup: '补充调查',
  completed: '调查结束',
}
const messageNames = { assignment: '分派', question: '提问', reply: '回复' }
const activityNames = { running: '执行中', complete: '已完成', error: '未完成' }
</script>

<template>
  <section v-if="analysis.mode === 'multi_agent'" class="agent-team">
    <div class="agent-team__phase">
      <strong>多智能体协作</strong>
      <el-tag size="small" effect="plain">
        {{ analysis.review_phase ? phaseNames[analysis.review_phase] : '等待调度' }}
        <template v-if="analysis.review_round"> · 第 {{ analysis.review_round }} 轮</template>
      </el-tag>
    </div>
    <el-card v-if="analysis.coordination_report" shadow="never">
      <template #header>协调智能体</template>
      <p>{{ analysis.coordination_report.coordination_summary }}</p>
      <p v-if="analysis.coordination_report.disagreements?.length">
        待核对差异：{{ analysis.coordination_report.disagreements.join('；') }}
      </p>
      <p v-if="analysis.coordination_report.unresolved?.length">
        未解决问题：{{ analysis.coordination_report.unresolved.join('；') }}
      </p>
    </el-card>
    <p v-if="analysis.execution_stats" class="agent-team__budget">
      模型决策次数：协调 {{ analysis.execution_stats.model_decision_counts.coordinator }} / 边界
      {{ analysis.execution_stats.model_decision_counts.attack_analyst }} / 行为
      {{ analysis.execution_stats.model_decision_counts.policy_analyst }} （每位上限
      {{ analysis.execution_stats.max_model_decisions_per_agent }} 次，最多
      {{ analysis.execution_stats.max_review_rounds }} 轮调查）
    </p>
    <el-collapse>
      <el-collapse-item
        v-if="analysis.handoff_messages?.length"
        title="任务分派与智能体通信"
        name="messages"
      >
        <ol class="agent-team__list">
          <li v-for="message in analysis.handoff_messages" :key="message.id">
            <strong>
              第 {{ message.review_round }} 轮 · {{ agentNames[message.from_agent] }} →
              {{ agentNames[message.to_agent] }} · {{ messageNames[message.kind] }}
            </strong>
            <p>{{ message.content }}</p>
          </li>
        </ol>
      </el-collapse-item>
      <el-collapse-item
        v-if="analysis.activity_events?.length"
        title="实际工具调用与执行记录"
        name="activity"
      >
        <ol class="agent-team__list">
          <li v-for="activity in analysis.activity_events" :key="activity.id">
            <strong>{{ agentNames[activity.agent] }} · {{ activity.name }}</strong>
            <span> · {{ activityNames[activity.activity_status] }}</span>
            <p>{{ activity.activity_description }}</p>
          </li>
        </ol>
      </el-collapse-item>
    </el-collapse>
  </section>
</template>

<style scoped>
.agent-team {
  margin-top: 12px;
}

.agent-team__phase {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 8px;
  margin-bottom: 10px;
}

.agent-team__budget {
  color: var(--el-text-color-secondary);
  font-size: 12px;
}

.agent-team__list {
  padding-left: 20px;
  overflow-wrap: anywhere;
}

.agent-team__list li {
  margin-bottom: 12px;
}

.agent-team__list p {
  margin: 4px 0;
}
</style>
