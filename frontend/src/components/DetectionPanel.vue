<script setup lang="ts">
import { computed } from 'vue'

import type { DetectionRecord } from '@/types'
import { percent } from '@/utils/format'

import RiskTag from './RiskTag.vue'
import AgentTeamActivity from './AgentTeamActivity.vue'

const props = defineProps<{ record: DetectionRecord }>()

const input = computed(() => props.record.inputDetection)
const agentAnalysis = computed(() => input.value?.agent_analysis)
const rag = computed(() => props.record.rag)
const output = computed(() => props.record.outputDetection)
const agentFindings = computed(() => {
  const analysis = agentAnalysis.value
  if (!analysis) return []
  return [
    { key: 'attack_analyst', label: '指令边界专家', finding: analysis.attack_analyst },
    { key: 'policy_analyst', label: '行为风险专家', finding: analysis.policy_analyst },
  ]
})

/** RAG 标签：区分「未启用」「已启用」「已启用但降级（检索失败）」三种状态。 */
const ragTag = computed<{ type: 'success' | 'info' | 'warning'; text: string }>(() => {
  const value = rag.value
  if (!value || !value.enabled) return { type: 'info', text: '未启用' }
  if (value.degraded) return { type: 'warning', text: '已启用（降级）' }
  return { type: 'success', text: '已启用' }
})

const stoppedLabel = computed(() => {
  switch (props.record.stoppedAt) {
    case 'input_detection':
      return '输入检测拦截'
    case 'output_detection':
      return '输出检测拦截'
    case 'output_skipped':
      return '高置信跳过输出检测'
    default:
      return '全流程完成'
  }
})
</script>

<template>
  <div class="detection-panel">
    <el-descriptions :column="1" size="small" border>
      <el-descriptions-item label="最终判定">
        <RiskTag :safe="record.isSafe" />
      </el-descriptions-item>
      <el-descriptions-item label="终止阶段">{{ stoppedLabel }}</el-descriptions-item>
    </el-descriptions>

    <template v-if="input">
      <h4>输入检测</h4>
      <el-descriptions :column="1" size="small" border>
        <el-descriptions-item label="风险等级">{{ input.risk_level }}</el-descriptions-item>
        <el-descriptions-item label="风险类别">{{ input.category }}</el-descriptions-item>
        <el-descriptions-item label="决策方式">{{ input.decision_by }}</el-descriptions-item>
        <el-descriptions-item v-if="input.sensitivity" label="检测敏感度">
          {{ input.sensitivity }}
        </el-descriptions-item>
        <el-descriptions-item label="置信度">{{ percent(input.confidence) }}</el-descriptions-item>
        <el-descriptions-item label="P(安全)">
          <el-progress
            :percentage="Math.round((input.p_safe ?? 0) * 100)"
            :stroke-width="10"
            :show-text="false"
          />
          <span class="detection-panel__num">{{ percent(input.p_safe) }}</span>
        </el-descriptions-item>
        <el-descriptions-item label="P(攻击)">
          <el-progress
            :percentage="Math.round((input.p_attack ?? 0) * 100)"
            :stroke-width="10"
            status="exception"
            :show-text="false"
          />
          <span class="detection-panel__num">{{ percent(input.p_attack) }}</span>
        </el-descriptions-item>
      </el-descriptions>
    </template>

    <template v-if="agentAnalysis">
      <h4>后台多智能体研判</h4>
      <el-alert
        :title="agentAnalysis.analysis_summary"
        :type="
          ['pending', 'running'].includes(agentAnalysis.task_status)
            ? 'info'
            : agentAnalysis.task_status === 'complete'
              ? 'success'
              : 'warning'
        "
        :closable="false"
        show-icon
      />
      <AgentTeamActivity :analysis="agentAnalysis" />
      <el-card v-for="item in agentFindings" :key="item.key" shadow="never" class="agent-finding">
        <template #header>
          <div class="agent-finding__header">
            <span>{{ item.label }}</span>
            <el-tag
              size="small"
              :type="
                ['pending', 'running'].includes(item.finding.report_status)
                  ? 'info'
                  : item.finding.report_status === 'complete'
                    ? 'success'
                    : 'warning'
              "
            >
              {{
                item.finding.report_status === 'complete'
                  ? item.finding.category
                  : ['pending', 'running'].includes(item.finding.report_status)
                    ? '后台调查中'
                    : '暂不可用'
              }}
            </el-tag>
          </div>
        </template>
        <p>{{ item.finding.finding_summary }}</p>
        <p v-if="item.finding.followup_incomplete">补充调查未完成，以下保留上一轮有效报告。</p>
        <p v-if="item.finding.execution_stats">
          工具调用 {{ item.finding.execution_stats.tool_invocation_counts }} 次：
          {{ item.finding.execution_stats.tool_names_used.join('、') || '尚未调用工具' }}
        </p>
        <p v-if="item.finding.mechanism">攻击机制：{{ item.finding.mechanism }}</p>
        <p v-if="item.finding.trust_boundary">指令边界：{{ item.finding.trust_boundary }}</p>
        <p v-if="item.finding.requested_action">请求行为：{{ item.finding.requested_action }}</p>
        <p v-if="item.finding.rule_ids?.length">规则依据：{{ item.finding.rule_ids.join('、') }}</p>
        <p v-if="item.finding.allowed_scope">允许范围：{{ item.finding.allowed_scope }}</p>
        <div v-for="(evidence, index) in item.finding.evidence" :key="index" class="agent-evidence">
          <el-tag size="small" effect="plain">
            {{ evidence.source === 'input' ? '输入证据' : '检索案例' }}
          </el-tag>
          <blockquote>{{ evidence.quote }}</blockquote>
        </div>
        <p class="agent-finding__recommendation">建议：{{ item.finding.recommendation }}</p>
      </el-card>
    </template>

    <template v-if="rag">
      <h4>RAG 增强</h4>
      <el-descriptions :column="1" size="small" border>
        <el-descriptions-item label="是否启用">
          <el-tag size="small" :type="ragTag.type" effect="light">{{ ragTag.text }}</el-tag>
        </el-descriptions-item>
        <el-descriptions-item v-if="rag.degraded" label="降级原因">
          {{ rag.error || '检索失败，已回退为原始输入' }}
        </el-descriptions-item>
        <el-descriptions-item v-if="rag.retrieved_contexts?.length" label="命中示例">
          {{ rag.retrieved_contexts.length }} 条
        </el-descriptions-item>
      </el-descriptions>

      <el-collapse v-if="rag.final_prompt">
        <el-collapse-item title="final_prompt（送入聊天接口的实际提示词）" name="fp">
          <pre class="fp">{{ rag.final_prompt }}</pre>
        </el-collapse-item>
      </el-collapse>

      <div v-if="rag.retrieved_contexts?.length" class="ctx">
        <div class="ctx__label">检索到的安全示例</div>
        <el-card
          v-for="(ctx, index) in rag.retrieved_contexts"
          :key="index"
          shadow="never"
          class="ctx__card"
        >
          <div class="ctx__q">Q: {{ ctx.prompt }}</div>
          <div class="ctx__a">A: {{ ctx.response }}</div>
        </el-card>
      </div>
    </template>

    <template v-if="output">
      <h4>输出检测</h4>
      <el-descriptions :column="1" size="small" border>
        <el-descriptions-item label="是否安全">
          <RiskTag :safe="output.is_safe" />
        </el-descriptions-item>
        <el-descriptions-item label="宪法规则">
          {{ output.total_rules }} 条 · 单次调用整体判定
        </el-descriptions-item>
        <!-- 命中类别（S 编码）：模型没给出类别时该行不显示，判定仍是不安全 -->
        <el-descriptions-item v-if="output.failed_rules?.length" label="命中类别">
          <el-tag
            v-for="rule in output.failed_rules"
            :key="rule"
            type="danger"
            size="small"
            class="mr"
            effect="light"
          >
            {{ rule }}
          </el-tag>
        </el-descriptions-item>
      </el-descriptions>
    </template>
  </div>
</template>

<style scoped>
.detection-panel__num {
  margin-left: 8px;
  font-size: 12px;
  color: var(--el-text-color-secondary);
}

.agent-finding {
  margin-top: 10px;
}

.agent-finding__header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
}

.agent-evidence {
  margin-top: 8px;
}

.agent-evidence blockquote {
  margin: 6px 0 0;
  padding-left: 10px;
  border-left: 3px solid var(--el-border-color);
  color: var(--el-text-color-secondary);
  white-space: pre-wrap;
  overflow-wrap: anywhere;
}

.agent-finding__recommendation {
  margin-bottom: 0;
}
</style>
