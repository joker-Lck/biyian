<template>
  <PanelCard title="历史记录" :tag="`${runs.length} 条`">
    <template #actions>
      <button class="btn ghost sm" @click="emit('refresh')">刷新</button>
    </template>
    <p v-if="!runs.length" class="empty">
      暂无历史记录。每次比对的分析记录与图片自动存档，可随时翻查。
    </p>
    <div v-for="r in runs" :key="r.run_id" class="run">
      <div class="time num">{{ r.created_at }}</div>
      <div class="meta" :title="r.questioned_name">检材 {{ r.questioned_name }}</div>
      <div class="meta" :title="r.samples_name">样本 {{ r.samples_name }}</div>
      <div class="row">
        <StatusPill :tone="ratingTone(r.rating)">{{ r.rating }}</StatusPill>
        <StatusPill
          v-for="t in reviewTags(r)"
          :key="t.label"
          :tone="reviewTone(t.label)"
        >{{ t.label }}<template v-if="t.n > 1"> ×{{ t.n }}</template></StatusPill>
        <StatusPill v-if="!r.reviewed" tone="amber">未复审</StatusPill>
        <button class="btn ghost sm" @click="emit('open', r.run_id)">查看</button>
      </div>
    </div>
  </PanelCard>
</template>

<script setup>
import PanelCard from '../../components/PanelCard.vue'
import StatusPill from '../../components/StatusPill.vue'
import { ratingTone, reviewTone } from '../../lib/format.js'

const REVIEW_ORDER = ['高度相似', '存疑', '字迹潦草', '不可识别']

defineProps({
  runs: { type: Array, default: () => [] },
})
const emit = defineEmits(['open', 'refresh'])

function reviewTags(r) {
  const counts = r.review_counts || {}
  return REVIEW_ORDER.concat(Object.keys(counts).filter((k) => !REVIEW_ORDER.includes(k)))
    .filter((k) => counts[k])
    .map((k) => ({ label: k, n: counts[k] }))
}
</script>

<style scoped>
.empty {
  font-size: var(--fs-sm);
  color: var(--text-soft);
}
.run {
  padding: var(--sp-3) 0;
  border-bottom: 1px solid var(--line);
}
.run:last-child {
  border-bottom: none;
}
.time {
  font-size: var(--fs-xs);
  color: var(--text-faint);
}
.meta {
  font-size: var(--fs-sm);
  color: var(--text);
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.row {
  display: flex;
  gap: var(--sp-2);
  align-items: center;
  flex-wrap: wrap;
  margin-top: var(--sp-2);
}
</style>
