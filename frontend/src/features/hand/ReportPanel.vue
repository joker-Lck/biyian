<template>
  <PanelCard title="完整比对分析报告">
    <template #actions>
      <button class="btn primary" @click="emit('export')">导出 Word 报告</button>
    </template>
    <div class="md-body" v-html="renderMd(report)" />
  </PanelCard>
</template>

<script setup>
import PanelCard from '../../components/PanelCard.vue'
import { renderMd } from '../../lib/format.js'

defineProps({
  report: { type: String, default: '' },
})
const emit = defineEmits(['export'])
</script>
