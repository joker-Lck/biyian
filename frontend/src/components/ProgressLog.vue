<template>
  <div v-if="lines.length" class="log">
    <div v-for="(l, i) in lines" :key="i" class="line">· {{ l }}</div>
  </div>
</template>

<script setup>
defineProps({
  lines: { type: Array, default: () => [] },
})
</script>

<style scoped>
.log {
  background: var(--surface-2);
  border: var(--bw) solid var(--line);
  border-radius: var(--radius-md);
  padding: var(--sp-3);
  font-size: var(--fs-sm);
  color: var(--text-soft);
  max-height: 140px;
  overflow-y: auto;
}
.line {
  margin: 2px 0;
}
</style>
