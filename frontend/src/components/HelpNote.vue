<template>
  <div class="note" :class="'tone-' + tone">
    <slot />
  </div>
</template>

<script setup>
defineProps({
  tone: {
    type: String,
    default: 'info',
    validator: (v) => ['info', 'warn', 'danger', 'plain'].includes(v),
  },
})
</script>

<style scoped>
.note {
  border: var(--bw) solid var(--line);
  border-left-width: 3px;
  border-radius: var(--radius-md);
  background: var(--surface-2);
  padding: var(--sp-3) var(--sp-4);
  font-size: var(--fs-sm);
  color: var(--text-soft);
  line-height: var(--lh-normal);
  margin: var(--sp-3) 0;
}
.note :deep(b), .note :deep(strong) {
  color: var(--text);
  font-weight: var(--fw-semibold);
}
.tone-info { border-left-color: var(--accent); }
.tone-warn { border-left-color: var(--amber); background: var(--amber-soft); }
.tone-warn :deep(b) { color: var(--amber); }
.tone-danger { border-left-color: var(--red); background: var(--red-soft); }
.tone-danger :deep(b) { color: var(--red); }
.tone-plain { border-left-color: var(--line-strong); }
</style>
