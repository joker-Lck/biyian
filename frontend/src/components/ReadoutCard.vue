<template>
  <div class="readout" :class="tone ? 'tone-' + tone : ''">
    <div class="label">{{ label }}</div>
    <div class="value" :class="{ mono: mono }">{{ value }}</div>
    <div v-if="caption" class="caption">{{ caption }}</div>
  </div>
</template>

<script setup>
defineProps({
  label: { type: String, default: '' },
  value: { type: [String, Number], default: '' },
  caption: { type: String, default: '' },
  tone: { type: String, default: '' },
  mono: { type: Boolean, default: true },
})
</script>

<style scoped>
.readout {
  flex: 1;
  min-width: 150px;
  padding: var(--sp-4) var(--sp-4) var(--sp-3);
  border: var(--bw) solid var(--line);
  border-left-width: 3px;
  border-radius: var(--radius-lg);
  background: var(--surface);
}
.tone-green { border-left-color: var(--green); }
.tone-amber { border-left-color: var(--amber); }
.tone-red { border-left-color: var(--red); }
.tone-blue { border-left-color: var(--accent); }
.label {
  font-size: var(--fs-xs);
  color: var(--text-faint);
  letter-spacing: 0.04em;
}
.value {
  margin-top: var(--sp-1);
  font-size: var(--fs-3xl);
  font-weight: var(--fw-semibold);
  line-height: var(--lh-tight);
  color: var(--text);
}
.value.mono {
  font-family: var(--font-mono);
  font-variant-numeric: tabular-nums;
}
.tone-green .value { color: var(--green); }
.tone-amber .value { color: var(--amber); }
.tone-red .value { color: var(--red); }
.caption {
  margin-top: var(--sp-1);
  font-size: var(--fs-xs);
  color: var(--text-soft);
}
</style>
