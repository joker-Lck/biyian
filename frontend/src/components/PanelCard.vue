<template>
  <section class="panel">
    <header v-if="title || $slots.actions" class="panel-head">
      <h3>
        <span v-if="step" class="step">{{ step }}</span>
        {{ title }}
        <span v-if="tag" class="tag tag-plain">{{ tag }}</span>
      </h3>
      <div v-if="$slots.actions" class="panel-actions">
        <slot name="actions" />
      </div>
    </header>
    <slot />
  </section>
</template>

<script setup>
defineProps({
  title: { type: String, default: '' },
  step: { type: String, default: '' },
  tag: { type: String, default: '' },
})
</script>

<style scoped>
.panel {
  background: var(--surface);
  border: var(--bw) solid var(--line);
  border-radius: var(--radius-lg);
  padding: var(--sp-5);
  margin: var(--sp-4) 0;
}
.panel-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: var(--sp-3);
  flex-wrap: wrap;
  margin-bottom: var(--sp-3);
}
.panel-head h3 {
  display: flex;
  align-items: center;
  gap: var(--sp-2);
  font-family: var(--font-serif);
  font-size: var(--fs-lg);
  font-weight: var(--fw-semibold);
}
.step {
  font-family: var(--font-mono);
  font-size: var(--fs-sm);
  color: var(--accent-text);
  background: var(--accent-soft);
  border-radius: var(--radius-sm);
  padding: 1px 7px;
}
.panel-actions {
  display: flex;
  gap: var(--sp-2);
  flex-wrap: wrap;
}
</style>
