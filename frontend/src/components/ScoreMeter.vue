<template>
  <div class="meter" :class="{ compact }">
    <div class="track">
      <div class="fill" :style="{ width: clamped + '%' }" />
    </div>
    <template v-if="!compact">
      <div class="zones">
        <div class="zone z-red" :style="{ width: (35 / 100) * 100 + '%' }" />
        <div class="zone z-amber" :style="{ width: (20 / 100) * 100 + '%' }" />
        <div class="zone z-amber-soft" :style="{ width: (10 / 100) * 100 + '%' }" />
        <div class="zone z-green" :style="{ width: (35 / 100) * 100 + '%' }" />
      </div>
      <div class="scale">
        <span
          v-for="t in ticks"
          :key="t.v"
          class="tick"
          :style="{ left: t.v + '%' }"
        >{{ t.v }}</span>
        <span
          v-for="z in zoneLabels"
          :key="z.label"
          class="zone-label"
          :style="{ left: z.center + '%' }"
        >{{ z.label }}</span>
      </div>
    </template>
  </div>
</template>

<script setup>
import { computed } from 'vue'

const props = defineProps({
  score: { type: Number, default: 0 },
  compact: { type: Boolean, default: false },
})

const clamped = computed(() => Math.max(0, Math.min(100, props.score)))
const ticks = [{ v: 35 }, { v: 55 }, { v: 65 }]
const zoneLabels = [
  { label: '差异明显', center: 17.5 },
  { label: '差异显著', center: 45 },
  { label: '稍有差异', center: 60 },
  { label: '基本符合', center: 82.5 },
]
</script>

<style scoped>
.meter {
  width: 100%;
}
.track {
  height: 12px;
  border-radius: var(--radius-pill);
  background: var(--surface-inset);
  overflow: hidden;
}
.fill {
  height: 100%;
  border-radius: var(--radius-pill);
  background: linear-gradient(90deg, var(--accent), var(--green));
  transition: width var(--dur-base) var(--ease);
}
.compact .track {
  height: 6px;
}
.zones {
  display: flex;
  height: 3px;
  margin-top: 3px;
}
.zone.z-red { background: var(--red); opacity: 0.55; }
.zone.z-amber { background: var(--amber); opacity: 0.55; }
.zone.z-amber-soft { background: var(--amber); opacity: 0.3; }
.zone.z-green { background: var(--green); opacity: 0.5; }
.scale {
  position: relative;
  height: 22px;
  margin-top: 2px;
}
.tick {
  position: absolute;
  top: 0;
  transform: translateX(-50%);
  font-family: var(--font-mono);
  font-size: 9px;
  color: var(--text-soft);
}
.tick::before {
  content: "";
  position: absolute;
  left: 50%;
  top: -5px;
  width: 1px;
  height: 4px;
  background: var(--line-strong);
}
.zone-label {
  position: absolute;
  top: 11px;
  transform: translateX(-50%);
  font-size: 9px;
  color: var(--text-faint);
  white-space: nowrap;
}
</style>
