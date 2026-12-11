<template>
  <div
    class="tray"
    :class="{ over }"
    @click="input && input.click()"
    @dragover.prevent="over = true"
    @dragleave="over = false"
    @drop.prevent="onDrop"
  >
    <i class="mk tl" /><i class="mk tr" /><i class="mk bl" /><i class="mk br" />
    <div class="tray-title">{{ title }}</div>
    <div class="tray-hint">{{ hint }}</div>
    <input
      ref="input"
      type="file"
      :accept="accept"
      :multiple="multiple"
      hidden
      @change="onPick"
    />
  </div>
</template>

<script setup>
import { ref } from 'vue'

defineProps({
  title: { type: String, required: true },
  hint: { type: String, default: '' },
  accept: { type: String, default: 'image/*' },
  multiple: { type: Boolean, default: true },
})
const emit = defineEmits(['pick'])

const input = ref(null)
const over = ref(false)

function onPick(e) {
  emit('pick', [...(e.target.files || [])])
  e.target.value = ''
}
function onDrop(e) {
  over.value = false
  emit('pick', [...(e.dataTransfer.files || [])])
}
</script>

<style scoped>
.tray {
  position: relative;
  border: 1.5px dashed var(--line-strong);
  border-radius: var(--radius-md);
  background: var(--surface-inset);
  padding: var(--sp-5) var(--sp-3);
  text-align: center;
  cursor: pointer;
  transition: border-color var(--dur-fast) var(--ease),
    background var(--dur-fast) var(--ease);
}
.tray:hover,
.tray.over {
  border-color: var(--accent);
  background: var(--accent-soft);
}
.tray-title {
  font-size: var(--fs-md);
  color: var(--text-soft);
}
.tray-hint {
  margin-top: var(--sp-1);
  font-size: var(--fs-xs);
  color: var(--text-faint);
}
.mk {
  position: absolute;
  width: 10px;
  height: 10px;
  border-color: var(--accent);
  border-style: solid;
  border-width: 0;
  opacity: 0.85;
}
.mk.tl { top: -1px; left: -1px; border-top-width: 2px; border-left-width: 2px; }
.mk.tr { top: -1px; right: -1px; border-top-width: 2px; border-right-width: 2px; }
.mk.bl { bottom: -1px; left: -1px; border-bottom-width: 2px; border-left-width: 2px; }
.mk.br { bottom: -1px; right: -1px; border-bottom-width: 2px; border-right-width: 2px; }
</style>
