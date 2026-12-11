<template>
  <div v-if="items.length" class="thumbs">
    <div v-for="(it, i) in items" :key="i" class="thumb">
      <img :src="src(it)" :alt="it.filename" />
      <button class="del" type="button" aria-label="移除" @click="emit('remove', i)">×</button>
    </div>
    <div v-if="countLabel" class="count num">{{ countLabel }}</div>
  </div>
</template>

<script setup>
const props = defineProps({
  items: { type: Array, default: () => [] },
  countLabel: { type: String, default: '' },
})
const emit = defineEmits(['remove'])

function src(it) {
  return 'data:image/png;base64,' + it.data
}
</script>

<style scoped>
.thumbs {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: var(--sp-2);
  margin-top: var(--sp-3);
}
.thumb {
  position: relative;
  width: 84px;
  height: 84px;
  border-radius: var(--radius-md);
  border: var(--bw) solid var(--line);
  overflow: hidden;
  background: var(--surface-inset);
}
.thumb img {
  width: 100%;
  height: 100%;
  object-fit: cover;
}
.del {
  position: absolute;
  top: 4px;
  right: 4px;
  width: 20px;
  height: 20px;
  border: none;
  border-radius: 50%;
  background: rgba(0, 0, 0, 0.6);
  color: #fff;
  font-size: 12px;
  line-height: 1;
  cursor: pointer;
}
.del:hover {
  background: var(--red);
}
.count {
  font-size: var(--fs-xs);
  color: var(--text-faint);
}
</style>
