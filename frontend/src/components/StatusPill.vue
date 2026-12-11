<template>
  <span class="tag" :class="'tone-' + tone">
    <slot />
  </span>
</template>

<script setup>
defineProps({
  tone: {
    type: String,
    default: 'blue',
    validator: (v) => ['blue', 'green', 'amber', 'red', 'plain'].includes(v),
  },
})
</script>
