<template>
  <div class="shell">
    <nav class="rail">
      <div class="brand">
        <div class="wordmark">笔鉴</div>
        <div class="wordmark-tick" />
      </div>
      <button
        class="rail-item"
        :class="{ active: page === 'hand' }"
        @click="page = 'hand'"
      >
        <span class="rail-label">笔迹</span>
        <span class="rail-desc">笔迹比对</span>
      </button>
      <button
        class="rail-item"
        :class="{ active: page === 'esign' }"
        @click="page = 'esign'"
      >
        <span class="rail-label">签名</span>
        <span class="rail-desc">电子签名</span>
      </button>
    </nav>

    <div class="main-col">
      <main class="content">
        <HandPage v-if="page === 'hand'" :mode="mode" />
        <EsignPage v-else />
      </main>
      <footer class="foot">
        笔鉴——笔迹比对智能分析助手 · 开源算法组件 OpenCV / scikit-image / NumPy ·
        本分析不构成司法鉴定意见 · AI 生成内容已标注
      </footer>
    </div>
  </div>
</template>

<script setup>
import { ref } from 'vue'
import { health } from './api.js'
import HandPage from './features/hand/HandPage.vue'
import EsignPage from './features/esign/EsignPage.vue'

const page = ref('hand')
const mode = ref('mock')

health().then((j) => { mode.value = j.mode || 'api' }).catch(() => { mode.value = 'api' })
</script>

<style scoped>
.shell {
  display: grid;
  grid-template-columns: var(--rail-w) minmax(0, 1fr);
  min-height: 100vh;
}

.rail {
  position: sticky;
  top: 0;
  align-self: start;
  height: 100vh;
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: var(--sp-2);
  padding: var(--sp-4) 0;
  background: var(--bg-rail);
  border-right: var(--bw) solid var(--line);
}
.brand {
  margin-bottom: var(--sp-5);
  text-align: center;
}
.wordmark {
  font-family: var(--font-serif);
  font-size: var(--fs-lg);
  font-weight: var(--fw-semibold);
  letter-spacing: 0.14em;
  color: var(--text);
}
.wordmark-tick {
  width: 18px;
  height: 2px;
  margin: 6px auto 0;
  background: var(--accent);
  border-radius: 1px;
}
.rail-item {
  width: 60px;
  padding: var(--sp-2) 0;
  border: none;
  border-radius: var(--radius-md);
  background: transparent;
  color: var(--text-soft);
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 2px;
  transition: background var(--dur-fast) var(--ease), color var(--dur-fast) var(--ease);
}
.rail-item:hover {
  color: var(--text);
  background: var(--surface);
}
.rail-item.active {
  background: var(--surface);
  color: var(--accent-text);
  box-shadow: inset 3px 0 0 var(--accent);
}
.rail-label {
  font-size: var(--fs-md);
  font-weight: var(--fw-semibold);
}
.rail-desc {
  font-size: 10px;
  opacity: 0.8;
}

.main-col {
  display: flex;
  flex-direction: column;
  min-width: 0;
}
.content {
  flex: 1;
  width: 100%;
  max-width: var(--content-max);
  margin: 0 auto;
  padding: 0 var(--sp-5) var(--sp-6);
}
.foot {
  text-align: center;
  color: var(--text-faint);
  font-size: var(--fs-xs);
  padding: var(--sp-4) var(--sp-5);
  border-top: 1px solid var(--line);
}
</style>
