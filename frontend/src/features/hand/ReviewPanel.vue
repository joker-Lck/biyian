<template>
  <PanelCard
    step="04"
    title="人工复审"
    :tag="`AI 预判 ${aiPairCount} 对 · 待人工辨识 ${humanPairCount} 对` + (excludedCount ? ` · AI 筛除 ${excludedCount} 份` : '')"
  >
    <HelpNote tone="plain">
      草书等不可识别字体由 <b>AI 自动判定</b>；其余比对对按算法档位分类打包（每个比对对一个文件夹）。
      被筛查判为「无效」的样本不参与比对，原图与理由保留在复审包 04 目录。如认为筛除有误，勾选
      「建议纳入比对」并填写理由后重算，该样本恢复可用并更新评级。
    </HelpNote>

    <details v-if="excludedCount" class="block">
      <summary>AI 已筛除样本（{{ excludedCount }} 份，附理由）</summary>
      <div v-for="(q, qi) in result.questioned || []" :key="'ex' + qi">
        <div v-for="(e, i) in excludedOf(q)" :key="i" class="pair-row">
          <b>{{ q.label }} × {{ e.sample_label }}</b>
          <StatusPill :tone="ratingTone(e.band)">{{ e.score }} · {{ e.band }}</StatusPill>
          <div class="ex-body">
            <img v-if="thumbOf(e)" :src="thumbOf(e)" alt="样本原图" class="ex-thumb" />
            <div class="ex-main">
              <div v-for="(r, k) in e.reasons || []" :key="k" class="reason">· {{ r }}</div>
              <label class="check">
                <input
                  type="checkbox"
                  :checked="reviewOf(qi, e).verdict === '建议纳入比对'"
                  @change="toggleInclude(qi, e, $event)"
                />
                建议纳入比对（推翻 AI 筛除，重算后计入可用样本）
              </label>
              <input
                v-if="reviewOf(qi, e).verdict === '建议纳入比对'"
                class="input"
                placeholder="请填写纳入理由（必填，便于追溯）"
                :value="reviewOf(qi, e).reason"
                @input="updateReview(pairKeyOf(qi, e), { reason: $event.target.value })"
              />
            </div>
          </div>
        </div>
      </div>
    </details>

    <details v-if="aiPairCount" class="block">
      <summary>AI 已判不可识别（{{ aiPairCount }} 对，自动归类并附理由）</summary>
      <div v-for="(q, qi) in result.questioned || []" :key="'ai' + qi">
        <div v-for="(p, i) in aiPairsOf(q)" :key="i" class="pair-row">
          <b>{{ q.label }} × {{ p.sample_label }}</b>
          <span class="reason">{{ p.ai_review.reason }}</span>
        </div>
      </div>
    </details>

    <div class="actions">
      <button class="btn primary" @click="emit('download-package')">
        下载人工复审包（按档位分类）
      </button>
      <button class="btn" :disabled="!includeCount || includeBusy" @click="emit('reinclude')">
        {{ includeBusy ? '重算中…（约 1–2 分钟）' : `按复审结论重新纳入并重算（${includeCount} 对）` }}
      </button>
    </div>

    <div v-if="humanPairCount" class="fillback">
      <div class="fill-title">复审结果回填（人工辨识完成后录入存档）</div>
      <div v-for="(q, qi) in result.questioned || []" :key="'h' + qi">
        <div v-for="(p, i) in humanPairsOf(q)" :key="i" class="pair-row">
          <b>{{ q.label }} × {{ p.sample_label }}</b>
          <div class="verdicts">
            <label v-for="v in VERDICTS" :key="v" class="chip">
              <input
                type="radio"
                :name="'rv-' + pairKeyOf(qi, p)"
                :value="v"
                :checked="reviewOf(qi, p).verdict === v"
                @change="updateReview(pairKeyOf(qi, p), { verdict: v })"
              />
              <span>{{ v }}</span>
            </label>
          </div>
        </div>
      </div>
      <div class="actions">
        <button class="btn primary" :disabled="reviewBusy" @click="emit('save-review')">
          {{ reviewBusy ? '保存中…' : '保存回填结果' }}
        </button>
        <span class="msg">{{ msg }}</span>
      </div>
    </div>
  </PanelCard>
</template>

<script setup>
import { computed } from 'vue'
import PanelCard from '../../components/PanelCard.vue'
import HelpNote from '../../components/HelpNote.vue'
import StatusPill from '../../components/StatusPill.vue'
import { dataUrl, ratingTone } from '../../lib/format.js'

const VERDICTS = ['高度相似', '存疑', '字迹潦草']

const props = defineProps({
  result: { type: Object, required: true },
  reviews: { type: Object, required: true },
  sampleImages: { type: Array, default: () => [] },
  historySamples: { type: Array, default: () => [] },
  includeBusy: { type: Boolean, default: false },
  reviewBusy: { type: Boolean, default: false },
  msg: { type: String, default: '' },
})
const emit = defineEmits([
  'update-review', 'download-package', 'reinclude', 'save-review',
])

function pairKeyOf(qi, p) {
  return `q${qi}-s${p.sample_index}`
}
function reviewOf(qi, p) {
  return props.reviews[pairKeyOf(qi, p)] || { verdict: '', reason: '' }
}
function updateReview(key, patch) {
  emit('update-review', { key, patch })
}
function toggleInclude(qi, e, ev) {
  updateReview(pairKeyOf(qi, e), ev.target.checked
    ? { verdict: '建议纳入比对', reason: reviewOf(qi, e).reason || '' }
    : { verdict: '', reason: '' })
}

function excludedOf(q) {
  if (q.excluded) return q.excluded
  return (q.algo_rank || []).filter((r) => r.usable === false).map((r) => ({
    sample_index: r.sample_index,
    sample_label: r.sample_label,
    score: r.score,
    band: r.band,
    reasons: (r.screen || {}).reasons || [],
  }))
}
const aiPairsOf = (q) => (q.top_pairs || []).filter((p) => p.ai_review)
const humanPairsOf = (q) => (q.top_pairs || []).filter((p) => !p.ai_review)
const excludedCount = computed(() =>
  (props.result.questioned || []).reduce((n, q) => n + excludedOf(q).length, 0))
const humanPairCount = computed(() =>
  (props.result.questioned || []).reduce((n, q) => n + humanPairsOf(q).length, 0))
const aiPairCount = computed(() =>
  (props.result.questioned || []).reduce((n, q) => n + aiPairsOf(q).length, 0))
const includeCount = computed(() =>
  Object.values(props.reviews).filter((v) => v.verdict === '建议纳入比对').length)

function thumbOf(e) {
  const idx = e.sample_index
  const live = (props.sampleImages || [])[idx]
  const hist = (props.historySamples || [])[idx]
  return dataUrl((hist && hist.data) || (live && live.data))
}
</script>

<style scoped>
.block {
  margin: var(--sp-3) 0;
  font-size: var(--fs-sm);
}
.block summary {
  cursor: pointer;
  color: var(--text-soft);
  padding: var(--sp-2) 0;
}
.pair-row {
  padding: var(--sp-2) 0;
  border-bottom: 1px solid var(--line);
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: var(--sp-2);
  font-size: var(--fs-sm);
}
.pair-row b {
  font-weight: var(--fw-semibold);
}
.ex-body {
  display: flex;
  gap: var(--sp-3);
  width: 100%;
  margin-top: var(--sp-1);
}
.ex-thumb {
  width: 120px;
  height: 88px;
  object-fit: cover;
  border: var(--bw) solid var(--line);
  border-radius: var(--radius-sm);
}
.ex-main {
  flex: 1;
  min-width: 0;
}
.reason {
  font-size: var(--fs-xs);
  color: var(--text-soft);
}
.check {
  display: inline-flex;
  align-items: center;
  gap: var(--sp-2);
  margin-top: var(--sp-2);
  font-size: var(--fs-sm);
  color: var(--accent-text);
  cursor: pointer;
}
.actions {
  display: flex;
  gap: var(--sp-3);
  align-items: center;
  flex-wrap: wrap;
  margin: var(--sp-4) 0;
}
.fill-title {
  font-size: var(--fs-md);
  font-weight: var(--fw-semibold);
  margin-bottom: var(--sp-2);
}
.verdicts {
  display: flex;
  gap: var(--sp-2);
  flex-wrap: wrap;
}
.chip {
  cursor: pointer;
}
.chip input {
  display: none;
}
.chip span {
  display: inline-block;
  padding: 3px 12px;
  border-radius: var(--radius-pill);
  border: var(--bw) solid var(--line);
  font-size: var(--fs-sm);
  color: var(--text-soft);
  transition: all var(--dur-fast) var(--ease);
}
.chip input:checked + span {
  border-color: var(--accent);
  background: var(--accent-soft);
  color: var(--accent-text);
}
.msg {
  font-size: var(--fs-sm);
  color: var(--text-soft);
}
</style>
