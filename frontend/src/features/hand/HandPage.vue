<template>
  <div>
    <header class="page-head">
      <div>
        <h2>手写笔迹比对</h2>
        <p class="sub">全量交叉量化 · 逐特征解读 · 九章报告可导出</p>
      </div>
      <div class="head-tools">
        <StatusPill :tone="mode === 'mock' ? 'amber' : 'green'">
          {{ mode === 'mock' ? '离线演示模式' : '视觉模型已接入' }}
        </StatusPill>
        <StatusPill tone="plain">检材 1–5 · 样本 1–500</StatusPill>
      </div>
    </header>

    <ol class="stepper">
      <li
        v-for="(s, i) in steps"
        :key="s"
        :class="[stepClass(i), { jumpable: stepJumpable(i) }]"
        @click="stepJumpable(i) && gotoStep(i)"
      >
        <i class="dot" />{{ s }}
      </li>
    </ol>

    <HelpNote tone="warn">
      <b>法律边界：</b>本工具输出为特征比对分析参考，<b>不构成司法鉴定意见</b>，不评价证据证明力。
      正式鉴定须委托依法登记的司法鉴定机构。分析记录与图片自动存档于本机，可后期翻查。
    </HelpNote>

    <div class="layout">
      <main>
        <!-- ========== 视图 1：上传材料 ========== -->
        <template v-if="view === 'upload'">
          <HelpNote v-if="result" tone="info">
            当前已有一份分析结果。
            <button class="btn sm" @click="view = 'analysis'">返回查看结果</button>
          </HelpNote>
          <PanelCard step="01" title="上传材料">
            <div class="grid2">
              <div>
                <div class="field"><label>检材（有争议的笔迹/签名）</label></div>
                <DropTray
                  title="点击或拖入检材图片"
                  hint="jpg/png/bmp/webp · 最多 5 张"
                  @pick="(fs) => addFiles(fs, 'q')"
                />
                <ThumbGrid :items="questioned" @remove="(i) => questioned.splice(i, 1)" />
              </div>
              <div>
                <div class="field"><label>样本（声称书写人的已知笔迹）</label></div>
                <DropTray
                  title="点击或拖入样本图片"
                  hint="建议同期、同工具、自然书写 · 最多 500 张"
                  @pick="(fs) => addFiles(fs, 's')"
                />
                <ThumbGrid
                  :items="samples"
                  :count-label="samples.length ? `已选样本 ${samples.length} 张` : ''"
                  @remove="(i) => samples.splice(i, 1)"
                />
              </div>
            </div>
            <div class="field">
              <label>场景说明（选填）</label>
              <input
                v-model="scenario"
                class="input"
                placeholder="如：借条签名争议 / 遗嘱笔迹争议 —— 有助于报告生成更贴合场景的建议"
              />
            </div>
            <div class="actions">
              <button class="btn primary" :disabled="!canRun || busy" @click="runCompare">
                <span v-if="busy" class="spinner" />
                {{ busy ? '分析中…（约 2–5 分钟，请勿关闭页面）' : '开始比对分析' }}
              </button>
              <button class="btn" :disabled="busy" @click="loadDemo">一键体验（演示样例）</button>
            </div>
            <ProgressLog :lines="logs" />
          </PanelCard>
        </template>

        <!-- ========== 视图 3：特征分析（结论先行） ========== -->
        <template v-else-if="view === 'analysis' && result">
          <PanelCard step="03" title="比对结论" tag="结论先行">
            <HelpNote v-if="result.llm_mode === 'mock'" tone="warn">
              <b>离线演示模式：</b>未接入真实视觉模型，下方文字分析为固定演示文本，
              不代表真实分析结论；仅算法量化刻度尺为真实计算结果。
            </HelpNote>
            <HelpNote v-if="result.legacy" tone="warn">
              <b>历史记录：</b>该分析生成于评级门控上线之前，原「特征符合度评级」口径已停用，
              下方评级仅作翻查参考。
            </HelpNote>
            <HelpNote v-if="gateOf(result)" tone="danger">
              <b>未出具特征符合度评级：</b>本次无可用样本（全部经书写状态筛查剔除）。
              可在「人工复审」中复核筛除结论并重新纳入，或补充样本后重新分析。
            </HelpNote>

            <div class="readout-row">
              <ReadoutCard
                :label="gateOf(result) ? '评级状态' : '综合评级'"
                :value="gateOf(result) ? '不予评级' : result.rating"
                :caption="gateOf(result)
                  ? '无可用样本，不出具评级'
                  : (result.questioned || []).length > 1 ? '综合评级' : '算法相似度参考档位'"
                :tone="gateOf(result) ? '' : ratingTone(result.rating)"
                :mono="false"
              />
              <ReadoutCard
                :label="gateOf(result) ? '参考相似度（仅本批排序用）' : '分析置信度'"
                :value="gateOf(result) ? gateOf(result).reference_score : result.confidence"
                :caption="sampleCaveat(result) || (result.questioned || []).length + ' 份检材'"
                :mono="!gateOf(result)"
              />
            </div>
            <p class="suggestion">{{ result.suggestion }}</p>
          </PanelCard>

          <!-- 每份检材：一次只展开一对 Top 组合 -->
          <PanelCard
            v-for="(q, qi) in result.questioned || []"
            :key="qi"
            :title="`检材 ${q.label}`"
            :tag="gateOf(result) ? '未出具评级' : `${q.rating} · ${q.confidence}`"
          >
            <div class="q-head">
              <StatusPill tone="plain">样本 {{ (q.algo_rank || []).length }} 张</StatusPill>
              <StatusPill v-if="invalidCount(q)" tone="red">
                筛查无效 {{ invalidCount(q) }} 张（已剔除）
              </StatusPill>
              <StatusPill v-if="agreeText(q)" tone="plain">{{ agreeText(q) }}</StatusPill>
            </div>
            <p class="suggestion">{{ q.suggestion }}</p>

            <details class="fold">
              <summary>书写状态与环境提示（推测性，详见报告对应章节）</summary>
              <div v-if="q.extras" class="extras">
                <div class="ex-line">
                  <b>书写状态判定：</b>{{ ((q.extras.state || {}).judgment || {}).verdict || '—' }}
                </div>
                <div v-if="((q.extras.state || {}).judgment || {}).basis" class="ex-note">
                  判定依据：{{ q.extras.state.judgment.basis }}
                </div>
                <div class="ex-line">
                  <b>书写状态提示：</b>{{ (q.extras.state || {}).summary }}
                </div>
                <div class="ex-line">
                  <b>书写环境提示：</b>{{ (q.extras.environment || {}).summary }}
                </div>
              </div>
              <div v-else class="ex-note">本次无书写状态与环境提示。</div>
            </details>

            <div class="pair-tabs">
              <button
                v-for="(p, i) in q.top_pairs || []"
                :key="i"
                class="pair-tab"
                :class="{ on: (openPair[qi] ?? 0) === i }"
                @click="openPair = { ...openPair, [qi]: i }"
              >
                <span class="num">Top{{ i + 1 }}</span>
                <span class="pair-tab-score num">{{ p.algo && p.algo.score }}</span>
              </button>
            </div>

            <div
              v-for="(p, i) in q.top_pairs || []"
              :key="'p' + i"
              v-show="(openPair[qi] ?? 0) === i"
              class="pair"
            >
              <div class="pair-head">
                <b>{{ p.sample_label }}</b>
                <StatusPill :tone="ratingTone(p.band)">
                  <span class="num">{{ p.algo && p.algo.score }}</span> · {{ p.band || '—' }}
                </StatusPill>
                <StatusPill tone="plain">参考评级 {{ p.algo_rating || '—' }}</StatusPill>
                <StatusPill
                  v-if="!gateOf(result) && p.rating && p.rating !== '无法判断'"
                  tone="plain"
                >模型描述 {{ p.rating }}</StatusPill>
              </div>
              <div v-if="p.legibility_note" class="ex-note">
                可辨性说明：{{ p.legibility_note }}
              </div>
              <ScoreMeter v-if="p.algo" :score="p.algo.score" />

              <details class="fold">
                <summary>分项明细（{{ compCount(p) }} 项）</summary>
                <div v-if="p.algo && p.algo.components" class="comps">
                  <div v-for="(c, name) in p.algo.components" :key="name" class="comp">
                    <span class="comp-name">{{ compLabel(name, c) }}</span>
                    <ScoreMeter :score="Math.round(c.similarity * 100)" compact />
                    <span class="comp-val num">{{ Math.round(c.similarity * 100) }}</span>
                  </div>
                </div>
              </details>
            </div>

            <!-- 其余组合收成摘要行 -->
            <div
              v-for="(p, i) in q.top_pairs || []"
              :key="'s' + i"
              v-show="(openPair[qi] ?? 0) !== i"
              class="pair-summary"
              @click="openPair = { ...openPair, [qi]: i }"
            >
              <span class="num">Top{{ i + 1 }}</span>
              <span class="ps-name">{{ p.sample_label }}</span>
              <StatusPill :tone="ratingTone(p.band)">
                <span class="num">{{ p.algo && p.algo.score }}</span> · {{ p.band || '—' }}
              </StatusPill>
              <ScoreMeter :score="(p.algo && p.algo.score) || 0" compact />
            </div>

            <details class="fold">
              <summary>
                算法相似度排序（前 20 / 共 {{ (q.algo_rank || []).length }} 对）
              </summary>
              <div
                v-for="(r, i) in (q.algo_rank || []).slice(0, 20)"
                :key="i"
                class="rank-row"
                :class="{ dim: r.usable === false }"
              >
                <span class="rank-name num">#{{ i + 1 }} {{ r.sample_label }}</span>
                <StatusPill v-if="r.usable === false" tone="red">无效</StatusPill>
                <StatusPill v-else-if="(r.screen || {}).verdict === '参考价值降低'" tone="amber">
                  参考价值降低
                </StatusPill>
                <ScoreMeter :score="r.score" compact />
                <span class="comp-val num">{{ r.score }}</span>
              </div>
              <div
                v-for="(r, i) in (q.algo_rank || []).filter((x) => x.usable === false)"
                :key="'sr' + i"
                class="ex-note"
              >
                无效：{{ r.sample_label }} — {{ ((r.screen || {}).reasons || []).join('；') }}
              </div>
            </details>
          </PanelCard>
        </template>

        <!-- ========== 视图 4：人工复审 ========== -->
        <template v-else-if="view === 'review' && result">
          <HelpNote v-if="!result.run_id" tone="danger">
            当前结果未归档，无法保存复审或重算。请重新运行一次比对以生成归档。
          </HelpNote>
          <ReviewPanel
            v-else
            :result="result"
            :reviews="reviews"
            :sample-images="samples"
            :history-samples="(result.images && result.images.samples) || []"
            :include-busy="includeBusy"
            :review-busy="reviewBusy"
            :msg="reviewMsg"
            @update-review="applyReviewPatch"
            @download-package="downloadPackage"
            @reinclude="doReinclude"
            @save-review="submitReview"
          />
        </template>

        <!-- ========== 视图 5：分析报告 ========== -->
        <template v-else-if="view === 'report' && result">
          <ReportPanel :report="result.report" @export="doExport" />
        </template>
      </main>

      <aside class="sidebar">
        <HistoryList :runs="runs" @open="openRun" @refresh="loadRuns" />
      </aside>
    </div>
  </div>
</template>

<script setup>
import { computed, ref } from 'vue'
import {
  compare, exportDocx, fileToDataURL, listRuns, loadRun, loadSamples,
  reinclude, reviewPackage, reviewSave,
} from '../../api.js'
import PanelCard from '../../components/PanelCard.vue'
import StatusPill from '../../components/StatusPill.vue'
import HelpNote from '../../components/HelpNote.vue'
import DropTray from '../../components/DropTray.vue'
import ThumbGrid from '../../components/ThumbGrid.vue'
import ProgressLog from '../../components/ProgressLog.vue'
import ScoreMeter from '../../components/ScoreMeter.vue'
import ReadoutCard from '../../components/ReadoutCard.vue'
import { ratingTone } from '../../lib/format.js'
import ReviewPanel from './ReviewPanel.vue'
import ReportPanel from './ReportPanel.vue'
import HistoryList from './HistoryList.vue'

const props = defineProps({
  mode: { type: String, default: 'mock' },
})

const steps = ['上传材料', '量化比对', '特征分析', '人工复审', '分析报告']
const view = ref('upload')
const openPair = ref({})
const questioned = ref([])
const samples = ref([])
const scenario = ref('')
const busy = ref(false)
const logs = ref([])
const result = ref(null)
const runs = ref([])
const reviews = ref({})
const reviewMsg = ref('')
const reviewBusy = ref(false)
const includeBusy = ref(false)

const MAX_QUES = 5
const MAX_SAMPLES = 500

const canRun = computed(() => questioned.value.length > 0 && samples.value.length > 0)

/* ---- 步骤条状态与视图切换 ---- */
const currentStep = computed(() => {
  if (busy.value) return 2
  if (!result.value) return 1
  return { upload: 1, analysis: 3, review: 4, report: 5 }[view.value] || 3
})
function stepClass(i) {
  return {
    active: i + 1 === currentStep.value,
    done: i + 1 < currentStep.value,
  }
}
function stepJumpable(i) {
  const n = i + 1
  if (n === 1) return true
  return !!result.value && (n === 3 || n === 4 || n === 5)
}
function gotoStep(i) {
  const n = i + 1
  if (n === 1) view.value = 'upload'
  else if (n === 3) view.value = 'analysis'
  else if (n === 4) view.value = 'review'
  else if (n === 5) view.value = 'report'
  window.scrollTo({ top: 0, behavior: 'smooth' })
}

function log(s) { logs.value.push(s) }

async function addFiles(list, target) {
  for (const f of list) {
    if (!f.type.startsWith('image/')) continue
    const item = await fileToDataURL(f)
    if (target === 'q') {
      if (questioned.value.length < MAX_QUES) questioned.value.push(item)
    } else if (samples.value.length < MAX_SAMPLES) {
      samples.value.push(item)
    }
  }
}

async function runCompare() {
  busy.value = true
  result.value = null
  view.value = 'upload'
  openPair.value = {}
  logs.value = []
  try {
    log('上传材料预处理中…')
    log('开源算法量化比对（检材×样本全量交叉：单字形体/笔画/运笔/纹理/SSIM/ORB）…')
    log('视觉模型深析最相似 Top-5 组合…（约 2–5 分钟）')
    const j = await compare({
      questioned: questioned.value,
      samples: samples.value,
      scenario: scenario.value,
    })
    result.value = j
    const gate = gateOf(j)
    log(gate
      ? `完成：未出具评级（可用样本 ${gate.n_usable} 份 < ${gate.min_samples} 份），参考相似度 ${gate.reference_score}`
      : `完成：评级 ${j.rating}，置信度 ${j.confidence}`)
    if (j.llm_mode === 'mock') log('注意：离线演示模式——文字分析为固定演示文本，仅算法量化为真实结果')
    if (j.run_id) log(`已存档 archive/${j.run_id}（分析记录与图片，可后期翻查）`)
    initReviews(null)
    loadRuns()
    view.value = 'analysis'
  } catch (err) {
    log('出错：' + err.message)
  } finally {
    busy.value = false
  }
}

async function loadDemo() {
  busy.value = true
  logs.value = ['加载演示样例…']
  try {
    const j = await loadSamples()
    const imgs = j.samples || []
    if (!imgs.length) { log('暂无演示样例'); return }
    questioned.value = [{ filename: imgs[0].name, data: imgs[0].data }]
    samples.value = imgs.slice(1, 3).map((s) => ({ filename: s.name, data: s.data }))
    scenario.value = '演示：签名同一性比对（合成样例）'
    log(`已载入检材 ${questioned.value.length} 张、样本 ${samples.value.length} 张`)
  } catch (err) {
    log('出错：' + err.message)
  } finally {
    busy.value = false
  }
}

async function doExport() {
  try {
    const blob = await exportDocx(exportReport(), '笔迹比对分析报告（AI 辅助）')
    const a = document.createElement('a')
    a.href = URL.createObjectURL(blob)
    a.download = '笔迹比对分析报告.docx'
    a.click()
    URL.revokeObjectURL(a.href)
  } catch (err) {
    alert(err.message)
  }
}

function pairKeyOf(qi, p) {
  return `q${qi}-s${p.sample_index}`
}

function applyReviewPatch({ key, patch }) {
  reviews.value = {
    ...reviews.value,
    [key]: { ...(reviews.value[key] || { verdict: '', reason: '' }), ...patch },
  }
}

function includePairs() {
  const out = []
  for (const [key, v] of Object.entries(reviews.value)) {
    if (v.verdict !== '建议纳入比对') continue
    const m = /^q(\d+)-s(\d+)$/.exec(key)
    if (!m) continue
    out.push({ q: Number(m[1]), s: Number(m[2]), reason: (v.reason || '').trim() })
  }
  return out
}

async function doReinclude() {
  const pairs = includePairs()
  if (!pairs.length) { reviewMsg.value = '请先在筛除样本中勾选「建议纳入比对」'; return }
  if (pairs.some((p) => !p.reason)) { reviewMsg.value = '「建议纳入比对」必须填写理由'; return }
  if (!result.value?.run_id) { reviewMsg.value = '当前结果未归档，无法重算'; return }
  includeBusy.value = true
  reviewMsg.value = '正在重算纳入的比对对…'
  try {
    await reviewSave({ run_id: result.value.run_id, reviews: reviewList() })
    const j = await reinclude({ run_id: result.value.run_id, pairs })
    j.images = result.value?.images
    result.value = j
    reviewMsg.value = `已重新纳入 ${pairs.length} 对并重算；评级状态已按新样本量更新`
    log(`人工纳入重算完成：${pairs.length} 对`)
  } catch (err) {
    reviewMsg.value = '重算失败：' + err.message
  } finally {
    includeBusy.value = false
  }
}

function reviewList() {
  const list = []
  for (const [pair_key, v] of Object.entries(reviews.value)) {
    if (!v.verdict) continue
    list.push({ pair_key, verdict: v.verdict, reason: (v.reason || '').trim() })
  }
  return list
}

function invalidCount(q) {
  return (q.algo_rank || []).filter((r) => r.usable === false).length
}

async function downloadPackage() {
  try {
    const blob = await reviewPackage(result.value.run_id)
    const a = document.createElement('a')
    a.href = URL.createObjectURL(blob)
    a.download = '人工复审包.zip'
    a.click()
    URL.revokeObjectURL(a.href)
  } catch (err) {
    alert(err.message)
  }
}

function initReviews(archived) {
  const map = {}
  for (const [qi, q] of (result.value?.questioned || []).entries()) {
    for (const p of (q.top_pairs || []).filter((x) => !x.ai_review)) {
      map[pairKeyOf(qi, p)] = { verdict: '', reason: '' }
    }
    const excluded = q.excluded
      || (q.algo_rank || []).filter((r) => r.usable === false)
    for (const e of excluded) {
      map[pairKeyOf(qi, e)] = { verdict: '', reason: '' }
    }
  }
  for (const [k, v] of Object.entries(archived?.reviews || {})) {
    if (map[k]) map[k] = { verdict: v.verdict || '', reason: v.reason || '' }
  }
  reviews.value = map
  reviewMsg.value = ''
}

async function submitReview() {
  const list = reviewList()
  if (!list.length) { reviewMsg.value = '请先逐对选择「高度相似 / 存疑 / 字迹潦草」'; return }
  if (!result.value?.run_id) { reviewMsg.value = '当前结果未归档，无法保存复审'; return }
  reviewBusy.value = true
  try {
    await reviewSave({ run_id: result.value.run_id, reviews: list })
    reviewMsg.value = `已保存 ${list.length} 条人工复审记录`
    loadRuns()
  } catch (err) {
    reviewMsg.value = '保存失败：' + err.message
  } finally {
    reviewBusy.value = false
  }
}

async function loadRuns() {
  try {
    const j = await listRuns()
    runs.value = j.runs || []
  } catch (err) {
    log('历史记录读取失败：' + err.message)
  }
}

async function openRun(runId) {
  busy.value = true
  logs.value = [`读取归档 ${runId}…`]
  try {
    const j = await loadRun(runId)
    const r = j.result || {}
    result.value = {
      run_id: j.run_id,
      llm_mode: r.llm_mode,
      rating: r.overall_rating,
      confidence: r.overall_confidence,
      legacy: !(r.questioned || []).some((q) => q && q.assessment),
      suggestion: r.suggestion,
      questioned: r.questioned || [],
      report: j.report,
      images: j.images,
      package: j.package,
    }
    initReviews(j.review)
    reviewMsg.value = j.review ? '已载入历史复审记录，可修改后重新提交' : ''
    log(`已载入 ${j.created_at || runId} 的分析记录与图片`)
    openPair.value = {}
    view.value = 'analysis'
    window.scrollTo({ top: 0, behavior: 'smooth' })
  } catch (err) {
    log('出错：' + err.message)
  } finally {
    busy.value = false
  }
}

function reviewRows() {
  const rows = []
  for (const [qi, q] of (result.value?.questioned || []).entries()) {
    for (const p of q.top_pairs || []) {
      const label = `${q.label} × ${p.sample_label}`
      if (p.ai_review) {
        rows.push({ label, verdict: p.ai_review.verdict, source: 'AI', reason: p.ai_review.reason })
      }
      const v = reviews.value[pairKeyOf(qi, p)]
      if (v && v.verdict) {
        rows.push({ label, verdict: v.verdict, source: '人工', reason: v.reason || '—' })
      }
    }
  }
  return rows
}

function exportReport() {
  let md = result.value.report
  const rows = reviewRows()
  if (rows.length) {
    md += '\n\n## 人工复审记录\n\n| 比对 | 分类 | 来源 | 理由 |\n| --- | --- | --- | --- |\n'
    for (const r of rows) {
      md += `| ${r.label} | ${r.verdict} | ${r.source} | ${r.reason || '—'} |\n`
    }
  }
  return md
}

function sampleCaveat(res) {
  const hit = ((res && res.questioned) || []).find((q) => (q.assessment || {}).sample_caveat)
  return hit ? hit.assessment.sample_caveat : ''
}

function agreeText(q) {
  const s = (q.assessment || {}).agree_share || {}
  if (!s.n_all) return ''
  return `符合分项 ${s.n_ok}/${s.n_all} 项（权重占比 ${Math.round((s.weight_share || 0) * 100)}%）`
}

function gateOf(res) {
  const hit = ((res && res.questioned) || []).find((q) => (q.assessment || {}).status === 'insufficient')
  return hit ? hit.assessment : null
}

function compLabel(name, c) {
  const desc = c && c.desc ? c.desc.split(' 原始')[0] : ''
  return desc || name
}

function compCount(p) {
  return p.algo && p.algo.components ? Object.keys(p.algo.components).length : 0
}

loadRuns()
</script>

<style scoped>
.page-head {
  display: flex;
  justify-content: space-between;
  align-items: flex-end;
  gap: var(--sp-4);
  flex-wrap: wrap;
  padding: var(--sp-4) 0 var(--sp-2);
}
.page-head h2 {
  font-size: var(--fs-xl);
  font-weight: var(--fw-semibold);
}
.sub {
  color: var(--text-soft);
  font-size: var(--fs-sm);
}
.head-tools {
  display: flex;
  gap: var(--sp-2);
  align-items: center;
}

.stepper {
  display: flex;
  gap: var(--sp-2);
  flex-wrap: wrap;
  list-style: none;
  margin: var(--sp-3) 0;
}
.stepper li {
  display: flex;
  align-items: center;
  gap: var(--sp-2);
  padding: 5px 14px 5px 10px;
  border: var(--bw) solid var(--line);
  border-radius: var(--radius-pill);
  font-size: var(--fs-sm);
  color: var(--text-faint);
}
.stepper li.jumpable {
  cursor: pointer;
}
.stepper li.jumpable:hover {
  border-color: var(--accent);
  color: var(--accent-text);
}
.stepper .dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: var(--line-strong);
}
.stepper li.active {
  border-color: var(--accent);
  color: var(--accent-text);
}
.stepper li.active .dot {
  background: var(--accent);
}
.stepper li.done {
  color: var(--green);
  border-color: var(--green-soft);
}
.stepper li.done .dot {
  background: var(--green);
}

.layout {
  display: grid;
  grid-template-columns: minmax(0, 1fr) 260px;
  gap: var(--sp-3);
  align-items: start;
}
@media (min-width: 1180px) {
  .layout {
    grid-template-columns: minmax(0, 1fr) var(--sidebar-w);
    gap: var(--sp-4);
  }
}
.layout main {
  min-width: 0;
}
.sidebar {
  position: sticky;
  top: var(--sp-3);
}
@media (max-width: 639px) {
  .layout {
    grid-template-columns: 1fr;
  }
  .sidebar {
    position: static;
    order: -1;
  }
}

.grid2 {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: var(--sp-4);
}
@media (max-width: 760px) {
  .grid2 {
    grid-template-columns: 1fr;
  }
}

.actions {
  display: flex;
  gap: var(--sp-3);
  flex-wrap: wrap;
  margin: var(--sp-4) 0;
}
.readout-row {
  display: flex;
  gap: var(--sp-3);
  flex-wrap: wrap;
  margin: var(--sp-3) 0;
}
.suggestion {
  font-size: var(--fs-sm);
  color: var(--text-soft);
  margin: var(--sp-2) 0;
}
.q-head {
  display: flex;
  gap: var(--sp-2);
  align-items: center;
  flex-wrap: wrap;
}

.fold {
  margin: var(--sp-3) 0;
}
.fold summary {
  cursor: pointer;
  font-size: var(--fs-sm);
  color: var(--accent-text);
  padding: var(--sp-1) 0;
  user-select: none;
}
.extras {
  margin-top: var(--sp-2);
  padding: var(--sp-3);
  background: var(--surface-2);
  border: var(--bw) solid var(--line);
  border-radius: var(--radius-md);
}
.ex-line {
  font-size: var(--fs-sm);
}
.ex-note {
  font-size: var(--fs-xs);
  color: var(--text-faint);
  margin-top: var(--sp-1);
}

.pair-tabs {
  display: flex;
  gap: var(--sp-2);
  flex-wrap: wrap;
  margin: var(--sp-3) 0 var(--sp-2);
}
.pair-tab {
  display: inline-flex;
  align-items: center;
  gap: var(--sp-2);
  padding: 4px 12px;
  border: var(--bw) solid var(--line);
  border-radius: var(--radius-pill);
  background: var(--surface);
  color: var(--text-soft);
  font-size: var(--fs-sm);
  transition: all var(--dur-fast) var(--ease);
}
.pair-tab:hover {
  border-color: var(--accent);
}
.pair-tab.on {
  border-color: var(--accent);
  background: var(--accent-soft);
  color: var(--accent-text);
}
.pair-tab-score {
  font-weight: var(--fw-semibold);
}

.pair {
  margin: var(--sp-2) 0 var(--sp-3);
}
.pair-head {
  display: flex;
  gap: var(--sp-2);
  align-items: center;
  flex-wrap: wrap;
  margin-bottom: var(--sp-2);
  font-size: var(--fs-sm);
}

.pair-summary {
  display: grid;
  grid-template-columns: 42px minmax(0, 1fr) auto 120px;
  gap: var(--sp-2);
  align-items: center;
  padding: var(--sp-2) var(--sp-2);
  margin: var(--sp-1) 0;
  border-radius: var(--radius-md);
  cursor: pointer;
  font-size: var(--fs-sm);
  color: var(--text-soft);
  transition: background var(--dur-fast) var(--ease);
}
.pair-summary:hover {
  background: var(--surface-2);
}
.ps-name {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.comps {
  margin-top: var(--sp-2);
}
.comp {
  display: grid;
  grid-template-columns: 110px 1fr 36px;
  gap: var(--sp-3);
  align-items: center;
  margin: var(--sp-1) 0;
  font-size: var(--fs-sm);
}
.comp-name {
  color: var(--text-soft);
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.comp-val {
  text-align: right;
  font-size: var(--fs-sm);
  color: var(--text);
}

.rank-row {
  display: grid;
  grid-template-columns: 230px auto 1fr 36px;
  gap: var(--sp-2);
  align-items: center;
  margin: var(--sp-1) 0;
  font-size: var(--fs-sm);
}
.rank-row.dim {
  opacity: 0.55;
}
.rank-name {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  color: var(--text-soft);
}

.spinner {
  width: 14px;
  height: 14px;
  border: 2px solid rgba(255, 255, 255, 0.4);
  border-top-color: #fff;
  border-radius: 50%;
  animation: spin 0.9s linear infinite;
  display: inline-block;
}
@keyframes spin {
  to { transform: rotate(360deg); }
}
</style>
