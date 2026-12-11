<template>
  <div>
    <header class="page-head">
      <div>
        <h2>电子签名 · 可信时间戳（TSA）检验</h2>
        <p class="sub">
          数字签名锁定<b>内容与身份</b>，可信时间戳锁定<b>时间</b>。上传含电子签名的 PDF（PAdES），
          检验 RFC 3161 时间戳令牌、messageImprint 与 PAdES 签名级别。
        </p>
      </div>
      <div class="head-tools">
        <StatusPill tone="plain">PDF · ≤30MB</StatusPill>
      </div>
    </header>

    <HelpNote tone="plain">
      <b>技术原理：</b>签名完成后将签名值的哈希发送给独立第三方时间戳机构（TSA），TSA 与权威时间源绑定
      并用自己的私钥签名，生成 <b>RFC 3161 时间戳令牌</b>附加到原签名，密码学地证明「该签名在某个时间点已经存在」。
      PDF 的 <b>PAdES B-T</b> 级别即基础签名 + 可信时间戳。本页输出为技术检验参考，
      <b>不构成司法鉴定意见</b>。
    </HelpNote>

    <div class="layout">
      <main>
        <PanelCard step="01" title="上传电子签名文档">
          <DropTray
            title="点击或拖入含电子签名的 PDF 文件"
            hint="单文件 ≤30MB"
            accept="application/pdf"
            :multiple="false"
            @pick="onPdfPick"
          />
          <div v-if="pdfName" class="file-row">
            <span>已选文件：<b>{{ pdfName }}</b></span>
            <button class="btn ghost sm" @click="clearPdf">移除</button>
          </div>
          <div class="actions">
            <button class="btn primary" :disabled="!pdfData || tsaBusy" @click="runTsa">
              <span v-if="tsaBusy" class="spinner" />
              {{ tsaBusy ? '检验中…' : '开始时间戳检验' }}
            </button>
          </div>
          <ProgressLog :lines="tsaLogs" />
        </PanelCard>

        <PanelCard v-if="tsa" step="02" title="检验结果" :tag="tsa.filename">
          <div class="readout-row">
            <ReadoutCard
              label="时间戳判定"
              :value="tsa.verdict"
              :caption="'置信度 ' + tsa.confidence"
              :tone="toneByPrefix(tsa.verdict)"
              :mono="false"
            />
            <ReadoutCard label="PAdES 签名级别" :value="tsa.pades_level" caption="内容 / 身份 / 时间锁定层级" />
            <ReadoutCard
              label="签名数"
              :value="tsa.signature_count"
              :caption="'文档时间戳 ' + tsa.doc_timestamp_count + ' 处'"
            />
            <ReadoutCard
              label="签名值校验（CMS 验签）"
              :value="tsa.integrity_verdict || '—'"
              caption="RSA PKCS#1 v1.5"
              :tone="toneByPrefix(tsa.integrity_verdict)"
              :mono="false"
            />
          </div>
          <p class="suggestion">{{ tsa.pades_desc }}</p>

          <div class="sig-block">
            <div class="block-title">签名明细</div>
            <div v-for="(s, i) in tsa.signatures || []" :key="i" class="sig-row">
              <div class="sig-head">
                <b>{{ s.label }}</b>
                <StatusPill tone="plain">SubFilter {{ s.subfilter }}</StatusPill>
                <StatusPill :tone="s.signing_time_trusted ? 'green' : 'amber'">
                  内嵌时间 {{ s.signing_time }}（{{ s.signing_time_trusted ? '已由时间戳佐证' : '未经验证' }}）
                </StatusPill>
                <StatusPill :tone="toneByPrefix(s.integrity)">
                  签名值校验 {{ s.integrity || '—' }}
                </StatusPill>
                <StatusPill v-if="s.signer" tone="plain">签名者 {{ s.signer }}</StatusPill>
              </div>
              <div v-if="s.tst" class="ex-note num">
                TSA 签发时间 {{ s.tst.gen_time }} ｜ 序列号 {{ s.tst.serial }} ｜
                摘要 {{ s.tst.hash_algorithm }} ｜ messageImprint 校验：{{ s.imprint_check }}
              </div>
              <div v-if="s.note" class="ex-note">{{ s.note }}</div>
            </div>
          </div>

          <div class="block-title">检验要点</div>
          <div v-for="(f, i) in tsa.findings || []" :key="'f' + i" class="ex-note">· {{ f }}</div>

          <HelpNote tone="info">
            <b>结论解读：</b>「已附加可信时间戳」= 内容、身份、时间三重锁定，可密码学证明签名时间主张；
            「未附加可信时间戳」= 内嵌签名时间未经独立验证，时间主张不可全信。证书链与吊销状态验证
            需专业验签工具，本页结论供参考。
          </HelpNote>
        </PanelCard>

        <PanelCard step="03" title="检验依据与说明">
          <div class="guide">
            <p><b>数字签名</b>：锁定内容与身份——签名者以私钥对文档摘要签名，验证者以公钥验签。</p>
            <p><b>可信时间戳（TSA）</b>：锁定时间——签名值的哈希发送给时间戳机构，生成 RFC 3161 时间戳令牌。</p>
            <p><b>PAdES B-T</b>：PDF 基础签名 + 可信时间戳；B-LT 另含完整验证数据（DSS）。</p>
            <p><b>无独立时间戳</b>：阅读器将签名内嵌时间（/M、signingTime）视为「未经验证」，不可全信。</p>
            <p>依据 SF/T 0138—2023 5.2.3/5.2.4/7：应获取签名笔迹元数据、计算完整性校验值并记录。</p>
          </div>
        </PanelCard>
      </main>

      <aside class="sidebar">
        <PanelCard title="适用场景">
          <div class="guide">
            <p>· 电子劳动合同——法规要求可靠电子签名附带可信时间戳</p>
            <p>· 电子借条/欠条、电子合同签署时间争议</p>
            <p>· PDF 签名时间主张的可信性核查</p>
            <p>· 鉴定委托前的电子签名材料梳理</p>
          </div>
        </PanelCard>
        <PanelCard title="手写电子签名笔迹">
          <div class="guide">
            <p>若争议焦点是<b>签名笔迹是否同一人所写</b>（而非签名时间），请切换到
              「手写笔迹比对」页上传签名图片进行特征比对。</p>
            <p>手写电子签名笔迹的<b>动态特征</b>（压力、速度、时长、执笔角度）需数据序列形式的
              原始签名数据；图片输入仅能比对形态特征。</p>
          </div>
        </PanelCard>
      </aside>
    </div>
  </div>
</template>

<script setup>
import { ref } from 'vue'
import { fileToDataURL, tsaCheck } from '../../api.js'
import PanelCard from '../../components/PanelCard.vue'
import StatusPill from '../../components/StatusPill.vue'
import HelpNote from '../../components/HelpNote.vue'
import DropTray from '../../components/DropTray.vue'
import ProgressLog from '../../components/ProgressLog.vue'
import ReadoutCard from '../../components/ReadoutCard.vue'
import { toneByPrefix } from '../../lib/format.js'

const pdfName = ref('')
const pdfData = ref('')
const tsaBusy = ref(false)
const tsaLogs = ref([])
const tsa = ref(null)

async function onPdfPick(files) {
  const f = files[0]
  if (!f) return
  if (!/pdf$/i.test(f.type || '') && !/\.pdf$/i.test(f.name || '')) {
    alert('请上传 PDF 文件')
    return
  }
  if (f.size > 30 * 1024 * 1024) {
    alert('PDF 超过 30MB 上限')
    return
  }
  const item = await fileToDataURL(f)
  pdfName.value = f.name
  pdfData.value = item.data
  tsa.value = null
  tsaLogs.value = []
}

function clearPdf() {
  pdfName.value = ''
  pdfData.value = ''
  tsa.value = null
  tsaLogs.value = []
}

async function runTsa() {
  if (!pdfData.value) return
  tsaBusy.value = true
  tsa.value = null
  tsaLogs.value = ['解析 PDF 签名域与时间戳令牌…（RFC 3161 / PAdES）']
  try {
    const j = await tsaCheck({ pdf: { filename: pdfName.value, data: pdfData.value } })
    tsa.value = j
    tsaLogs.value.push(`完成：${j.verdict}｜PAdES ${j.pades_level}｜签名 ${j.signature_count} 处`)
    if (j.doc_timestamp_count) tsaLogs.value.push(`文档时间戳 ${j.doc_timestamp_count} 处，时间主张可信`)
    else tsaLogs.value.push('未检出文档时间戳，内嵌签名时间视为未经验证')
  } catch (err) {
    tsaLogs.value.push('出错：' + err.message)
  } finally {
    tsaBusy.value = false
  }
}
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
  max-width: 760px;
}
.head-tools {
  display: flex;
  gap: var(--sp-2);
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
.file-row {
  display: flex;
  align-items: center;
  gap: var(--sp-3);
  margin-top: var(--sp-3);
  font-size: var(--fs-md);
}
.actions {
  display: flex;
  gap: var(--sp-3);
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
}
.sig-block {
  margin: var(--sp-4) 0;
}
.block-title {
  font-size: var(--fs-md);
  font-weight: var(--fw-semibold);
  margin: var(--sp-4) 0 var(--sp-2);
}
.sig-row {
  padding: var(--sp-3) 0;
  border-bottom: 1px dashed var(--line);
  font-size: var(--fs-sm);
}
.sig-head {
  display: flex;
  gap: var(--sp-2);
  align-items: center;
  flex-wrap: wrap;
}
.ex-note {
  font-size: var(--fs-xs);
  color: var(--text-faint);
  margin-top: var(--sp-1);
}
.guide {
  font-size: var(--fs-sm);
  color: var(--text-soft);
  line-height: var(--lh-loose);
}
.guide b {
  color: var(--text);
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
