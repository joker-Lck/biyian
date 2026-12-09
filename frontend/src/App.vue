<template>
  <div class="wrap">
    <header class="topbar">
      <div class="brand">
        <div class="seal">鉴</div>
        <div>
          <h1>笔鉴</h1>
          <p>笔迹比对智能分析助手 · 开源算法 + 大模型双引擎</p>
        </div>
      </div>
      <div class="tools">
        <span class="pill">{{ modeLabel }}</span>
        <button class="btn ghost" @click="toggleTheme">{{ dark ? '浅色' : '暗色' }}</button>
      </div>
    </header>

    <nav class="page-tabs">
      <button class="tab" :class="{ active: page === 'hand' }" @click="page = 'hand'">
        ✍️ 手写笔迹比对
      </button>
      <button class="tab" :class="{ active: page === 'esign' }" @click="page = 'esign'">
        🔏 电子签名检验（TSA 时间戳）
      </button>
    </nav>

    <template v-if="page === 'hand'">
    <section class="hero">
      <h2>笔迹签名比对 · 可解释分析</h2>
      <p class="sub">
        面向调解、诉讼准备的笔迹争议前置筛查：上传检材与样本，系统以开源算法量化相似度、
        大模型逐特征解读符合点与差异点，生成比对分析报告。辅助判断是否需要申请司法鉴定。
      </p>
      <div class="notice">
        <b>法律边界：</b>本工具输出为特征比对分析参考，<b>不构成司法鉴定意见</b>，不评价证据证明力。
        正式鉴定须委托依法登记的司法鉴定机构。分析记录与图片自动存档于本机 archive/ 目录，可后期翻查；
        请勿上传涉及个人隐私的材料至不可信环境。
      </div>
    </section>

    <div class="layout">
      <main>
    <div class="card">
      <h3>一、上传材料 <span class="tag">检材 1–5 张 · 样本 1–500 张</span></h3>
      <div class="grid2">
        <div>
          <div class="field"><label>检材（有争议的笔迹/签名，最多 5 张）</label></div>
          <div class="drop" :class="{ over: overQ }" @click="$refs.qInput.click()"
               @dragover.prevent="overQ = true" @dragleave="overQ = false"
               @drop.prevent="onDrop($event, 'q')">
            <div class="icon">🖊️</div>
            <div>点击或拖入检材图片（jpg/png/bmp/webp）</div>
          </div>
          <div class="thumbs">
            <div class="thumb" v-for="(q, i) in questioned" :key="i">
              <img :src="thumbUrl(q)" :alt="q.filename" />
              <button class="del" @click="questioned.splice(i, 1)">×</button>
            </div>
          </div>
          <input ref="qInput" type="file" accept="image/*" multiple style="display:none"
                 @change="onPick($event, 'q')" />
        </div>
        <div>
          <div class="field"><label>样本（声称书写人的已知笔迹，最多 500 张）</label></div>
          <div class="drop" :class="{ over: overS }" @click="$refs.sInput.click()"
               @dragover.prevent="overS = true" @dragleave="overS = false"
               @drop.prevent="onDrop($event, 's')">
            <div class="icon">📄</div>
            <div>点击或拖入样本图片（建议同期、同工具、自然书写）</div>
          </div>
          <div class="thumbs">
            <div class="thumb" v-for="(s, i) in samples" :key="i">
              <img :src="thumbUrl(s)" :alt="s.filename" />
              <button class="del" @click="samples.splice(i, 1)">×</button>
            </div>
          </div>
          <input ref="sInput" type="file" accept="image/*" multiple style="display:none"
                 @change="onPick($event, 's')" />
        </div>
      </div>
      <div class="field">
        <label>场景说明（选填，如：借条签名争议 / 遗嘱笔迹争议）</label>
        <input v-model="scenario" placeholder="有助于报告生成更贴合场景的建议" />
      </div>
      <div style="display:flex; gap:10px; flex-wrap:wrap">
        <button class="btn primary" :disabled="!canRun || busy" @click="runCompare">
          <span v-if="busy" class="spinner"></span>
          {{ busy ? '分析中…（约 2–5 分钟，请勿关闭页面）' : '开始比对分析' }}
        </button>
        <button class="btn" @click="loadDemo" :disabled="busy">一键体验（演示样例）</button>
      </div>
      <div class="progress-log" v-if="logs.length" style="margin-top:12px">
        <div v-for="(l, i) in logs" :key="i">· {{ l }}</div>
      </div>
    </div>

    <div class="card" v-if="result">
      <h3>二、比对结果 <span class="tag">算法相似度参考</span></h3>
      <div class="notice" v-if="result.llm_mode === 'mock'" style="margin-bottom:12px">
        <b>⚠ 离线演示模式：</b>未接入真实视觉模型，下方文字分析（特征描述、符合点/差异点、评级、置信度）
        为固定演示文本，不代表真实分析结论。仅算法量化条形图为真实计算结果。
      </div>
      <div class="notice" v-if="result.legacy" style="margin-bottom:12px">
        <b>历史记录：</b>该分析生成于评级门控上线之前，原「特征符合度评级」口径已停用，
        下方评级仅作翻查参考，不代表现行口径。
      </div>
      <div class="notice" v-if="gateOf(result)" style="margin-bottom:12px">
        <b>未出具特征符合度评级：</b>本次无可用样本（全部经书写状态筛查剔除）。
        可在「人工复审」中复核筛除结论并重新纳入，或补充样本后重新分析。
      </div>
      <div class="rating-row">
        <div class="rating-card" :class="gateOf(result) ? 'tone-plain' : tone(result.rating)">
          <div class="num">{{ gateOf(result) ? '不予评级' : result.rating }}</div>
          <div class="lbl">{{ gateOf(result) ? '无可用样本，不出具评级' : (result.legacy ? '历史评级（旧口径，已停用）' : ((result.questioned || []).length > 1 ? '综合评级' : '算法相似度参考档位')) }}</div>
        </div>
        <div class="rating-card tone-plain">
          <div class="num">{{ gateOf(result) ? gateOf(result).reference_score : result.confidence }}</div>
          <div class="lbl">{{ gateOf(result) ? '参考相似度（仅本批排序用）' : '分析置信度' }}</div>
        </div>
      </div>
      <p style="font-size:13px; color:var(--ink-soft)">{{ result.suggestion }}</p>
      <p v-if="sampleCaveat(result)" style="font-size:12px; color:var(--ink-soft)">
        {{ sampleCaveat(result) }}
      </p>

      <div v-for="(q, qi) in (result.questioned || [])" :key="qi" class="algo-bar">
        <div style="font-size:13px; margin-top:10px">
          <b>检材 {{ q.label }}</b> —
          <template v-if="gateOf(result)">无可用样本，未出具评级
            · 样本 {{ (q.algo_rank || []).length }} 张</template>
          <template v-else>评级 {{ q.rating }} · 置信度 {{ q.confidence }}
            · 样本 {{ (q.algo_rank || []).length }} 张</template>
          <template v-if="invalidCount(q)"> · <span style="color:var(--red)">筛查无效 {{ invalidCount(q) }} 张（已剔除出比对）</span></template>
        </div>
        <div v-if="agreeText(q)" style="font-size:11px; color:var(--ink-soft)">
          符合分项 {{ agreeText(q) }}
        </div>
        <p style="font-size:12px; color:var(--ink-soft)">{{ q.suggestion }}</p>
        <div v-if="q.extras" class="algo-bar" style="margin-top:8px; padding:8px">
          <div style="font-size:12px; margin-top:4px">
            <b>书写状态判定：</b>{{ ((q.extras.state || {}).judgment || {}).verdict || '—' }}
          </div>
          <div v-if="((q.extras.state || {}).judgment || {}).basis"
               style="font-size:11px; color:var(--ink-soft)">
            判定依据：{{ q.extras.state.judgment.basis }}
          </div>
          <div style="font-size:12px">
            <b>书写状态提示：</b>{{ (q.extras.state || {}).summary }}
          </div>
          <div style="font-size:12px">
            <b>书写环境提示：</b>{{ (q.extras.environment || {}).summary }}
          </div>
          <div style="font-size:11px; color:var(--ink-soft)">
            以上为推测性特征提示，详见完整报告「非正常笔迹排查与书写条件」章节。
          </div>
        </div>
        <div v-for="(p, i) in (q.top_pairs || [])" :key="i">
          <div style="font-size:12px; margin-top:8px">
            <b>Top{{ i + 1 }} {{ p.sample_label }}</b>
            — 算法相似度 {{ (p.algo && p.algo.score) != null ? p.algo.score : '—' }}（{{ p.band || '—' }}）
            · 参考评级 {{ p.algo_rating || '—' }}
            <template v-if="!gateOf(result) && p.rating && p.rating !== '无法判断'"> · 模型描述 {{ p.rating }}</template>
            <div v-if="p.legibility_note" style="font-size:11px; color:var(--ink-soft); margin-top:2px">
              可辨性说明：{{ p.legibility_note }}
            </div>
          </div>
          <div class="row" v-if="p.algo">
            <span class="name">综合相似度</span>
            <div class="track"><div class="fill" :style="{ width: p.algo.score + '%' }"></div></div>
            <span class="val">{{ p.algo.score }}</span>
          </div>
          <div class="row" v-for="(c, name) in (p.algo && p.algo.components) || {}" :key="name">
            <span class="name">{{ name }}</span>
            <div class="track"><div class="fill" :style="{ width: (c.similarity * 100) + '%' }"></div></div>
            <span class="val">{{ Math.round(c.similarity * 100) }}</span>
          </div>
        </div>
        <details v-if="(q.algo_rank || []).length > 1" style="margin-top:8px">
          <summary style="cursor:pointer; font-size:12px">
            查看算法相似度排序（前 20 / 共 {{ q.algo_rank.length }} 对）
          </summary>
          <div class="row" v-for="(r, i) in q.algo_rank.slice(0, 20)" :key="i"
               :style="r.usable === false ? 'opacity:.55' : ''">
            <span class="name" style="width:230px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap">
              #{{ i + 1 }} {{ r.sample_label }}
              <template v-if="r.usable === false"> · <b style="color:var(--red)">无效</b></template>
              <template v-else-if="(r.screen || {}).verdict === '参考价值降低'"> · <span style="color:var(--amber)">参考价值降低</span></template>
            </span>
            <div class="track"><div class="fill" :style="{ width: r.score + '%' }"></div></div>
            <span class="val">{{ r.score }}</span>
          </div>
          <div v-for="(r, i) in q.algo_rank.filter(x => x.usable === false)" :key="'sr' + i"
               style="font-size:11px; color:var(--red); margin-top:2px">
            无效：{{ r.sample_label }} — {{ ((r.screen || {}).reasons || []).join('；') }}
          </div>
        </details>
      </div>
    </div>

    <div class="card" v-if="result && result.run_id">
      <h3>人工复审 <span class="tag">AI 预判 {{ aiPairCount() }} 对 · 待人工辨识 {{ humanPairCount() }} 对<template v-if="excludedCount()"> · AI 筛除 {{ excludedCount() }} 份</template></span></h3>
      <div class="notice">
        草书等不可识别字体由 <b>AI 自动判定</b>，无需人工判读；
        其余比对对<b>按文件夹分类打包</b>：每个比对对一个文件夹（检材+样本图片并排），
        按算法档位（高度相似/较为相似/差异明显/高度差异）分目录；
        包内附「复审结果分类」空文件夹（高度相似/存疑/字迹潦草/不可识别），线下把比对对文件夹
        拖入对应文件夹即完成归类，再在下方按 pair_key 回填存档。
        被 AI 书写状态筛查判为「无效」的样本不参与比对，但<b>原图与筛除理由一并保留在复审包
        「04-AI已筛除样本（附理由）」目录</b>，供人工复核筛除是否恰当。
        如认为筛除有误：勾选「建议纳入比对」并填写理由，再点
        <b>「按复审结论重新纳入并重算」</b>——系统只重算该比对对，样本恢复为可用并更新评级。
      </div>
      <details v-if="excludedCount()" style="margin:8px 0">
        <summary style="cursor:pointer; font-size:12px">
          AI 已筛除样本（{{ excludedCount() }} 份，未参与比对；附理由，原图保留在复审包 04 目录）
        </summary>
        <div v-for="(q, qi) in (result.questioned || [])" :key="'ex' + qi">
          <div v-for="(e, i) in excludedOf(q)" :key="i" style="font-size:12px; padding:6px 0">
            <b>{{ q.label }} × {{ e.sample_label }}</b>
            — 相似度 {{ e.score }}（{{ e.band }}）
            <div style="display:flex; gap:10px; align-items:flex-start; margin-top:4px">
              <img v-if="sampleThumb(e)" :src="sampleThumb(e)" alt="样本原图"
                   style="max-height:90px; max-width:160px; border:1px solid #ddd; border-radius:4px" />
              <div style="flex:1">
                <div v-for="(r, k) in (e.reasons || [])" :key="k"
                     style="font-size:11px; color:var(--ink-soft)">· {{ r }}</div>
                <label style="font-size:12px; cursor:pointer; display:inline-block; margin-top:4px">
                  <input type="checkbox"
                         :checked="reviewOf(qi, e).verdict === '建议纳入比对'"
                         @change="toggleInclude(qi, e, $event)" />
                  建议纳入比对（推翻 AI 筛除，重算后计入可用样本）
                </label>
                <div v-if="reviewOf(qi, e).verdict === '建议纳入比对'" style="margin-top:4px">
                  <input type="text" placeholder="请填写纳入理由（必填，便于追溯）"
                         v-model="reviewOf(qi, e).reason"
                         style="width:100%; max-width:420px; padding:4px 6px; font-size:12px" />
                </div>
              </div>
            </div>
          </div>
        </div>
      </details>
      <details v-if="aiPairCount()" style="margin:8px 0">
        <summary style="cursor:pointer; font-size:12px">
          AI 已判不可识别（{{ aiPairCount() }} 对，自动归类并附理由）
        </summary>
        <div v-for="(q, qi) in (result.questioned || [])" :key="'ai' + qi">
          <div v-for="(p, i) in aiPairsOf(q)" :key="i" style="font-size:12px; padding:4px 0">
            <b>{{ q.label }} × {{ p.sample_label }}</b> — {{ p.ai_review.reason }}
          </div>
        </div>
      </details>
      <div style="display:flex; gap:10px; align-items:center; margin:10px 0; flex-wrap:wrap">
        <button class="btn primary" @click="downloadPackage">下载人工复审包（按档位分类 · 比对对文件夹）</button>
        <button class="btn" :disabled="!includeCount() || includeBusy" @click="doReinclude">
          {{ includeBusy ? '重算中…（约 1–2 分钟）' : `按复审结论重新纳入并重算（${includeCount()} 对）` }}
        </button>
        <span style="font-size:12px; color:var(--ink-soft)">
          待人工辨识 {{ humanPairCount() }} 对 + AI 已判 {{ aiPairCount() }} 对（另置一栏）
        </span>
      </div>
      <div v-if="humanPairCount()" style="margin-top:14px">
        <b style="font-size:13px">复审结果回填（人工辨识完成后录入存档）</b>
        <div v-for="(q, qi) in (result.questioned || [])" :key="'h' + qi">
          <div v-for="(p, i) in humanPairsOf(q)" :key="i" class="algo-bar">
            <div style="font-size:12px; margin-top:8px">
              <b>{{ q.label }} × {{ p.sample_label }}</b>
            </div>
            <div class="run-actions" style="margin-top:4px">
              <label v-for="v in VERDICTS" :key="v" style="font-size:13px; cursor:pointer">
                <input type="radio" :name="'rv-' + pairKeyOf(qi, p)" :value="v"
                       v-model="reviewOf(qi, p).verdict" /> {{ v }}
              </label>
            </div>
          </div>
        </div>
        <div style="margin-top:12px; display:flex; gap:10px; align-items:center">
          <button class="btn primary" :disabled="reviewBusy" @click="submitReview">
            {{ reviewBusy ? '保存中…' : '保存回填结果' }}
          </button>
          <span style="font-size:12px; color:var(--ink-soft)">{{ reviewMsg }}</span>
        </div>
      </div>
    </div>

    <div class="card" v-if="result">
      <div style="display:flex; justify-content:space-between; align-items:center; gap:10px; flex-wrap:wrap">
        <h3 style="margin:0">完整比对分析报告</h3>
        <button class="btn primary" @click="doExport">导出 Word 报告</button>
      </div>
      <div class="md-body" v-html="renderMd(result.report)"></div>
    </div>

      </main>
      <aside class="sidebar">
        <div class="card">
          <h3>历史记录 <span class="tag">{{ runs.length }} 条</span></h3>
          <div style="display:flex; justify-content:space-between; align-items:center; margin:4px 0 8px">
            <span style="font-size:12px; color:var(--ink-soft)">分析记录与图片已存档，可随时翻查</span>
            <button class="btn ghost" @click="loadRuns">刷新</button>
          </div>
          <div v-if="!runs.length" style="font-size:12px; color:var(--ink-soft)">
            暂无历史记录。每次比对的分析记录与图片自动存档到本机 archive/ 目录。
          </div>
          <div v-for="r in runs" :key="r.run_id" class="run-item">
            <div class="run-time">{{ r.created_at }}</div>
            <div class="run-meta" :title="r.questioned_name">检材 {{ r.questioned_name }}</div>
            <div class="run-meta" :title="r.samples_name">样本 {{ r.samples_name }}</div>
            <div class="run-actions">
              <span class="tag">{{ r.rating }}/{{ r.confidence }}</span>
              <span class="tag" v-for="t in reviewTags(r)" :key="t.label"
                    :class="reviewTone(t.label)">{{ t.label }}<template v-if="t.n > 1"> ×{{ t.n }}</template></span>
              <span class="tag" v-if="!r.reviewed">未复审</span>
              <button class="btn ghost" @click="openRun(r.run_id)">查看</button>
            </div>
          </div>
        </div>
      </aside>
    </div>
    </template>

    <template v-else>
    <section class="hero">
      <h2>电子签名 · 可信时间戳（TSA）检验</h2>
      <p class="sub">
        数字签名锁定<b>内容与身份</b>，可信时间戳锁定<b>时间</b>。上传含电子签名的 PDF（PAdES），
        检验 RFC 3161 时间戳令牌、messageImprint 与 PAdES 签名级别，判断签名时间主张是否可信。
        适用于电子劳动合同、电子借条等需要证明"签名在某时间点已存在"的场景。
      </p>
      <div class="notice">
        <b>技术原理：</b>签名完成后将签名值的哈希发送给独立第三方时间戳机构（TSA），TSA 与权威时间源绑定
        并用自己的私钥签名，生成 <b>RFC 3161 时间戳令牌</b>附加到原签名，密码学地证明"该签名在某个时间点已经存在"。
        PDF 的 <b>PAdES B-T</b> 级别即基础签名 + 可信时间戳。无独立时间戳时，阅读器将签名内嵌时间视为
        「未经验证」，不可全信。本页输出为技术检验参考，<b>不构成司法鉴定意见</b>。
      </div>
    </section>

    <div class="layout">
      <main>
        <div class="card">
          <h3>上传电子签名文档 <span class="tag">PDF · ≤30MB</span></h3>
          <div class="drop" :class="{ over: overPdf }" @click="$refs.pdfInput.click()"
               @dragover.prevent="overPdf = true" @dragleave="overPdf = false"
               @drop.prevent="onPdfDrop">
            <div class="icon">🔏</div>
            <div>点击或拖入含电子签名的 PDF 文件</div>
          </div>
          <div v-if="pdfName" style="font-size:13px; margin-top:8px">
            已选文件：<b>{{ pdfName }}</b>
            <button class="btn ghost" style="margin-left:8px" @click="clearPdf">移除</button>
          </div>
          <input ref="pdfInput" type="file" accept="application/pdf" style="display:none"
                 @change="onPdfPick" />
          <div style="margin-top:12px">
            <button class="btn primary" :disabled="!pdfData || tsaBusy" @click="runTsa">
              <span v-if="tsaBusy" class="spinner"></span>
              {{ tsaBusy ? '检验中…' : '开始时间戳检验' }}
            </button>
          </div>
          <div class="progress-log" v-if="tsaLogs.length" style="margin-top:12px">
            <div v-for="(l, i) in tsaLogs" :key="i">· {{ l }}</div>
          </div>
        </div>

        <div class="card" v-if="tsa">
          <h3>检验结果 <span class="tag">{{ tsa.filename }}</span></h3>
          <div class="rating-row">
            <div class="rating-card" :class="tsaTone(tsa.verdict)">
              <div class="num">{{ tsa.verdict }}</div>
              <div class="lbl">时间戳判定（置信度 {{ tsa.confidence }}）</div>
            </div>
            <div class="rating-card tone-plain">
              <div class="num">{{ tsa.pades_level }}</div>
              <div class="lbl">PAdES 签名级别</div>
            </div>
            <div class="rating-card tone-plain">
              <div class="num">{{ tsa.signature_count }}</div>
              <div class="lbl">签名数（文档时间戳 {{ tsa.doc_timestamp_count }} 处）</div>
            </div>
            <div class="rating-card" :class="tsaIntegrityTone(tsa.integrity_verdict)">
              <div class="num">{{ tsa.integrity_verdict || '—' }}</div>
              <div class="lbl">签名值校验（CMS 验签）</div>
            </div>
          </div>
          <p style="font-size:13px; color:var(--ink-soft)">{{ tsa.pades_desc }}</p>

          <div class="algo-bar" style="margin-top:10px">
            <div style="font-size:13px"><b>签名明细</b></div>
            <div v-for="(s, i) in (tsa.signatures || [])" :key="i"
                 style="font-size:12px; padding:6px 0; border-bottom:1px dashed var(--line)">
              <b>{{ s.label }}</b>
              — SubFilter {{ s.subfilter }}
              · 内嵌时间 {{ s.signing_time }}（{{ s.signing_time_trusted ? '已由时间戳佐证' : '未经验证' }}）
              · 签名值校验 {{ s.integrity || '—' }}
              <template v-if="s.signer"> · 签名者 {{ s.signer }}</template>
              <div v-if="s.tst" style="color:var(--ink-soft); margin-top:2px">
                TSA 签发时间 {{ s.tst.gen_time }} ｜ 序列号 {{ s.tst.serial }} ｜
                摘要 {{ s.tst.hash_algorithm }} ｜ messageImprint 校验：{{ s.imprint_check }}
              </div>
              <div v-if="s.note" style="color:var(--ink-soft)">{{ s.note }}</div>
            </div>
          </div>

          <div style="margin-top:10px">
            <div style="font-size:13px"><b>检验要点</b></div>
            <div v-for="(f, i) in (tsa.findings || [])" :key="'f' + i"
                 style="font-size:12px; padding:2px 0; color:var(--ink-soft)">· {{ f }}</div>
          </div>

          <div class="notice" style="margin-top:12px">
            <b>结论解读：</b>「已附加可信时间戳」= 内容、身份、时间三重锁定，可密码学证明签名时间主张；
            「未附加可信时间戳」= 内嵌签名时间未经独立验证，时间主张不可全信（电子劳动合同等场景
            法规要求可靠电子签名附带可信时间戳）。证书链与吊销状态验证需专业验签工具，本页结论供参考。
          </div>
        </div>

        <div class="card">
          <h3>检验依据与说明</h3>
          <div style="font-size:12px; color:var(--ink-soft); line-height:1.8">
            <p>· <b>数字签名</b>：锁定内容与身份——签名者以私钥对文档摘要签名，验证者以公钥验签，
            确保内容未被篡改、签名身份可追溯。</p>
            <p>· <b>可信时间戳（TSA）</b>：锁定时间——签名值的哈希发送给时间戳机构，TSA 与权威时间源绑定后
            以私钥签名，生成 RFC 3161 时间戳令牌附加到原签名，密码学证明"该签名在某时间点已经存在"。</p>
            <p>· <b>PAdES B-T</b>：PDF 基础签名 + 可信时间戳，构成内容、身份、时间三重锁定；
            B-LT 另含完整验证数据（DSS）。</p>
            <p>· <b>无独立时间戳</b>：阅读器将签名内嵌时间（/M、signingTime）视为「未经验证」，不可全信。</p>
            <p>· 依据 SF/T 0138—2023 5.2.3/5.2.4/7：应获取签名笔迹元数据、计算完整性校验值并记录，
            电子数据真实性检验可判断是否经过事后修改。</p>
          </div>
        </div>
      </main>
      <aside class="sidebar">
        <div class="card">
          <h3>适用场景</h3>
          <div style="font-size:12px; color:var(--ink-soft); line-height:1.8">
            <p>· 电子劳动合同——法规明确要求可靠的电子签名附带可信时间戳</p>
            <p>· 电子借条/欠条、电子合同签署时间争议</p>
            <p>· PDF 签名时间主张的可信性核查</p>
            <p>· 鉴定委托前的电子签名材料梳理</p>
          </div>
        </div>
        <div class="card">
          <h3>手写电子签名笔迹</h3>
          <div style="font-size:12px; color:var(--ink-soft); line-height:1.8">
            <p>若争议焦点是<b>签名笔迹是否同一人所写</b>（而非签名时间），请切换到
            「手写笔迹比对」页上传签名图片进行特征比对。</p>
            <p>手写电子签名笔迹的<b>动态特征</b>（书写压力、速度、签名时长、执笔角度）
            需数据序列形式的原始签名数据；图片输入仅能比对形态特征。</p>
          </div>
        </div>
      </aside>
    </div>
    </template>

    <footer class="foot">
      笔鉴——笔迹比对智能分析助手 · 开源算法组件：OpenCV / scikit-image / NumPy ·
      本分析不构成司法鉴定意见 · AI 生成内容已标注
    </footer>
  </div>
</template>

<script setup>
import { computed, ref } from 'vue'
import { compare, exportDocx, fileToDataURL, health, listRuns, loadRun, loadSamples, reinclude, reviewPackage, reviewSave, tsaCheck } from './api.js'

const page = ref('hand')
const pdfName = ref('')
const pdfData = ref('')
const pdfSize = ref(0)
const overPdf = ref(false)
const tsaBusy = ref(false)
const tsaLogs = ref([])
const tsa = ref(null)

const dark = ref(localStorage.getItem('biyjian-theme') === 'dark')
const mode = ref('…')
const questioned = ref([])
const samples = ref([])
const scenario = ref('')
const busy = ref(false)
const logs = ref([])
const result = ref(null)
const overQ = ref(false)
const overS = ref(false)
const runs = ref([])
const reviews = ref({})
const reviewMsg = ref('')
const reviewBusy = ref(false)
const includeBusy = ref(false)

const MAX_QUES = 5
const MAX_SAMPLES = 500

const modeLabel = computed(() => mode.value === 'mock' ? '离线演示模式' : '视觉模型已接入')

function toggleTheme() {
  dark.value = !dark.value
  document.documentElement.setAttribute('data-theme', dark.value ? 'dark' : '')
  localStorage.setItem('biyjian-theme', dark.value ? 'dark' : 'light')
}
if (dark.value) document.documentElement.setAttribute('data-theme', 'dark')

health().then((j) => { mode.value = j.mode || 'api' }).catch(() => { mode.value = 'api' })

function thumbUrl(item) {
  return 'data:image/png;base64,' + item.data
}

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

function onPick(e, target) {
  addFiles([...(e.target.files || [])], target)
  e.target.value = ''
}

function onDrop(e, target) {
  overQ.value = overS.value = false
  addFiles([...(e.dataTransfer.files || [])], target)
}

async function onPdfPick(e) {
  const f = (e.target.files || [])[0]
  e.target.value = ''
  if (f) await setPdf(f)
}

async function onPdfDrop(e) {
  overPdf.value = false
  const f = (e.dataTransfer.files || [])[0]
  if (f) await setPdf(f)
}

async function setPdf(f) {
  if (!/pdf$/i.test(f.type || '') && !/\.pdf$/i.test(f.name || '')) {
    alert('请上传 PDF 文件'); return
  }
  if (f.size > 30 * 1024 * 1024) {
    alert('PDF 超过 30MB 上限'); return
  }
  const item = await fileToDataURL(f)
  pdfName.value = f.name
  pdfData.value = item.data
  pdfSize.value = f.size
  tsa.value = null
  tsaLogs.value = []
}

function clearPdf() {
  pdfName.value = ''
  pdfData.value = ''
  pdfSize.value = 0
  tsa.value = null
  tsaLogs.value = []
}

function tsaTone(verdict) {
  if ((verdict || '').includes('不通过')) return 'tone-red'
  if ((verdict || '').includes('已附加')) return 'tone-green'
  if ((verdict || '').includes('未附加')) return 'tone-amber'
  return 'tone-plain'
}

function tsaIntegrityTone(v) {
  if (v === '通过') return 'tone-green'
  if (v === '不通过') return 'tone-red'
  if (v === '部分无法验证') return 'tone-amber'
  return 'tone-plain'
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

const canRun = computed(() => questioned.value.length > 0 && samples.value.length > 0)

function log(s) { logs.value.push(s) }

async function runCompare() {
  busy.value = true
  result.value = null
  logs.value = []
  try {
    log('上传材料预处理中…')
    log('开源算法量化比对（检材×样本全量交叉，ORB/SSIM/HOG/Hu矩/投影）…')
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

const VERDICTS = ['高度相似', '存疑', '字迹潦草']
const REVIEW_ORDER = ['高度相似', '存疑', '字迹潦草', '不可识别']

function reviewTags(r) {
  const counts = r.review_counts || {}
  return REVIEW_ORDER.concat(Object.keys(counts).filter((k) => !REVIEW_ORDER.includes(k)))
    .filter((k) => counts[k])
    .map((k) => ({ label: k, n: counts[k] }))
}

function reviewTone(v) {
  if (v === '高度相似') return 'tone-green'
  if (v === '存疑' || v === '字迹潦草') return 'tone-amber'
  if (v === '不可识别') return 'tone-red'
  return 'tone-plain'
}

function pairKeyOf(qi, p) {
  return `q${qi}-s${p.sample_index}`
}

function reviewOf(qi, p) {
  const key = pairKeyOf(qi, p)
  if (!reviews.value[key]) reviews.value[key] = { verdict: '', reason: '' }
  return reviews.value[key]
}

function toggleInclude(qi, e, ev) {
  const r = reviewOf(qi, e)
  if (ev.target.checked) {
    r.verdict = '建议纳入比对'
    if (!r.reason) r.reason = ''
  } else {
    r.verdict = ''
    r.reason = ''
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

function includeCount() {
  return includePairs().length
}

async function doReinclude() {
  const pairs = includePairs()
  if (!pairs.length) { reviewMsg.value = '请先在筛除样本中勾选「建议纳入比对」'; return }
  const noReason = pairs.filter((p) => !p.reason)
  if (noReason.length) { reviewMsg.value = '「建议纳入比对」必须填写理由'; return }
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

function aiPairsOf(q) {
  return (q.top_pairs || []).filter((p) => p.ai_review)
}

function invalidCount(q) {
  return (q.algo_rank || []).filter((r) => r.usable === false).length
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

function excludedCount() {
  return (result.value?.questioned || []).reduce((n, q) => n + excludedOf(q).length, 0)
}

function sampleThumb(e) {
  const idx = e.sample_index
  const live = (samples.value || [])[idx]
  const hist = (result.value?.images?.samples || [])[idx]
  const raw = (hist && hist.data) || (live && live.data)
  if (!raw) return ''
  if (raw.startsWith('/9j/')) return 'data:image/jpeg;base64,' + raw
  if (raw.startsWith('iVBOR')) return 'data:image/png;base64,' + raw
  return 'data:image/png;base64,' + raw
}

function humanPairsOf(q) {
  return (q.top_pairs || []).filter((p) => !p.ai_review)
}

function humanPairCount() {
  return (result.value?.questioned || []).reduce(
    (n, q) => n + humanPairsOf(q).length, 0)
}

function aiPairCount() {
  return (result.value?.questioned || []).reduce(
    (n, q) => n + aiPairsOf(q).length, 0)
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
    for (const p of humanPairsOf(q)) {
      map[pairKeyOf(qi, p)] = { verdict: '', reason: '' }
    }
    for (const e of excludedOf(q)) {
      map[pairKeyOf(qi, e)] = { verdict: '', reason: '' }
    }
  }
  const saved = archived?.reviews || {}
  for (const [k, v] of Object.entries(saved)) {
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
      legacy: !(r.questioned || []).some(q => q && q.assessment),
      suggestion: r.suggestion,
      questioned: r.questioned || [],
      report: j.report,
      images: j.images,
      package: j.package,
    }
    initReviews(j.review)
    reviewMsg.value = j.review ? '已载入历史复审记录，可修改后重新提交' : ''
    log(`已载入 ${j.created_at || runId} 的分析记录与图片`)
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

loadRuns()

function tone(r) {
  if (r === '基本符合') return 'tone-green'
  if (r === '稍有差异') return 'tone-amber'
  if (r === '差异显著' || r === '差异明显') return 'tone-red'
  return 'tone-plain'
}

function sampleCaveat(res) {
  const qs = (res && res.questioned) || []
  const hit = qs.find(q => (q.assessment || {}).sample_caveat)
  return hit ? hit.assessment.sample_caveat : ''
}

function agreeText(q) {
  const s = (q.assessment || {}).agree_share || {}
  if (!s.n_all) return ''
  return `${s.n_ok}/${s.n_all} 项（权重占比 ${Math.round((s.weight_share || 0) * 100)}%）`
}

function gateOf(res) {
  const qs = (res && res.questioned) || []
  const hit = qs.find(q => (q.assessment || {}).status === 'insufficient')
  return hit ? hit.assessment : null
}

function renderMd(md) {
  let h = md
    .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
    .replace(/^### (.+)$/gm, '<h3>$1</h3>')
    .replace(/^## (.+)$/gm, '<h3>$1</h3>')
    .replace(/^# (.+)$/gm, '<h3>$1</h3>')
    .replace(/\*\*(.+?)\*\*/g, '<b>$1</b>')
    .replace(/^&gt; (.+)$/gm, '<blockquote>$1</blockquote>')
    .replace(/^- (.+)$/gm, '<p>· $1</p>')
    .replace(/^\d+\. (.+)$/gm, '<p>$1</p>')
    .replace(/\n\n/g, '</p><p>')
    .replace(/\n/g, '<br>')
  return '<p>' + h + '</p>'
}
</script>
