/* 展示层辅助：Markdown 渲染、评级色签、base64 图源 */

export function renderMd(md) {
  const esc = String(md || '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')

  const lines = esc.split('\n')
  const out = []
  let table = []
  let list = []

  const flushTable = () => {
    if (!table.length) return
    const rows = table.filter((r) => !/^\|[\s:|-]+\|$/.test(r.replace(/\s/g, '')))
    const html = rows
      .map((r, i) => {
        const cells = r.split('|').slice(1, -1).map((c) => c.trim())
        const tag = i === 0 ? 'th' : 'td'
        return '<tr>' + cells.map((c) => `<${tag}>${c}</${tag}>`).join('') + '</tr>'
      })
      .join('')
    out.push(`<table>${html}</table>`)
    table = []
  }
  const flushList = () => {
    if (!list.length) return
    out.push('<ul>' + list.map((li) => `<li>${li}</li>`).join('') + '</ul>')
    list = []
  }

  for (const raw of lines) {
    const line = raw.trimEnd()
    if (/^\|.*\|$/.test(line.trim())) {
      flushList()
      table.push(line.trim())
      continue
    }
    flushTable()
    if (/^#{1,6}\s/.test(line)) {
      flushList()
      out.push(`<h3>${line.replace(/^#{1,6}\s/, '')}</h3>`)
    } else if (/^&gt;\s?/.test(line)) {
      flushList()
      out.push(`<blockquote>${line.replace(/^&gt;\s?/, '')}</blockquote>`)
    } else if (/^[-*]\s+/.test(line)) {
      list.push(line.replace(/^[-*]\s+/, ''))
    } else if (/^\d+\.\s+/.test(line)) {
      list.push(line.replace(/^\d+\.\s+/, ''))
    } else if (!line.trim()) {
      flushList()
    } else {
      flushList()
      out.push(`<p>${line}</p>`)
    }
  }
  flushTable()
  flushList()
  return out
    .join('')
    .replace(/\*\*(.+?)\*\*/g, '<b>$1</b>')
}

export function ratingTone(r) {
  if (r === '基本符合') return 'green'
  if (r === '稍有差异') return 'amber'
  if (r === '差异显著' || r === '差异明显') return 'red'
  return 'plain'
}

export function reviewTone(v) {
  if (v === '高度相似') return 'green'
  if (v === '存疑' || v === '字迹潦草') return 'amber'
  if (v === '不可识别') return 'red'
  return 'plain'
}

export function toneByPrefix(t) {
  if ((t || '').includes('不通过')) return 'red'
  if ((t || '').includes('已附加') || t === '通过') return 'green'
  if ((t || '').includes('未附加') || t === '部分无法验证') return 'amber'
  return 'plain'
}

export function dataUrl(raw) {
  if (!raw) return ''
  if (raw.startsWith('/9j/')) return 'data:image/jpeg;base64,' + raw
  return 'data:image/png;base64,' + raw
}
