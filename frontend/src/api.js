const json = (r) => {
  if (!r.ok) return r.json().then((j) => { throw new Error(j.error || ('HTTP ' + r.status)) })
  return r.json().then((j) => {
    if (j && j.error) throw new Error(j.error)
    return j
  })
}

export const health = () => fetch('/api/health').then(json)

export const loadSamples = () => fetch('/api/sample').then(json)

export const compare = (payload) =>
  fetch('/api/compare', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  }).then(json)

export const reinclude = (payload) =>
  fetch('/api/reinclude', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  }).then(json)

export const tsaCheck = (payload) =>
  fetch('/api/tsa', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  }).then(json)

export const exportDocx = (report, title) =>
  fetch('/api/export', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ report, title }),
  }).then((r) => {
    if (!r.ok) return r.json().then((j) => { throw new Error(j.error || '导出失败') })
    return r.blob()
  })

export const listRuns = () => fetch('/api/runs').then(json)

export const loadRun = (runId) =>
  fetch('/api/run?run_id=' + encodeURIComponent(runId)).then(json)

export const reviewSave = (payload) =>
  fetch('/api/review', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  }).then(json)

export const reviewPackage = (runId) =>
  fetch('/api/review-package?run_id=' + encodeURIComponent(runId)).then((r) => {
    if (!r.ok) return r.json().then((j) => { throw new Error(j.error || ('HTTP ' + r.status)) })
    return r.blob()
  })

export function fileToDataURL(file) {
  return new Promise((resolve, reject) => {
    const fr = new FileReader()
    fr.onload = () => {
      const s = String(fr.result || '')
      resolve({ filename: file.name, data: s.includes(',') ? s.split(',')[1] : s })
    }
    fr.onerror = () => reject(new Error('读取文件失败'))
    fr.readAsDataURL(file)
  })
}
