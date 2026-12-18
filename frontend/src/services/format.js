export const pct = (v, digits = 1) => (v === null || v === undefined || Number.isNaN(v) ? '—' : `${(v * 100).toFixed(digits)}%`)
export const num = (v) => (v === null || v === undefined ? '—' : Number(v).toLocaleString())
export const fixed = (v, d = 3) => (v === null || v === undefined || Number.isNaN(v) ? '—' : Number(v).toFixed(d))

export function bytes(n) {
  if (!n) return '0 B'
  const u = ['B', 'KB', 'MB', 'GB']
  const i = Math.min(Math.floor(Math.log(n) / Math.log(1024)), u.length - 1)
  return `${(n / 1024 ** i).toFixed(i ? 1 : 0)} ${u[i]}`
}

export function ago(iso) {
  if (!iso) return '—'
  const s = (Date.now() - new Date(iso).getTime()) / 1000
  if (s < 60) return 'just now'
  if (s < 3600) return `${Math.floor(s / 60)} min ago`
  if (s < 86400) return `${Math.floor(s / 3600)} h ago`
  return new Date(iso).toLocaleDateString()
}

export function duration(sec) {
  if (sec === null || sec === undefined) return '—'
  const m = Math.floor(sec / 60)
  const s = Math.round(sec % 60)
  if (m >= 60) return `${Math.floor(m / 60)}h ${m % 60}m`
  return m ? `${m}m ${s}s` : `${s}s`
}

export function confidenceLevel(prob, margin) {
  if (prob === null || prob === undefined) return { level: 'none', label: 'No prediction' }
  if (prob >= 0.6 && (margin ?? 1) >= 0.25) return { level: 'high', label: 'High confidence' }
  if (prob >= 0.4) return { level: 'medium', label: 'Medium confidence' }
  return { level: 'low', label: 'Low confidence — uncertain' }
}
