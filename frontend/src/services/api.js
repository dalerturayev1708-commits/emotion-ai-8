// REST + WebSocket client for the FastAPI backend.
// By default the app uses relative URLs (Vite proxies /api and /ws to :8000, and
// the production build is served by FastAPI itself). A custom backend URL can be
// set on the Settings page.

const KEY = 'emotion8.backendUrl'

export function getBackendUrl() {
  return (localStorage.getItem(KEY) || '').replace(/\/+$/, '')
}

export function setBackendUrl(url) {
  if (url) localStorage.setItem(KEY, url.trim())
  else localStorage.removeItem(KEY)
}

export function apiUrl(path) {
  return `${getBackendUrl()}${path}`
}

export function wsUrl(path) {
  const base = getBackendUrl()
  if (base) return base.replace(/^http/, 'ws') + path
  const proto = window.location.protocol === 'https:' ? 'wss' : 'ws'
  return `${proto}://${window.location.host}${path}`
}

export class ApiError extends Error {
  constructor(message, status) {
    super(message)
    this.status = status
  }
}

async function request(method, path, body) {
  let res
  try {
    res = await fetch(apiUrl(path), {
      method,
      headers: body !== undefined ? { 'Content-Type': 'application/json' } : undefined,
      body: body !== undefined ? JSON.stringify(body) : undefined,
    })
  } catch {
    throw new ApiError('Backend is not reachable. Start it with: uvicorn main:app --port 8000', 0)
  }
  const text = await res.text()
  let data = null
  try {
    data = text ? JSON.parse(text) : null
  } catch {
    data = text
  }
  if (!res.ok) {
    const detail = data && typeof data === 'object' ? data.detail : data
    throw new ApiError(typeof detail === 'string' ? detail : `Request failed (${res.status})`, res.status)
  }
  return data
}

export const api = {
  health: () => request('GET', '/api/health'),
  overview: () => request('GET', '/api/overview'),
  settings: () => request('GET', '/api/settings'),
  saveSettings: (values) => request('PUT', '/api/settings', values),

  trainingOptions: () => request('GET', '/api/training/options'),
  startTraining: (cfg) => request('POST', '/api/training/start', cfg),
  stopTraining: () => request('POST', '/api/training/stop'),
  trainingStatus: () => request('GET', '/api/training/status'),

  model: () => request('GET', '/api/model'),
  reloadModel: () => request('POST', '/api/model/reload'),
  runs: () => request('GET', '/api/runs'),
  run: (id) => request('GET', `/api/runs/${encodeURIComponent(id)}`),
  promoteRun: (id) => request('POST', `/api/runs/${encodeURIComponent(id)}/promote`),
  evaluateRun: (id) => request('POST', `/api/runs/${encodeURIComponent(id)}/evaluate`),
  deleteRun: (id) => request('DELETE', `/api/runs/${encodeURIComponent(id)}`),

  reactions: () => request('GET', '/api/reactions'),
}
