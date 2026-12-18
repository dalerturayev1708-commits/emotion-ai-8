import { Camera, Cpu, RotateCcw, Save, Server, ShieldCheck } from 'lucide-react'
import { useEffect, useState } from 'react'
import { Alert, Badge, Card, Field, Toggle } from '../components/ui'
import { LIVE_DEFAULTS, useLive } from '../context/LiveSession'
import { useToast } from '../context/Toast'
import { api, getBackendUrl, setBackendUrl } from '../services/api'

export default function Settings({ health, backendOk }) {
  const toast = useToast()
  const live = useLive()
  const { settings: ls, updateSettings } = live
  const [backend, setBackend] = useState(null)
  const [defaults, setDefaults] = useState(null)
  const [url, setUrl] = useState(getBackendUrl())
  const [saving, setSaving] = useState(false)

  useEffect(() => {
    api
      .settings()
      .then((d) => {
        setBackend(d.settings)
        setDefaults(d.defaults)
      })
      .catch(() => {})
  }, [backendOk])

  const set = (patch) => setBackend((b) => ({ ...b, ...patch }))

  const save = async () => {
    setSaving(true)
    try {
      const d = await api.saveSettings(backend)
      setBackend(d.settings)
      toast('Backend settings saved', 'ok')
    } catch (e) {
      toast(e.message, 'err')
    } finally {
      setSaving(false)
    }
  }

  const reload = async () => {
    try {
      const r = await api.reloadModel()
      toast(r.loaded ? 'Model reloaded' : 'No trained model to load', r.loaded ? 'ok' : 'info')
    } catch (e) {
      toast(e.message, 'err')
    }
  }

  return (
    <>
      <div className="page-head">
        <div>
          <div className="eyebrow">Configuration</div>
          <h1 className="page-title">Settings</h1>
          <div className="page-sub">Live-view options are stored in this browser. Detection options are stored by the backend.</div>
        </div>
      </div>

      <div className="grid g-2">
        <Card title="Backend connection" icon={Server}>
          <div className="stack" style={{ gap: 12 }}>
            <div className="row-wrap">
              <Badge tone={backendOk ? 'ok' : 'err'}>{backendOk ? 'connected' : 'offline'}</Badge>
              {health && (
                <>
                  <Badge>Python {health.python}</Badge>
                  <Badge>TensorFlow {health.tensorflow || 'loading…'}</Badge>
                  <Badge tone={health.model_loaded ? 'ok' : 'warn'}>{health.model_loaded ? 'model loaded' : 'no model'}</Badge>
                  <Badge tone="cyan">detector: {health.detector?.name || '—'}</Badge>
                </>
              )}
            </div>
            {health?.detector?.note && <Alert tone="warn">{health.detector.note}</Alert>}
            {health?.model_error && <Alert tone="err">Model failed to load: {health.model_error}</Alert>}
            <Field label="Backend URL" hint="Leave empty to use the same origin (Vite proxy in development, FastAPI in production).">
              <input className="input" placeholder="http://127.0.0.1:8000" value={url} onChange={(e) => setUrl(e.target.value)} />
            </Field>
            <div className="row">
              <button
                className="btn"
                onClick={() => {
                  setBackendUrl(url)
                  window.location.reload()
                }}
              >
                Apply & reload
              </button>
              <button className="btn ghost" onClick={reload}>
                <RotateCcw size={15} /> Reload model from disk
              </button>
            </div>
          </div>
        </Card>

        <Card title="Live detection" icon={Camera} actions={<button className="btn ghost sm" onClick={() => updateSettings(LIVE_DEFAULTS)}>Defaults</button>}>
          <div className="grid g-2" style={{ gap: 14 }}>
            <Field label={`Smoothing ${ls.smoothing.toFixed(2)}`} hint="EMA of probabilities (0 = raw)">
              <input className="range" type="range" min={0} max={0.9} step={0.05} value={ls.smoothing} onChange={(e) => updateSettings({ smoothing: Number(e.target.value) })} />
            </Field>
            <Field label={`Max frame rate ${ls.maxFps} FPS`} hint="Upper bound; actual FPS depends on the CPU">
              <input className="range" type="range" min={2} max={30} value={ls.maxFps} onChange={(e) => updateSettings({ maxFps: Number(e.target.value) })} />
            </Field>
            <Field label="Frame width sent to backend">
              <select className="select" value={ls.captureWidth} onChange={(e) => updateSettings({ captureWidth: Number(e.target.value) })}>
                {[480, 640, 800, 960].map((w) => (
                  <option key={w} value={w}>
                    {w}px
                  </option>
                ))}
              </select>
            </Field>
            <Field label={`JPEG quality ${ls.jpegQuality.toFixed(2)}`}>
              <input className="range" type="range" min={0.5} max={0.95} step={0.05} value={ls.jpegQuality} onChange={(e) => updateSettings({ jpegQuality: Number(e.target.value) })} />
            </Field>
            <Field label={`Show "uncertain" below ${Math.round(ls.uncertainBelow * 100)}%`} hint="Low top probability is labelled as uncertain">
              <input className="range" type="range" min={0.15} max={0.7} step={0.05} value={ls.uncertainBelow} onChange={(e) => updateSettings({ uncertainBelow: Number(e.target.value) })} />
            </Field>
            <div style={{ alignSelf: 'center' }}>
              <Toggle checked={ls.mirror} onChange={(v) => updateSettings({ mirror: v })} label="Mirror camera view" />
            </div>
          </div>
        </Card>
      </div>

      {backend && (
        <div className="mt">
          <Card title="Face detection & models" icon={Cpu}>
            <div className="grid g-2" style={{ gap: 14 }}>
              <Field label="Face detector">
                <select className="select" value={backend.face_detector} onChange={(e) => set({ face_detector: e.target.value })}>
                  <option value="auto">Auto (MediaPipe, fallback OpenCV)</option>
                  <option value="mediapipe">MediaPipe BlazeFace</option>
                  <option value="opencv">OpenCV Haar cascade</option>
                </select>
              </Field>
              <Field label={`Face margin ${Math.round(backend.face_margin * 100)}%`} hint="Context around the face box (applies to new training runs)">
                <input className="range" type="range" min={0} max={0.6} step={0.05} value={backend.face_margin} onChange={(e) => set({ face_margin: Number(e.target.value) })} />
              </Field>
              <Field label={`Min face confidence ${backend.min_face_confidence.toFixed(2)}`}>
                <input className="range" type="range" min={0.2} max={0.9} step={0.05} value={backend.min_face_confidence} onChange={(e) => set({ min_face_confidence: Number(e.target.value) })} />
              </Field>
              <div style={{ alignSelf: 'center' }}>
                <Toggle checked={backend.auto_promote} onChange={(v) => set({ auto_promote: v })} label="Auto-activate the best model after training" />
              </div>
            </div>
            <div className="row mt">
              <button className="btn primary" onClick={save} disabled={saving}>
                <Save size={15} /> Save backend settings
              </button>
              <button className="btn ghost" onClick={() => defaults && setBackend(defaults)}>
                Restore defaults
              </button>
            </div>
          </Card>
        </div>
      )}

      <Card className="mt" title="Privacy & ethics" icon={ShieldCheck}>
        <ul className="muted" style={{ margin: 0, paddingLeft: 18, lineHeight: 1.8 }}>
          <li>Webcam frames are analysed in memory and discarded — the app never records or stores camera images.</li>
          <li>The training photos are private: they stay on this computer and cannot be opened from this website.</li>
          <li>Predictions describe visible facial expressions, which do not reliably reveal what someone feels. Do not use the system to judge people.</li>
        </ul>
      </Card>
    </>
  )
}
