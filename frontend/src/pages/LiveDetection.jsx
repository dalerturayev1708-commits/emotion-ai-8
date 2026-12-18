import { Activity, Camera, CameraOff, Cpu, FlipHorizontal, MonitorPlay, Timer, Waves } from 'lucide-react'
import { useMemo } from 'react'
import CameraView from '../components/CameraView'
import ExpressionHero from '../components/ExpressionHero'
import ProbabilityBars from '../components/ProbabilityBars'
import ProbabilityStream from '../components/ProbabilityStream'
import ReactionPanel from '../components/ReactionPanel'
import { Alert, Badge, Card, Field, Toggle } from '../components/ui'
import { useLive } from '../context/LiveSession'
import { navigate } from '../hooks/useHashRoute'
import { pct } from '../services/format'

export function CameraControls({ compact = false }) {
  const live = useLive()
  const { devices, settings, selectDevice, start, stop, running, status } = live
  return (
    <div className="row-wrap">
      {devices.length > 1 && (
        <select className="select" style={{ width: compact ? 200 : 260 }} value={settings.deviceId} onChange={(e) => selectDevice(e.target.value)} title="Camera">
          <option value="">Default camera</option>
          {devices.map((d, i) => (
            <option key={d.deviceId || i} value={d.deviceId}>
              {d.label || `Camera ${i + 1}`}
            </option>
          ))}
        </select>
      )}
      {running ? (
        <button className="btn danger" onClick={stop}>
          <CameraOff size={16} /> STOP CAMERA
        </button>
      ) : (
        <button className="btn primary" onClick={() => start()} disabled={status === 'starting'}>
          <Camera size={16} /> START CAMERA
        </button>
      )}
    </div>
  )
}

export default function LiveDetection() {
  const live = useLive()
  const { latest, settings, updateSettings, history, tick, fps, hello, error, running, status } = live

  const stats = useMemo(() => {
    const recent = history.slice(-300)
    const withFace = recent.filter((h) => h.face).length
    return { frames: history.length, faceRate: recent.length ? withFace / recent.length : null }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [tick])

  const cameraState = status === 'running' ? 'Running' : status === 'starting' ? 'Starting…' : status === 'error' ? 'Error' : 'Off'

  return (
    <>
      <div className="page-head">
        <div>
          <div className="eyebrow">Main feature</div>
          <h1 className="page-title">Live Detection</h1>
          <div className="page-sub">
            Webcam → face detection → 224×224 face crop → CNN → 8 calibrated probabilities, updated continuously. Frames are processed in memory and never
            stored.
          </div>
        </div>
        <div className="head-actions">
          <CameraControls />
          <button className="btn ghost" onClick={() => navigate('demo')}>
            <MonitorPlay size={16} /> Demo Mode
          </button>
        </div>
      </div>

      {error && running && (
        <div style={{ marginBottom: 16 }}>
          <Alert tone="warn">{error}</Alert>
        </div>
      )}
      {hello && !hello.model_loaded && (
        <div style={{ marginBottom: 16 }}>
          <Alert tone="warn" title="No trained model yet.">
            Face detection works, but expression probabilities appear only after you train a model (Model Training page).
          </Alert>
        </div>
      )}

      <div className="grid g-3">
        <div className="span-2 stack">
          <CameraView onStart={() => live.start()} />
          <Card>
            <div className="row-wrap" style={{ gap: 24 }}>
              <Toggle checked={settings.mirror} onChange={(v) => updateSettings({ mirror: v })} label={<span className="row" style={{ gap: 6 }}><FlipHorizontal size={15} /> Mirror view</span>} />
              <div style={{ flex: 1, minWidth: 220 }}>
                <Field label={`Smoothing: ${settings.smoothing.toFixed(2)}`} hint="Exponential moving average of probabilities. 0 = raw model output; higher = steadier bars.">
                  <input className="range" type="range" min={0} max={0.9} step={0.05} value={settings.smoothing} onChange={(e) => updateSettings({ smoothing: Number(e.target.value) })} />
                </Field>
              </div>
              <div style={{ width: 200 }}>
                <Field label={`Max frame rate: ${settings.maxFps} FPS`}>
                  <input className="range" type="range" min={2} max={30} step={1} value={settings.maxFps} onChange={(e) => updateSettings({ maxFps: Number(e.target.value) })} />
                </Field>
              </div>
            </div>
          </Card>
          <ReactionPanel />
        </div>

        <div className="stack">
          <Card glow>
            <ExpressionHero latest={latest} running={running} uncertainBelow={settings.uncertainBelow} />
          </Card>
          <Card title="Expression probabilities" sub="Estimated by the CNN · sums to 100%" icon={Activity}>
            <ProbabilityBars probs={latest?.probs || null} />
          </Card>
        </div>
      </div>

      <div className="grid g-3 mt">
        <Card className="span-2" title="Real-time probability stream" sub="Last 20 seconds · click a legend item to hide it" icon={Waves}>
          <ProbabilityStream history={history} tick={tick} seconds={20} height={240} />
        </Card>
        <Card title="Session telemetry" icon={Cpu}>
          <dl className="kv">
            <dt>Camera</dt>
            <dd>
              <Badge tone={status === 'running' ? 'ok' : status === 'error' ? 'err' : ''}>{cameraState}</Badge>
            </dd>
            <dt>Throughput</dt>
            <dd>{fps.toFixed(1)} FPS</dd>
            <dt>Latency</dt>
            <dd>
              {latest?.timing_ms
                ? `${Math.round(latest.timing_ms.total)} ms (detect ${Math.round(latest.timing_ms.detect)} · CNN ${Math.round(latest.timing_ms.infer)})`
                : '—'}
            </dd>
            <dt>Face detector</dt>
            <dd>{hello?.detector === 'mediapipe' ? 'MediaPipe BlazeFace' : hello?.detector === 'opencv' ? 'OpenCV Haar cascade' : '—'}</dd>
            <dt>Faces in frame</dt>
            <dd>{latest ? latest.faces : '—'}</dd>
            <dt>Face visible</dt>
            <dd>{stats.faceRate === null ? '—' : pct(stats.faceRate, 0)} of recent frames</dd>
            <dt>Frames analysed</dt>
            <dd>{stats.frames.toLocaleString()}</dd>
            <dt>Model</dt>
            <dd>{hello?.model ? `${hello.model.architecture_label}` : hello ? 'not trained' : '—'}</dd>
            <dt>Calibration</dt>
            <dd>{hello?.model_loaded ? `temperature ${hello.temperature}` : '—'}</dd>
          </dl>
          <div className="small dim mt row" style={{ gap: 6 }}>
            <Timer size={13} /> Percentages are model estimates of the visible expression, not a measure of feelings.
          </div>
        </Card>
      </div>
    </>
  )
}
