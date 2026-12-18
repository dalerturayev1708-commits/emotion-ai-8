import { Info, LogOut, Maximize2, Minimize2, Smile } from 'lucide-react'
import { useEffect, useState } from 'react'
import CameraView from '../components/CameraView'
import ExpressionHero from '../components/ExpressionHero'
import ProbabilityBars from '../components/ProbabilityBars'
import ProbabilityStream from '../components/ProbabilityStream'
import ReactionPanel from '../components/ReactionPanel'
import { Badge, Card } from '../components/ui'
import { useLive } from '../context/LiveSession'
import { useReactions } from '../context/Reactions'
import { navigate } from '../hooks/useHashRoute'
import { usePolling } from '../hooks/usePolling'
import { api } from '../services/api'
import { num, pct } from '../services/format'
import { CameraControls } from './LiveDetection'

function FootStat({ label, value, note }) {
  return (
    <div className="card stat">
      <span className="stat-label">{label}</span>
      <div className="stat-value">{value}</div>
      {note && <div className="stat-note">{note}</div>}
    </div>
  )
}

export default function DemoMode() {
  const live = useLive()
  const { latest, history, tick, fps, settings, running } = live
  const reactionsOn = useReactions()?.settings.enabled
  const { data } = usePolling(api.overview, 15000)
  const [full, setFull] = useState(!!document.fullscreenElement)

  useEffect(() => {
    const on = () => setFull(!!document.fullscreenElement)
    document.addEventListener('fullscreenchange', on)
    return () => document.removeEventListener('fullscreenchange', on)
  }, [])

  const toggleFull = () => (document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen?.())
  const model = data?.model
  const m = data?.evaluation?.metrics

  return (
    <div className="demo">
      <div className="demo-top">
        <div className="brand-logo">
          <Smile size={22} color="#fff" />
        </div>
        <div>
          <div className="demo-title">
            EMOTION <span>AI 8</span>
          </div>
          <div className="small dim">Real-time facial expression recognition</div>
        </div>
        {running && (
          <Badge tone="ok">
            <i className="dot live" /> LIVE
          </Badge>
        )}
        <span className="spacer" />
        <CameraControls compact />
        <button className="btn ghost" onClick={toggleFull} title="Fullscreen">
          {full ? <Minimize2 size={16} /> : <Maximize2 size={16} />}
        </button>
        <button className="btn ghost" onClick={() => navigate('overview')} title="Exit demo mode">
          <LogOut size={16} /> Exit
        </button>
      </div>

      <div className="demo-grid">
        <CameraView onStart={() => live.start()} />
        <div className="stack">
          <Card glow className="demo-hero">
            <ExpressionHero latest={latest} running={running} uncertainBelow={settings.uncertainBelow} />
          </Card>
          <Card style={{ flex: 1 }}>
            <ProbabilityBars probs={latest?.probs || null} big={!reactionsOn} />
          </Card>
          <ReactionPanel demo />
        </div>
      </div>

      <Card title="Live probability stream" sub="Last 30 seconds">
        <ProbabilityStream history={history} tick={tick} seconds={30} height={190} />
      </Card>

      <div className="demo-foot">
        <FootStat label="Model" value={<span style={{ fontSize: 20 }}>{model ? model.architecture_label.split(' (')[0] : 'Not trained'}</span>} note={model ? `${num(model.params)} parameters · ${model.image_size}px input` : 'Train in the dashboard'} />
        <FootStat label="Test accuracy" value={m ? pct(m.accuracy) : '—'} note={m ? `held-out ${data.evaluation.evaluated_on} set` : 'after evaluation'} />
        <FootStat label="Macro F1-score" value={m ? pct(m.macro.f1) : '—'} note={m ? `precision ${pct(m.macro.precision)} · recall ${pct(m.macro.recall)}` : 'after evaluation'} />
        <FootStat label="Speed" value={`${fps.toFixed(1)} FPS`} note={latest?.timing_ms ? `${Math.round(latest.timing_ms.total)} ms per frame on CPU` : 'camera off'} />
      </div>

      <div className="disclaimer">
        <Info size={14} /> Predictions are estimates of visible facial expressions, not of what a person feels. Camera frames are never stored.
      </div>
    </div>
  )
}
