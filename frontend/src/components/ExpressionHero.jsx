import { classOf } from '../services/classes'
import { confidenceLevel } from '../services/format'

// Big "current expression" readout with an honest confidence indicator.
export default function ExpressionHero({ latest, uncertainBelow = 0.35, running }) {
  const top = latest?.top
  const c = top ? classOf(top.key) : null
  const conf = confidenceLevel(top?.prob, latest?.margin)
  const uncertain = top && top.prob < uncertainBelow

  let title = 'Waiting'
  let subtitle = running ? 'Starting analysis…' : 'Start the camera to begin'
  if (latest) {
    if (latest.status === 'no_face') {
      title = 'No face'
      subtitle = 'NO FACE DETECTED — look at the camera'
    } else if (latest.status === 'no_model') {
      title = 'No model'
      subtitle = 'Face found, but no trained model yet — train one first'
    } else if (c) {
      title = c.en
      subtitle = uncertain ? `${c.uz} · uncertain (low confidence)` : c.uz
    }
  }

  return (
    <div className="hero-expr">
      <div
        className="hero-emoji"
        style={{
          background: c ? `${c.color}22` : 'rgba(148,163,220,0.06)',
          boxShadow: c ? `0 0 40px -8px ${c.color}` : 'none',
          borderColor: c ? `${c.color}66` : undefined,
        }}
      >
        {c ? c.emoji : latest?.status === 'no_face' ? '∅' : '·'}
      </div>
      <div style={{ minWidth: 0 }}>
        <div className="eyebrow" style={{ marginBottom: 8 }}>
          Predicted expression
        </div>
        <div className="hero-label" style={{ color: c && !uncertain ? '#fff' : 'var(--text-2)' }}>
          {title}
        </div>
        <div className="hero-uz">{subtitle}</div>
      </div>
      <div className="hero-pct">
        <div className="v">{top ? `${Math.round(top.prob * 100)}%` : '—'}</div>
        <div className={`conf-meter ${conf.level}`} title={conf.label}>
          <i />
          <i />
          <i />
        </div>
        <div className="small dim" style={{ marginTop: 4 }}>
          {conf.label}
        </div>
      </div>
    </div>
  )
}
