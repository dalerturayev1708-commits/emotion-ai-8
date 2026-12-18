import { AlertTriangle, ArrowUpRight, Bot, Loader2, RotateCcw, Volume2, VolumeX } from 'lucide-react'
import { useEffect, useState } from 'react'
import { useReactions } from '../context/Reactions'
import { navigate } from '../hooks/useHashRoute'
import { classOf } from '../services/classes'
import GifReaction from './GifReaction'
import { Toggle } from './ui'

export const clock = (t) => (t ? new Date(t).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' }) : '—')

function useNow(ms = 1000) {
  const [now, setNow] = useState(Date.now())
  useEffect(() => {
    const id = setInterval(() => setNow(Date.now()), ms)
    return () => clearInterval(id)
  }, [ms])
  return now
}

export function since(t, now) {
  if (!t) return ''
  const s = Math.max(0, Math.round((now - t) / 1000))
  if (s < 60) return `${s} s ago`
  if (s < 3600) return `${Math.floor(s / 60)} min ago`
  return `${Math.floor(s / 3600)} h ago`
}

// What the voice is doing right now - always says which voice was actually used.
export function VoiceStatus({ voice, current }) {
  const relevant = current && voice.id === current.id
  const st = relevant ? voice.state : 'idle'
  const map = {
    idle: { tone: '', text: 'Waiting for a reaction' },
    playing: { tone: 'ok', text: `Speaking · ${voice.label}` },
    done: { tone: 'info', text: `Spoken · ${voice.label || 'voice'}` },
    muted: { tone: 'warn', text: 'Muted - text only' },
    text: { tone: 'warn', text: `Text only · ${voice.reason || 'no voice'}` },
    blocked: { tone: 'warn', text: voice.reason || 'Autoplay blocked by the browser' },
    error: { tone: 'err', text: `Voice error${voice.reason ? `: ${voice.reason}` : ''}` },
  }
  const m = map[st] || map.idle
  const Icon = st === 'playing' ? Volume2 : st === 'muted' ? VolumeX : st === 'error' || st === 'blocked' ? AlertTriangle : Volume2
  return (
    <span className={`voice-status ${m.tone} ${st}`} title={m.text}>
      {st === 'playing' ? (
        <span className="eq" aria-hidden>
          <i />
          <i />
          <i />
        </span>
      ) : (
        <Icon size={13} />
      )}
      <span className="voice-text">{m.text}</span>
    </span>
  )
}

// The change-detection state machine, in plain words.
export function MonitorStatus({ monitor, settings, compact }) {
  const c = monitor.key ? classOf(monitor.key) : null
  const name = c ? `${c.uz} (${c.en})` : ''
  const texts = {
    off: 'Camera is off - start the camera to get live reactions (or use the test buttons).',
    disabled: 'Reactions are switched off.',
    no_model: 'No trained model yet - live reactions start after training. Test buttons still work.',
    no_face: 'No face in view.',
    uncertain: `Not confident enough (${Math.round((monitor.prob || 0) * 100)}% < ${Math.round(settings.minConfidence * 100)}%) - no reaction.`,
    observing: `Checking that ${name} is stable…`,
    stable: `${name} is steady - already reacted. Change the expression for a new reaction.`,
    cooldown: `${name} is stable - next reaction in ${Math.ceil((monitor.cooldownLeft || 0) / 1000)} s (cooldown).`,
    speaking: `${name} is stable - waiting for the current line to finish.`,
    reacted: `Reacted to ${name}.`,
  }
  const progress = monitor.phase === 'observing' ? monitor.progress : ['stable', 'cooldown', 'speaking', 'reacted'].includes(monitor.phase) ? 1 : 0
  return (
    <div className={`monitor ${compact ? 'compact' : ''}`}>
      <div className="monitor-text">
        {monitor.phase === 'observing' && <Loader2 size={13} className="spin" style={{ animation: 'spin 1s linear infinite' }} />}
        <span>{texts[monitor.phase] || ''}</span>
      </div>
      <div className="monitor-bar">
        <div style={{ width: `${progress * 100}%`, background: c ? c.color : 'var(--primary)' }} />
      </div>
    </div>
  )
}

export function ReactionBubble({ current, voice, big }) {
  const now = useNow()
  if (!current)
    return (
      <div className={`bubble ${big ? 'big' : ''} empty-bubble`}>
        <div className="bubble-text dim">EMOTION BOT tayyor! Kamerani yoqing va yuz ifodangizni o'zgartiring.</div>
        <div className="small dim">(EMOTION BOT is ready - start the camera and change your expression.)</div>
      </div>
    )
  const c = classOf(current.key)
  return (
    <div className={`bubble ${big ? 'big' : ''}`} style={{ '--rc': c.color }} key={current.id}>
      <div className="bubble-head">
        <span className="bubble-chip">
          <i className="swatch" style={{ background: c.color }} /> {c.uz} · {c.en}
          {current.confidence !== null && <span className="dim"> · {Math.round(current.confidence * 100)}%</span>}
        </span>
        {current.source === 'test' && <span className="badge info">test</span>}
        <span className="spacer" />
        <span className="small dim nowrap" title="Last reaction">
          {clock(current.at)} · {since(current.at, now)}
        </span>
      </div>
      <div className="bubble-text" lang="uz">
        {current.text}
      </div>
      <div className="bubble-foot">
        <VoiceStatus voice={voice} current={current} />
      </div>
    </div>
  )
}

export function MuteButton({ small }) {
  const { settings, updateSettings } = useReactions()
  return (
    <button
      className={`btn ${small ? 'sm' : ''} ${settings.muted ? 'danger' : ''}`}
      onClick={() => updateSettings({ muted: !settings.muted })}
      title={settings.muted ? 'Unmute voice' : 'Mute voice'}
      aria-pressed={settings.muted}
    >
      {settings.muted ? <VolumeX size={15} /> : <Volume2 size={15} />}
      {settings.muted ? 'Muted' : 'Sound on'}
    </button>
  )
}

// Compact widget for the Live Detection page and Demo Mode.
export default function ReactionPanel({ demo = false }) {
  const r = useReactions()
  if (!r) return null
  const { settings, updateSettings, current, voice, monitor, replay } = r
  return (
    <section className={`card reaction-panel ${demo ? 'demo-reaction' : ''} ${settings.enabled ? '' : 'off'}`}>
      <div className="card-head">
        <div className="card-title">
          <Bot size={17} /> EMOTION BOT
          <span className="small dim" style={{ fontWeight: 400 }}>
            AI reactions
          </span>
        </div>
        <div className="row-wrap">
          <Toggle checked={settings.enabled} onChange={(v) => updateSettings({ enabled: v })} label="On" />
          <MuteButton small />
          {current && (
            <button className="btn sm ghost" onClick={replay} title="Say it again">
              <RotateCcw size={14} />
            </button>
          )}
          {!demo && (
            <button className="btn sm ghost" onClick={() => navigate('reactions')} title="Open AI Reactions">
              <ArrowUpRight size={14} />
            </button>
          )}
        </div>
      </div>
      <div className="reaction-body">
        <GifReaction reaction={current} size="sm" />
        <ReactionBubble current={current} voice={voice} />
      </div>
      <MonitorStatus monitor={monitor} settings={settings} compact />
    </section>
  )
}
