import { AudioLines, Bot, FolderOpen, History, Info, Library, Play, RefreshCw, SlidersHorizontal, Sparkles, Square, Volume2, VolumeX } from 'lucide-react'
import { useState } from 'react'
import CameraView from '../components/CameraView'
import GifReaction, { ReactionMedia } from '../components/GifReaction'
import { MonitorStatus, MuteButton, ReactionBubble, clock } from '../components/ReactionPanel'
import { Alert, Badge, Card, Empty, Field, Segmented, Toggle } from '../components/ui'
import { useLive } from '../context/LiveSession'
import { REACTION_DEFAULTS, useReactions } from '../context/Reactions'
import { useToast } from '../context/Toast'
import { apiUrl } from '../services/api'
import { CLASSES, classOf } from '../services/classes'
import { bytes } from '../services/format'
import { CameraControls } from './LiveDetection'

const ENGINE_OPTIONS = [
  { value: 'auto', label: 'Auto' },
  { value: 'recorded', label: 'Recorded' },
  { value: 'browser', label: 'Browser' },
  { value: 'off', label: 'Off' },
]

const VOICE_LABEL = { recorded: 'Recorded (MMS-TTS)', browser: 'Browser voice' }

function VoiceCard() {
  const { settings, updateSettings, voiceInfo, library } = useReactions()
  const { recorded, browserVoices, uzVoices } = voiceInfo
  const total = library?.totals?.phrases ?? 0
  return (
    <Card title="Uzbek voice" sub="Text-to-speech output" icon={AudioLines}>
      <div className="stack" style={{ gap: 14 }}>
        <div className="row-wrap">
          <Segmented value={settings.engine} options={ENGINE_OPTIONS} onChange={(v) => updateSettings({ engine: v })} />
          <span className="spacer" />
          <MuteButton small />
        </div>
        <div className="voice-active">
          <span className="small dim">Voice in use</span>
          <strong>{settings.muted ? 'Muted (text only)' : voiceInfo.active}</strong>
        </div>
        <Field label={`Volume: ${Math.round(settings.volume * 100)}%`}>
          <input className="range" type="range" min={0} max={1} step={0.05} value={settings.volume} onChange={(e) => updateSettings({ volume: Number(e.target.value) })} />
        </Field>
        <Field label={`Speed: ${settings.rate.toFixed(2)}×`} hint="Pitch is preserved when the speed changes.">
          <input className="range" type="range" min={0.7} max={1.5} step={0.05} value={settings.rate} onChange={(e) => updateSettings({ rate: Number(e.target.value) })} />
        </Field>
        <dl className="kv voice-kv">
          <dt>Recorded voice</dt>
          <dd>
            {recorded ? (
              <>
                <Badge tone="ok">available</Badge> {recorded.phrases_with_audio}/{total} lines
              </>
            ) : (
              <Badge tone="warn">not generated</Badge>
            )}
          </dd>
          {recorded && (
            <>
              <dt>Model</dt>
              <dd>{recorded.model}</dd>
              <dt>Language</dt>
              <dd>{recorded.language}</dd>
              <dt>Licence</dt>
              <dd>{recorded.license}</dd>
            </>
          )}
          <dt>Browser Uzbek voices</dt>
          <dd>
            {uzVoices.length ? (
              uzVoices.map((v) => v.name).join(', ')
            ) : (
              <span className="dim">none on this device ({browserVoices.length} other voices)</span>
            )}
          </dd>
        </dl>
        {uzVoices.length > 0 && (
          <Field label="Browser voice">
            <select className="select" value={settings.browserVoice} onChange={(e) => updateSettings({ browserVoice: e.target.value })}>
              <option value="">First Uzbek voice</option>
              {uzVoices.map((v) => (
                <option key={v.voiceURI} value={v.voiceURI}>
                  {v.name} ({v.lang})
                </option>
              ))}
            </select>
          </Field>
        )}
        <div className="small dim">
          Auto = recorded Uzbek audio → a browser voice whose language is Uzbek → text only. A non-Uzbek voice is never used, because it would
          mispronounce the lines.
        </div>
      </div>
    </Card>
  )
}

function Slider({ label, hint, value, min, max, step, onChange }) {
  return (
    <Field label={label} hint={hint}>
      <input className="range" type="range" min={min} max={max} step={step} value={value} onChange={(e) => onChange(Number(e.target.value))} />
    </Field>
  )
}

function TriggerCard() {
  const { settings, updateSettings } = useReactions()
  return (
    <Card
      title="When to react"
      sub="Stable change detection"
      icon={SlidersHorizontal}
      actions={
        <button
          className="btn sm ghost"
          onClick={() => {
            const { minConfidence, stableFrames, stableMs, cooldownSec, resetAfterSec } = REACTION_DEFAULTS
            updateSettings({ minConfidence, stableFrames, stableMs, cooldownSec, resetAfterSec })
          }}
        >
          Defaults
        </button>
      }
    >
      <div className="stack" style={{ gap: 12 }}>
        <Slider
          label={`Minimum confidence: ${Math.round(settings.minConfidence * 100)}%`}
          hint="Frames below this are ignored."
          value={settings.minConfidence}
          min={0.2}
          max={0.95}
          step={0.05}
          onChange={(v) => updateSettings({ minConfidence: v })}
        />
        <Slider
          label={`Stable for: ${settings.stableFrames} frames and ${(settings.stableMs / 1000).toFixed(1)} s`}
          hint="The same expression must win this many consecutive frames…"
          value={settings.stableFrames}
          min={2}
          max={20}
          step={1}
          onChange={(v) => updateSettings({ stableFrames: v })}
        />
        <Slider label="" hint="…for at least this long." value={settings.stableMs} min={200} max={3000} step={100} onChange={(v) => updateSettings({ stableMs: v })} />
        <Slider
          label={`Cooldown: ${settings.cooldownSec} s`}
          hint="Minimum time between two reactions. A reaction never interrupts the line being spoken."
          value={settings.cooldownSec}
          min={2}
          max={30}
          step={1}
          onChange={(v) => updateSettings({ cooldownSec: v })}
        />
        <Slider
          label={`Forget after no face: ${settings.resetAfterSec} s`}
          hint="When a face returns after this long, the bot may greet the same expression again."
          value={settings.resetAfterSec}
          min={3}
          max={60}
          step={1}
          onChange={(v) => updateSettings({ resetAfterSec: v })}
        />
        <div className="small dim">The bot only reacts when the stable expression changes, so the same line is never repeated frame after frame.</div>
      </div>
    </Card>
  )
}

function TestCard() {
  const { test, library, stopVoice } = useReactions()
  return (
    <Card title="Try a reaction" sub="Preview without the camera" icon={Sparkles} actions={<button className="btn sm ghost" onClick={stopVoice} title="Stop speaking"><Square size={13} /> Stop</button>}>
      <div className="test-grid">
        {CLASSES.map((c) => {
          const n = library?.classes?.[c.key]?.phrases?.length || 0
          return (
            <button key={c.key} className="test-btn" style={{ '--rc': c.color }} onClick={() => test(c.key)} disabled={!n} title={`Play a random ${c.en} reaction`}>
              <span className="test-emoji">{c.emoji}</span>
              <span>
                <strong>{c.uz}</strong>
                <span className="small dim">{c.en}</span>
              </span>
            </button>
          )
        })}
      </div>
      <div className="small dim mt">Each click picks another line and GIF at random, never the same one twice in a row.</div>
    </Card>
  )
}

function HistoryCard() {
  const { history, clearHistory } = useReactions()
  return (
    <Card
      className="span-2"
      title="Reaction history"
      sub="This browser session"
      icon={History}
      actions={history.length > 0 && <button className="btn sm ghost" onClick={clearHistory}>Clear</button>}
    >
      {history.length === 0 ? (
        <Empty icon={Bot} title="No reactions yet">
          Start the camera and hold an expression for a moment, or use the test buttons.
        </Empty>
      ) : (
        <div className="table-wrap" style={{ maxHeight: 360, overflowY: 'auto' }}>
          <table className="table">
            <thead>
              <tr>
                <th>Time</th>
                <th>Expression</th>
                <th>Line (Uzbek)</th>
                <th>Source</th>
              </tr>
            </thead>
            <tbody>
              {history.slice(0, 15).map((h) => {
                const c = classOf(h.key)
                return (
                  <tr key={h.id}>
                    <td className="nowrap mono">{clock(h.at)}</td>
                    <td className="nowrap">
                      <span className="row" style={{ gap: 7 }}>
                        <i className="swatch" style={{ background: c.color }} /> {c.uz}
                        {h.confidence !== null && <span className="dim">{Math.round(h.confidence * 100)}%</span>}
                      </span>
                    </td>
                    <td lang="uz">{h.text}</td>
                    <td>{h.source === 'test' ? <Badge tone="info">test</Badge> : <Badge tone="ok">live</Badge>}</td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      )}
    </Card>
  )
}

function LibraryCard() {
  const { library, libraryError, reload, test } = useReactions()
  const toast = useToast()
  const [tab, setTab] = useState('happy')
  const entry = library?.classes?.[tab]
  const c = classOf(tab)
  return (
    <Card
      className="mt"
      title="Reaction library"
      sub={library ? `${library.totals.gifs} GIFs · ${library.totals.phrases} Uzbek lines · ${library.totals.audio} voice recordings` : 'Loading…'}
      icon={Library}
      actions={
        <button
          className="btn sm"
          onClick={async () => {
            const d = await reload()
            if (d) toast(`Library reloaded: ${d.totals.gifs} GIFs, ${d.totals.phrases} lines`, 'ok')
          }}
        >
          <RefreshCw size={14} /> Reload
        </button>
      }
    >
      {libraryError && <Alert tone="err">{libraryError}</Alert>}
      <div className="tabs" style={{ marginBottom: 16 }}>
        {CLASSES.map((k) => (
          <button key={k.key} className={`tab ${tab === k.key ? 'on' : ''}`} onClick={() => setTab(k.key)}>
            <i className="swatch" style={{ background: k.color }} /> {k.uz}
            <span className="dim">{library?.classes?.[k.key]?.gifs?.length ?? 0}</span>
          </button>
        ))}
      </div>
      {entry && (
        <div className="lib-grid">
          <div>
            <div className="small dim" style={{ marginBottom: 8 }}>
              GIFs in reactions/gifs/{tab}/
            </div>
            {entry.gifs.length ? (
              <div className="lib-gifs">
                {entry.gifs.map((g) => (
                  <figure key={g.name} className="lib-gif" style={{ '--rc': c.color }}>
                    <ReactionMedia src={apiUrl(g.url)} video={g.video} alt={g.name} />
                    <figcaption title={g.name}>
                      {g.name} · {bytes(g.bytes)}
                    </figcaption>
                  </figure>
                ))}
              </div>
            ) : (
              <Alert tone="warn">No GIFs for this class - the animated emoji fallback is used.</Alert>
            )}
          </div>
          <div>
            <div className="small dim" style={{ marginBottom: 8 }}>
              Lines in reactions/phrases.json
            </div>
            <div className="phrase-list">
              {entry.phrases.map((p) => (
                <div key={p.id} className="phrase-row">
                  <button className="btn sm ghost" onClick={() => test(tab, p.id)} title="Play this line">
                    <Play size={13} />
                  </button>
                  <span lang="uz">{p.text}</span>
                  {p.audio ? (
                    <span title="Recorded Uzbek audio available" className="phrase-audio">
                      <Volume2 size={13} /> {p.audio.duration?.toFixed(1)}s
                    </span>
                  ) : (
                    <span title="No recorded audio for this line" className="phrase-audio dim">
                      <VolumeX size={13} />
                    </span>
                  )}
                </div>
              ))}
            </div>
          </div>
        </div>
      )}
      <div className="small dim mt row" style={{ gap: 6 }}>
        <FolderOpen size={13} /> Add your own GIFs to <span className="mono">reactions/gifs/&lt;class&gt;/</span> (only GIFs you are allowed to use), edit lines in{' '}
        <span className="mono">reactions/phrases.json</span>, then press Reload. See README → AI Mood Reactions.
      </div>
    </Card>
  )
}

export default function Reactions() {
  const live = useLive()
  const r = useReactions()
  const { settings, updateSettings, current, voice, monitor, history } = r
  const liveCount = history.filter((h) => h.source === 'live').length
  const top = live.latest?.top
  const tc = top ? classOf(top.key) : null

  return (
    <>
      <div className="page-head">
        <div>
          <div className="eyebrow">Fun feature</div>
          <h1 className="page-title">AI Mood Reactions</h1>
          <div className="page-sub">
            EMOTION BOT reacts to a stable change of your detected facial expression with a GIF, an Uzbek line and an Uzbek voice. It reacts to the
            visible expression only - it does not know how you actually feel.
          </div>
        </div>
        <div className="head-actions">
          <Toggle checked={settings.enabled} onChange={(v) => updateSettings({ enabled: v })} label={settings.enabled ? 'Reactions on' : 'Reactions off'} />
          <MuteButton />
          <CameraControls />
        </div>
      </div>

      <div className="grid g-3">
        <Card className="span-2 reaction-stage" glow>
          <div className="stage-body">
            <GifReaction reaction={current} size="lg" />
            <div className="stack" style={{ gap: 14, minWidth: 0 }}>
              <ReactionBubble current={current} voice={voice} big />
              <MonitorStatus monitor={monitor} settings={settings} />
            </div>
          </div>
        </Card>
        <div className="stack">
          <CameraView onStart={() => live.start()} showHud={false} className="mini-cam" />
          <Card>
            <dl className="kv">
              <dt>Detected now</dt>
              <dd>
                {tc ? (
                  <span className="row" style={{ gap: 7 }}>
                    <i className="swatch" style={{ background: tc.color }} />
                    {tc.uz} · {tc.en} <span className="dim">{Math.round(top.prob * 100)}%</span>
                  </span>
                ) : live.running ? (
                  live.latest?.status === 'no_face' ? 'No face' : live.latest?.status === 'no_model' ? 'No trained model' : '—'
                ) : (
                  'Camera off'
                )}
              </dd>
              <dt>Last reaction</dt>
              <dd>{current ? `${clock(current.at)} · ${classOf(current.key).uz}` : '—'}</dd>
              <dt>Live reactions</dt>
              <dd>{liveCount}</dd>
              <dt>Status</dt>
              <dd>{settings.enabled ? <Badge tone="ok">enabled</Badge> : <Badge>disabled</Badge>} {settings.muted && <Badge tone="warn">muted</Badge>}</dd>
            </dl>
          </Card>
        </div>
      </div>

      <div className="mt">
        <Alert tone="info" title="Just for fun.">
          The lines are friendly jokes about the expression the model sees on the camera. They are not psychological statements, and the model can
          be wrong. Nothing is recorded: frames are analysed in memory only.
        </Alert>
      </div>

      <div className="grid g-3 mt">
        <VoiceCard />
        <TriggerCard />
        <TestCard />
      </div>

      <div className="grid g-3 mt">
        <HistoryCard />
        <Card title="How it works" icon={Info}>
          <ol className="how-list">
            <li>The live model predicts the visible expression on each frame (smoothed).</li>
            <li>Frames under the confidence threshold are ignored.</li>
            <li>The same expression must stay on top for several frames.</li>
            <li>Only a <b>change</b> of the stable expression triggers a reaction, at most once per cooldown.</li>
            <li>A random line and GIF are picked, never the same one twice in a row.</li>
            <li>The line is spoken with the Uzbek voice, or only shown when muted or no Uzbek voice exists.</li>
          </ol>
        </Card>
      </div>

      <LibraryCard />
    </>
  )
}
