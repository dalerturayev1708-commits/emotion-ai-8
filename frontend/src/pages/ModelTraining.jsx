import { BrainCircuit, Check, Crown, Play, Square, Terminal, Trash2, TrendingDown, TrendingUp } from 'lucide-react'
import { useEffect, useMemo, useRef, useState } from 'react'
import { CartesianGrid, Legend, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import ChartTooltip from '../components/ChartTooltip'
import { Alert, Badge, Card, Empty, Field, Progress, Toggle } from '../components/ui'
import { useToast } from '../context/Toast'
import { usePolling } from '../hooks/usePolling'
import { useLocalStorage } from '../hooks/useLocalStorage'
import { api } from '../services/api'
import { ago, duration, fixed, pct } from '../services/format'

const PHASES = [
  ['scan', 'Check'],
  ['split', 'Split'],
  ['prepare', 'Prepare'],
  ['train', 'Train'],
  ['evaluate', 'Evaluate'],
  ['promote', 'Save best'],
]

export function HistoryChart({ history, kind = 'accuracy', height = 250 }) {
  const data = useMemo(() => {
    if (!history?.epoch?.length) return []
    return history.epoch.map((e, i) => ({
      epoch: e,
      train: history[kind][i],
      val: history[`val_${kind}`][i],
      phase: history.phase?.[i],
    }))
  }, [history, kind])
  const ftStart = history?.phase ? history.phase.indexOf('fine-tune') : -1
  if (!data.length) return <Empty icon={kind === 'accuracy' ? TrendingUp : TrendingDown} title="No epochs yet">Curves appear after the first epoch.</Empty>
  const isAcc = kind === 'accuracy'
  return (
    <div style={{ height }}>
      <ResponsiveContainer>
        <LineChart data={data} margin={{ top: 8, right: 12, left: -10, bottom: 0 }}>
          <CartesianGrid vertical={false} />
          <XAxis dataKey="epoch" tickLine={false} axisLine={false} allowDecimals={false} />
          <YAxis tickLine={false} axisLine={false} domain={isAcc ? [0, 1] : ['auto', 'auto']} tickFormatter={(v) => (isAcc ? `${Math.round(v * 100)}%` : v.toFixed(2))} />
          <Tooltip content={<ChartTooltip sort={false} labelFormatter={(e) => `Epoch ${e}`} valueFormatter={(v) => (isAcc ? pct(v) : fixed(v, 4))} />} />
          <Legend iconType="plainline" wrapperStyle={{ fontSize: 12 }} formatter={(v) => <span style={{ color: 'var(--text-2)' }}>{v}</span>} />
          {ftStart > 0 && <ReferenceLine x={data[ftStart].epoch} stroke="rgba(168,85,247,0.7)" strokeDasharray="4 4" label={{ value: 'fine-tune', fill: '#c4b5fd', fontSize: 11, position: 'insideTopLeft' }} />}
          <Line dataKey="train" name={`Train ${kind}`} stroke="#6366f1" strokeWidth={2} dot={data.length < 30 ? { r: 3 } : false} isAnimationActive={false} />
          <Line dataKey="val" name={`Validation ${kind}`} stroke="#06b6d4" strokeWidth={2} dot={data.length < 30 ? { r: 3 } : false} isAnimationActive={false} />
        </LineChart>
      </ResponsiveContainer>
    </div>
  )
}

function Logs({ logs }) {
  const ref = useRef(null)
  useEffect(() => {
    const el = ref.current
    if (el) el.scrollTop = el.scrollHeight
  }, [logs?.length])
  return (
    <div className="logs" ref={ref}>
      {logs?.length ? (
        logs.map((l, i) => (
          <div key={i} className={`l-${l.level}`}>
            <span className="l-t">{new Date(l.t).toLocaleTimeString()}</span>
            {l.msg}
          </div>
        ))
      ) : (
        <span className="dim">Training logs will stream here.</span>
      )}
    </div>
  )
}

export function RunsTable({ runs, onChanged, selectable, selected, onSelect }) {
  const toast = useToast()
  const [busy, setBusy] = useState(null)
  const act = async (id, fn, msg) => {
    setBusy(id)
    try {
      await fn(id)
      toast(msg, 'ok')
      onChanged?.()
    } catch (e) {
      toast(e.message, 'err')
    } finally {
      setBusy(null)
    }
  }
  if (!runs?.length) return <Empty icon={BrainCircuit} title="No training runs yet">Train a model — every run is saved with its curves and evaluation.</Empty>
  return (
    <div className="table-wrap">
      <table className="table">
        <thead>
          <tr>
            <th>Run</th>
            <th>Architecture</th>
            <th>Status</th>
            <th className="num">Epochs</th>
            <th className="num">Best val acc</th>
            <th className="num">Test acc</th>
            <th className="num">Macro F1</th>
            <th className="num">Duration</th>
            <th />
          </tr>
        </thead>
        <tbody>
          {runs.map((r) => (
            <tr
              key={r.run_id}
              className={r.active ? 'active-row' : ''}
              style={selectable ? { cursor: 'pointer', outline: selected === r.run_id ? '1px solid rgba(129,140,248,0.6)' : 'none' } : undefined}
              onClick={selectable ? () => onSelect(r.run_id) : undefined}
            >
              <td className="mono small">{r.run_id}</td>
              <td>
                {r.architecture_label} {r.active && <Badge tone="ok">active</Badge>}
              </td>
              <td>
                <Badge tone={r.status === 'completed' ? 'ok' : r.status === 'running' ? 'info' : 'warn'}>{r.status}</Badge>
              </td>
              <td className="num">{r.epochs_trained ?? '—'}</td>
              <td className="num">{pct(r.best_val_accuracy)}</td>
              <td className="num">{pct(r.test_accuracy)}</td>
              <td className="num">{pct(r.test_macro_f1)}</td>
              <td className="num">{duration(r.duration_seconds)}</td>
              <td className="num nowrap" onClick={(e) => e.stopPropagation()}>
                {!r.active && r.has_model && (
                  <button className="btn sm" disabled={busy === r.run_id} onClick={() => act(r.run_id, api.promoteRun, 'Model activated for live detection')} title="Use this model for live detection">
                    <Crown size={13} /> Use
                  </button>
                )}{' '}
                {!r.active && r.status !== 'running' && (
                  <button
                    className="btn ghost sm"
                    disabled={busy === r.run_id}
                    title="Delete run"
                    onClick={() => window.confirm(`Delete run ${r.run_id}?`) && act(r.run_id, api.deleteRun, 'Run deleted')}
                  >
                    <Trash2 size={13} />
                  </button>
                )}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

export default function ModelTraining() {
  const toast = useToast()
  const options = usePolling(api.trainingOptions, 0)
  const [running, setRunning] = useState(false)
  const status = usePolling(api.trainingStatus, running ? 1000 : 5000, [running])
  const runs = usePolling(api.runs, running ? 5000 : 0, [running])
  const [cfg, updateCfg] = useLocalStorage('emotion8.trainCfg', {})
  const [lastRun, setLastRun] = useState(null)

  const st = status.data
  const defaults = options.data?.defaults
  const conf = defaults ? { ...defaults, ...cfg } : null

  useEffect(() => {
    const r = st?.state === 'running'
    if (r !== running) {
      setRunning(r)
      if (!r) runs.refresh()
    }
  }, [st?.state]) // eslint-disable-line react-hooks/exhaustive-deps

  // When no job ran in this session, show the curves of the most recent run.
  useEffect(() => {
    const latest = runs.data?.[0]
    if (!st?.current && latest && latest.run_id !== lastRun?.summary?.run_id) api.run(latest.run_id).then(setLastRun).catch(() => {})
  }, [runs.data, st?.current]) // eslint-disable-line react-hooks/exhaustive-deps

  const history = st?.current?.history || lastRun?.history
  const historyLabel = st?.current ? st.current.label : lastRun ? `${lastRun.summary.architecture_label} · ${lastRun.summary.run_id}` : null

  const start = async () => {
    try {
      await api.startTraining(conf)
      setRunning(true)
      toast('Training started', 'ok')
      status.refresh()
    } catch (e) {
      toast(e.message, 'err')
    }
  }
  const stop = async () => {
    await api.stopTraining()
    toast('Stopping after the current step…')
  }

  const phaseIdx = PHASES.findIndex(([p]) => p === st?.phase)
  const cur = st?.current

  if (!conf) {
    return options.error ? <Alert tone="err">{options.error.message}</Alert> : <div className="muted">Loading…</div>
  }

  const toggleArch = (a) => {
    const set = new Set(conf.architectures)
    set.has(a) ? set.delete(a) : set.add(a)
    updateCfg({ architectures: Object.keys(options.data.architectures).filter((k) => set.has(k)) })
  }

  return (
    <>
      <div className="page-head">
        <div>
          <div className="eyebrow">TensorFlow / Keras · CPU friendly</div>
          <h1 className="page-title">Model Training</h1>
          <div className="page-sub">
            Select one or more architectures to train and compare. The best model (by validation accuracy) is saved as{' '}
            <span className="mono">best_emotion_model.keras</span> and used for live detection.
          </div>
        </div>
        <div className="head-actions">
          {running ? (
            <button className="btn danger lg" onClick={stop}>
              <Square size={16} /> Stop training
            </button>
          ) : (
            <button className="btn primary lg" onClick={start} disabled={!conf.architectures.length}>
              <Play size={16} /> Start training
            </button>
          )}
        </div>
      </div>

      {st?.state === 'failed' && (
        <div style={{ marginBottom: 18 }}>
          <Alert tone="err" title="Training failed:">
            {st.error}
          </Alert>
        </div>
      )}

      <div className="grid g-3">
        <Card className="span-2" title="Architectures" icon={BrainCircuit} sub="Pick several to compare their real performance">
          <div className="grid g-3">
            {Object.entries(options.data.architectures).map(([key, a]) => {
              const on = conf.architectures.includes(key)
              return (
                <div key={key} className={`arch-card ${on ? 'on' : ''}`} onClick={() => !running && toggleArch(key)}>
                  <div className="check">{on && <Check size={13} color="#fff" />}</div>
                  <div>
                    <h4>{a.short}</h4>
                    <div className="row-wrap" style={{ marginTop: 6 }}>
                      <Badge tone={a.transfer ? 'info' : 'cyan'}>{a.transfer ? 'transfer learning' : 'from scratch'}</Badge>
                      <Badge tone={a.speed === 'slow' ? 'warn' : ''}>{a.speed} on CPU</Badge>
                    </div>
                    <p>{a.description}</p>
                  </div>
                </div>
              )
            })}
          </div>
        </Card>

        <Card title="Hyperparameters" sub="Saved in this browser">
          <div className="grid g-2" style={{ gap: 12 }}>
            <Field label="Epochs">
              <input className="input" type="number" min={1} max={500} value={conf.epochs} disabled={running} onChange={(e) => updateCfg({ epochs: Number(e.target.value) })} />
            </Field>
            <Field label="Fine-tune epochs" hint="transfer models only">
              <input className="input" type="number" min={0} max={200} value={conf.fine_tune_epochs} disabled={running} onChange={(e) => updateCfg({ fine_tune_epochs: Number(e.target.value) })} />
            </Field>
            <Field label="Batch size">
              <select className="select" value={conf.batch_size} disabled={running} onChange={(e) => updateCfg({ batch_size: Number(e.target.value) })}>
                {[8, 16, 32, 64, 128].map((b) => (
                  <option key={b}>{b}</option>
                ))}
              </select>
            </Field>
            <Field label="Learning rate">
              <select className="select" value={conf.learning_rate} disabled={running} onChange={(e) => updateCfg({ learning_rate: Number(e.target.value) })}>
                {[0.003, 0.001, 0.0005, 0.0003, 0.0001].map((v) => (
                  <option key={v} value={v}>
                    {v}
                  </option>
                ))}
              </select>
            </Field>
            <Field label="Optimizer">
              <select className="select" value={conf.optimizer} disabled={running} onChange={(e) => updateCfg({ optimizer: e.target.value })}>
                {options.data.optimizers.map((o) => (
                  <option key={o} value={o}>
                    {o === 'adamw' ? 'AdamW' : o === 'sgd' ? 'SGD (momentum)' : o === 'rmsprop' ? 'RMSprop' : 'Adam'}
                  </option>
                ))}
              </select>
            </Field>
            <Field label="Early-stop patience">
              <input className="input" type="number" min={1} max={50} value={conf.early_stopping_patience} disabled={running} onChange={(e) => updateCfg({ early_stopping_patience: Number(e.target.value) })} />
            </Field>
            <Field label="Image size">
              <select className="select" value={conf.image_size} disabled={running} onChange={(e) => updateCfg({ image_size: Number(e.target.value) })}>
                {options.data.image_sizes.map((s) => (
                  <option key={s} value={s}>
                    {s}×{s}
                  </option>
                ))}
              </select>
            </Field>
          </div>
          {options.data.note && (
            <div className="small" style={{ marginTop: 10, color: 'var(--amber)' }}>
              {options.data.note}
            </div>
          )}
          <div className="stack" style={{ gap: 10, marginTop: 14 }}>
            <Toggle checked={conf.augmentation} disabled={running} onChange={(v) => updateCfg({ augmentation: v })} label="Data augmentation (flip, rotate, zoom, light)" />
            <Toggle checked={conf.class_weights} disabled={running} onChange={(v) => updateCfg({ class_weights: v })} label="Class weights (balance classes)" />
            <Toggle checked={conf.face_crop} disabled={running} onChange={(v) => updateCfg({ face_crop: v })} label="Crop faces before training (recommended)" />
            <button className="btn ghost sm" style={{ alignSelf: 'flex-start' }} disabled={running} onClick={() => updateCfg(Object.fromEntries(Object.keys(defaults).map((k) => [k, defaults[k]])))}>
              Reset to defaults
            </button>
          </div>
        </Card>
      </div>

      <Card className="mt" title="Training progress" icon={BrainCircuit} actions={st && <Badge tone={st.state === 'running' ? 'info' : st.state === 'completed' ? 'ok' : st.state === 'idle' ? '' : 'warn'}>{st.state}</Badge>}>
        <div className="phases" style={{ marginBottom: 14 }}>
          {PHASES.map(([p, label], i) => (
            <div key={p} className={`phase ${running && i === phaseIdx ? 'now' : (running && i < phaseIdx) || st?.state === 'completed' ? 'done' : ''}`}>
              {((running && i < phaseIdx) || st?.state === 'completed') && <Check size={13} />} {label}
            </div>
          ))}
        </div>
        <div className="row" style={{ marginBottom: 6 }}>
          <span className="muted">{st?.message}</span>
          <span className="spacer" />
          <b>{pct(st?.progress?.overall, 0)}</b>
        </div>
        <Progress value={st?.progress?.overall} />
        {cur && (
          <div className="grid g-4 mt">
            <div>
              <div className="small dim">Model</div>
              <div style={{ fontWeight: 600 }}>
                {cur.label} <span className="dim small">({cur.index + 1}/{cur.total})</span>
              </div>
            </div>
            <div>
              <div className="small dim">Epoch · stage</div>
              <div style={{ fontWeight: 600 }}>
                {cur.epoch}/{cur.total_epochs} · {cur.stage}
              </div>
            </div>
            <div>
              <div className="small dim">
                Batch {cur.batch}/{cur.total_batches}
              </div>
              <Progress value={cur.total_batches ? cur.batch / cur.total_batches : 0} thin />
            </div>
            <div>
              <div className="small dim">Running batch metrics</div>
              <div className="mono small">
                loss {fixed(cur.batch_metrics?.loss, 3)} · acc {pct(cur.batch_metrics?.accuracy)}
              </div>
            </div>
          </div>
        )}
      </Card>

      <div className="grid g-2 mt">
        <Card title="Accuracy" icon={TrendingUp} sub={historyLabel || 'No run yet'}>
          <HistoryChart history={history} kind="accuracy" />
        </Card>
        <Card title="Loss" icon={TrendingDown} sub={historyLabel || 'No run yet'}>
          <HistoryChart history={history} kind="loss" />
        </Card>
      </div>

      <Card className="mt" title="Training logs" icon={Terminal}>
        <Logs logs={st?.logs} />
      </Card>

      <Card className="mt" title="All training runs" sub="Choose which model the live detector uses" actions={<span className="small dim">{runs.data?.length || 0} runs · latest {ago(runs.data?.[0]?.started_at)}</span>}>
        <RunsTable runs={runs.data} onChanged={runs.refresh} />
      </Card>
    </>
  )
}
