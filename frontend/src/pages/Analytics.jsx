import { Activity, BarChart3, Clock, Eraser, Film, History, ScanFace, Trophy } from 'lucide-react'
import { useMemo, useState } from 'react'
import { Bar, BarChart, CartesianGrid, Cell, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import ChartTooltip from '../components/ChartTooltip'
import { Alert, Card, Empty, StatTile } from '../components/ui'
import { useLive } from '../context/LiveSession'
import { navigate } from '../hooks/useHashRoute'
import { CLASSES, classOf } from '../services/classes'
import { duration, num, pct } from '../services/format'

function bucketize(preds, buckets) {
  if (!preds.length) return []
  const t0 = preds[0].t
  const span = Math.max(preds[preds.length - 1].t - t0, 1)
  const size = span / buckets
  const acc = Array.from({ length: buckets }, () => ({ n: 0, sums: new Array(CLASSES.length).fill(0) }))
  for (const p of preds) {
    const b = Math.min(buckets - 1, Math.floor((p.t - t0) / size))
    acc[b].n++
    p.probs.forEach((v, i) => (acc[b].sums[i] += v))
  }
  return acc
    .map((a, i) => {
      if (!a.n) return null
      const row = { t: ((i + 0.5) * size) / 1000 }
      CLASSES.forEach((c, k) => (row[c.key] = Math.round((a.sums[k] / a.n) * 1000) / 10))
      return row
    })
    .filter(Boolean)
}

export default function Analytics() {
  const live = useLive()
  const { history, tick, clearHistory, sessionStart, running } = live
  const [hidden, setHidden] = useState({})

  const s = useMemo(() => {
    const preds = history.filter((h) => h.probs)
    const counts = Object.fromEntries(CLASSES.map((c) => [c.key, 0]))
    const sums = new Array(CLASSES.length).fill(0)
    preds.forEach((p) => {
      counts[p.top]++
      p.probs.forEach((v, i) => (sums[i] += v))
    })
    const dist = CLASSES.map((c, i) => ({
      key: c.key,
      name: c.en,
      count: counts[c.key],
      share: preds.length ? counts[c.key] / preds.length : 0,
      mean: preds.length ? sums[i] / preds.length : 0,
      color: c.color,
    }))
    const most = preds.length ? [...dist].sort((a, b) => b.count - a.count)[0] : null
    // Timeline: compress into segments of identical top expression.
    const segs = []
    const tStart = history.length ? history[0].t : 0
    const tEnd = history.length ? history[history.length - 1].t : 0
    for (const h of history) {
      const k = h.probs ? h.top : h.face ? 'face' : 'none'
      const last = segs[segs.length - 1]
      if (last && last.k === k) last.t1 = h.t
      else segs.push({ k, t0: h.t, t1: h.t })
    }
    // Changes of top expression (excluding gaps).
    let changes = 0
    let prev = null
    preds.forEach((p) => {
      if (prev && p.top !== prev) changes++
      prev = p.top
    })
    return {
      preds,
      dist,
      most,
      segs,
      tStart,
      tEnd,
      changes,
      faceRate: history.length ? history.filter((h) => h.face).length / history.length : 0,
      trend: bucketize(preds, 80),
      recent: preds.slice(-12).reverse(),
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [tick])

  const span = Math.max(s.tEnd - s.tStart, 1)
  const elapsed = sessionStart ? (Date.now() - sessionStart) / 1000 : 0

  return (
    <>
      <div className="page-head">
        <div>
          <div className="eyebrow">Current session only</div>
          <h1 className="page-title">Analytics</h1>
          <div className="page-sub">
            Statistics of the model's predictions during this browser session. They describe what the model predicted — not how anyone actually felt. Nothing
            here is saved; closing the tab clears it.
          </div>
        </div>
        <div className="head-actions">
          {!running && (
            <button className="btn primary" onClick={() => navigate('live')}>
              <ScanFace size={16} /> Go to Live Detection
            </button>
          )}
          <button className="btn" onClick={clearHistory} disabled={!history.length}>
            <Eraser size={16} /> Clear session
          </button>
        </div>
      </div>

      {!s.preds.length ? (
        <Card>
          <Empty icon={BarChart3} title="No predictions in this session yet">
            Start the camera on the Live Detection page (with a trained model). The charts fill up while the camera runs — even when you switch pages.
          </Empty>
        </Card>
      ) : (
        <>
          <div className="grid g-4">
            <StatTile label="Session duration" icon={Clock} value={duration(elapsed)} note={running ? 'camera running' : 'camera stopped'} />
            <StatTile label="Predictions" icon={Activity} value={num(s.preds.length)} note={`${num(history.length)} frames · face visible in ${pct(s.faceRate, 0)}`} accent="#06b6d4" />
            <StatTile
              label="Most frequent expression"
              icon={Trophy}
              value={
                <span>
                  {classOf(s.most.key).emoji} {s.most.name}
                </span>
              }
              note={`${pct(s.most.share)} of predictions`}
              accent={classOf(s.most.key).color}
            />
            <StatTile label="Expression changes" icon={Film} value={num(s.changes)} note="times the top prediction switched" accent="#a855f7" />
          </div>

          <div className="grid g-2 mt">
            <Card title="Prediction distribution" icon={BarChart3} sub="Share of frames where each expression was the top prediction">
              <div style={{ height: 300 }}>
                <ResponsiveContainer>
                  <BarChart data={s.dist} layout="vertical" margin={{ top: 4, right: 40, left: 10, bottom: 0 }}>
                    <CartesianGrid horizontal={false} />
                    <XAxis type="number" domain={[0, 1]} tickFormatter={(v) => `${Math.round(v * 100)}%`} tickLine={false} axisLine={false} />
                    <YAxis type="category" dataKey="name" width={70} tickLine={false} axisLine={false} />
                    <Tooltip cursor={{ fill: 'rgba(148,163,220,0.06)' }} content={<ChartTooltip valueFormatter={(v, p) => `${pct(v)} (${num(p.payload.count)} frames)`} />} />
                    <Bar dataKey="share" name="Top prediction" radius={[0, 4, 4, 0]} maxBarSize={22} label={{ position: 'right', fill: '#a3abc4', fontSize: 11, formatter: (v) => (v > 0 ? `${Math.round(v * 100)}%` : '') }}>
                      {s.dist.map((d) => (
                        <Cell key={d.key} fill={d.color} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </Card>
            <Card title="Average probability" icon={Activity} sub="Mean model probability per class over the session">
              <div style={{ height: 300 }}>
                <ResponsiveContainer>
                  <BarChart data={s.dist} margin={{ top: 8, right: 8, left: -12, bottom: 0 }}>
                    <CartesianGrid vertical={false} />
                    <XAxis dataKey="name" tickLine={false} axisLine={false} interval={0} />
                    <YAxis domain={[0, 'auto']} tickFormatter={(v) => `${Math.round(v * 100)}%`} tickLine={false} axisLine={false} />
                    <Tooltip cursor={{ fill: 'rgba(148,163,220,0.06)' }} content={<ChartTooltip valueFormatter={(v) => pct(v)} />} />
                    <Bar dataKey="mean" name="Mean probability" radius={[4, 4, 0, 0]} maxBarSize={48}>
                      {s.dist.map((d) => (
                        <Cell key={d.key} fill={d.color} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </Card>
          </div>

          <Card className="mt" title="Expression timeline" icon={Film} sub="Top prediction over the whole session · grey = face but no prediction · dark = no face">
            <div style={{ display: 'flex', height: 34, borderRadius: 10, overflow: 'hidden', border: '1px solid var(--border)' }}>
              {s.segs.map((g, i) => {
                const next = s.segs[i + 1]
                const w = (((next ? next.t0 : g.t1) - g.t0) / span) * 100
                const color = g.k === 'none' ? '#0b0f1c' : g.k === 'face' ? '#3a4260' : classOf(g.k).color
                return <div key={i} title={g.k === 'none' ? 'no face' : g.k === 'face' ? 'face, no prediction' : classOf(g.k).en} style={{ width: `${Math.max(w, 0.15)}%`, background: color }} />
              })}
            </div>
            <div className="row small dim" style={{ marginTop: 6 }}>
              <span>start</span>
              <span className="spacer" />
              <span>{duration(span / 1000)}</span>
            </div>
            <div className="legend" style={{ marginTop: 10 }}>
              {CLASSES.map((c) => (
                <span key={c.key} className="legend-item">
                  <i className="swatch" style={{ background: c.color }} />
                  {c.en}
                </span>
              ))}
            </div>
          </Card>

          <div className="grid g-3 mt">
            <Card className="span-2" title="Probability trends" icon={Activity} sub="Average probability per class over time (session split into 80 intervals) · click legend to toggle">
              <div className="legend" style={{ marginBottom: 10 }}>
                {CLASSES.map((c) => (
                  <span key={c.key} className={`legend-item ${hidden[c.key] ? 'off' : ''}`} style={{ cursor: 'pointer' }} onClick={() => setHidden((h) => ({ ...h, [c.key]: !h[c.key] }))}>
                    <i className="swatch" style={{ background: c.color }} />
                    {c.en}
                  </span>
                ))}
              </div>
              <div style={{ height: 420 }}>
                <ResponsiveContainer>
                  <LineChart data={s.trend} margin={{ top: 6, right: 8, left: -18, bottom: 0 }}>
                    <CartesianGrid vertical={false} />
                    <XAxis dataKey="t" type="number" domain={['dataMin', 'dataMax']} tickFormatter={(v) => duration(v)} tickLine={false} axisLine={false} />
                    <YAxis domain={[0, 100]} tickFormatter={(v) => `${v}%`} tickLine={false} axisLine={false} />
                    <Tooltip content={<ChartTooltip labelFormatter={(v) => `at ${duration(v)}`} valueFormatter={(v) => `${v.toFixed(1)}%`} />} />
                    {CLASSES.map((c) => (hidden[c.key] ? null : <Line key={c.key} dataKey={c.key} name={c.en} stroke={c.color} strokeWidth={2} dot={false} isAnimationActive={false} />))}
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </Card>
            <Card title="Prediction history" icon={History} sub="Most recent first">
              <table className="table">
                <tbody>
                  {s.recent.map((p, i) => {
                    const c = classOf(p.top)
                    return (
                      <tr key={i}>
                        <td className="dim small mono">{new Date(p.t).toLocaleTimeString()}</td>
                        <td>
                          <span className="row" style={{ gap: 8 }}>
                            <i className="swatch" style={{ background: c.color }} />
                            {c.en}
                          </span>
                        </td>
                        <td className="num">{pct(p.prob, 0)}</td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </Card>
          </div>
          <div className="mt">
            <Alert tone="info">These are model outputs for visible facial expressions. They are not evidence of anyone's emotional or psychological state.</Alert>
          </div>
        </>
      )}
    </>
  )
}
