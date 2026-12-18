import { useMemo, useState } from 'react'
import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { CLASSES } from '../services/classes'
import ChartTooltip from './ChartTooltip'

// Real-time probability chart over the last `seconds` of the live session.
// Click a legend item to hide/show that class.
export default function ProbabilityStream({ history, tick, seconds = 20, height = 220, focusTop = true }) {
  const [hidden, setHidden] = useState({})
  const data = useMemo(() => {
    if (!history.length) return []
    const now = history[history.length - 1].t
    const out = []
    for (let i = history.length - 1; i >= 0; i--) {
      const h = history[i]
      if (now - h.t > seconds * 1000) break
      const row = { t: (h.t - now) / 1000 }
      CLASSES.forEach((c, k) => {
        row[c.key] = h.probs ? Math.round(h.probs[k] * 1000) / 10 : null
      })
      out.push(row)
    }
    return out.reverse()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [tick, seconds])

  const last = data[data.length - 1]
  const topKey = last ? CLASSES.reduce((a, c) => ((last[c.key] ?? -1) > (last[a.key] ?? -1) ? c : a), CLASSES[0]).key : null

  return (
    <div>
      <div className="legend" style={{ marginBottom: 10 }}>
        {CLASSES.map((c) => (
          <span
            key={c.key}
            className={`legend-item ${hidden[c.key] ? 'off' : ''}`}
            style={{ cursor: 'pointer' }}
            onClick={() => setHidden((h) => ({ ...h, [c.key]: !h[c.key] }))}
          >
            <i className="swatch" style={{ background: c.color }} />
            {c.en}
          </span>
        ))}
      </div>
      <div style={{ height }}>
        <ResponsiveContainer>
          <LineChart data={data} margin={{ top: 6, right: 8, bottom: 0, left: -18 }}>
            <CartesianGrid vertical={false} />
            <XAxis dataKey="t" type="number" domain={[-seconds, 0]} tickFormatter={(v) => `${Math.round(v)}s`} tickLine={false} axisLine={false} />
            <YAxis domain={[0, 100]} ticks={[0, 25, 50, 75, 100]} tickFormatter={(v) => `${v}%`} tickLine={false} axisLine={false} />
            <Tooltip
              content={<ChartTooltip labelFormatter={(v) => `${Number(v).toFixed(1)} s`} valueFormatter={(v) => `${v.toFixed(1)}%`} />}
              cursor={{ stroke: 'rgba(148,163,220,0.35)' }}
            />
            {CLASSES.map((c) =>
              hidden[c.key] ? null : (
                <Line
                  key={c.key}
                  dataKey={c.key}
                  name={c.en}
                  stroke={c.color}
                  strokeWidth={focusTop && c.key === topKey ? 3 : 2}
                  strokeOpacity={focusTop && topKey && c.key !== topKey ? 0.55 : 1}
                  dot={false}
                  isAnimationActive={false}
                  connectNulls={false}
                />
              ),
            )}
          </LineChart>
        </ResponsiveContainer>
      </div>
    </div>
  )
}
