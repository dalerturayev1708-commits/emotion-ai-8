import { CLASSES } from '../services/classes'

// Eight animated probability bars (model order). `probs` may be null (no prediction).
export default function ProbabilityBars({ probs, big = false, sorted = false }) {
  const rows = CLASSES.map((c, i) => ({ ...c, p: probs ? probs[i] : null }))
  const topIdx = probs ? probs.indexOf(Math.max(...probs)) : -1
  const list = sorted && probs ? [...rows].sort((a, b) => b.p - a.p) : rows
  return (
    <div className={`prob-list ${big ? 'big' : ''}`}>
      {list.map((c) => {
        const isTop = probs && CLASSES[topIdx]?.key === c.key
        return (
          <div key={c.key} className={`prob-row ${isTop ? 'top' : ''} ${!probs ? 'dim' : ''}`}>
            <div className="prob-name">
              <b>{c.en}</b>
              <small>{c.uz}</small>
            </div>
            <div className="prob-track">
              <div
                className="prob-fill"
                style={{
                  width: `${(c.p ?? 0) * 100}%`,
                  background: `linear-gradient(90deg, ${c.color}cc, ${c.color})`,
                  color: c.color,
                  opacity: isTop || !probs ? 1 : 0.75,
                }}
              />
            </div>
            <div className="prob-val">{c.p === null ? '—' : `${Math.round(c.p * 100)}%`}</div>
          </div>
        )
      })}
    </div>
  )
}
