import { useState } from 'react'
import { CLASSES } from '../services/classes'

// Confusion-matrix heatmap. Rows = true class, columns = predicted class.
// Sequential single-hue scale (indigo), light text on dark cells.
export default function ConfusionMatrix({ normalized }) {
  const [hover, setHover] = useState(null)
  if (!normalized) return null

  const cellStyle = (v, i, j) => {
    const t = v
    const diag = i === j
    const base = diag ? '99,102,241' : '168,85,247'
    return {
      background: t > 0 ? `rgba(${base},${0.1 + t * 0.85})` : 'rgba(148,163,220,0.05)',
      color: t > 0.45 ? '#fff' : 'var(--text-2)',
    }
  }

  return (
    <div>
      <div className="row" style={{ marginBottom: 12 }}>
        <span className="small dim">
          {hover
            ? `True ${CLASSES[hover[0]].en} → predicted ${CLASSES[hover[1]].en}: ${(normalized[hover[0]][hover[1]] * 100).toFixed(1)}%`
            : 'Row % · Rows: true class · Columns: predicted class · Diagonal = correct'}
        </span>
      </div>
      <div className="cm" style={{ gridTemplateColumns: `86px repeat(${CLASSES.length}, minmax(34px, 1fr))` }}>
        <div />
        {CLASSES.map((c) => (
          <div key={c.key} className="cm-head">
            <span>
              <i className="swatch" style={{ background: c.color, marginRight: 4 }} />
              {c.en}
            </span>
          </div>
        ))}
        {CLASSES.map((rc, i) => [
          <div key={`h${rc.key}`} className="cm-head row-h">
            {rc.en}
          </div>,
          ...CLASSES.map((cc, j) => {
            const v = normalized[i][j]
            return (
              <div
                key={`${i}-${j}`}
                className="cm-cell"
                style={cellStyle(v, i, j)}
                onMouseEnter={() => setHover([i, j])}
                onMouseLeave={() => setHover(null)}
              >
                {v > 0 ? `${Math.round(v * 100)}` : '·'}
              </div>
            )
          }),
        ])}
      </div>
    </div>
  )
}
