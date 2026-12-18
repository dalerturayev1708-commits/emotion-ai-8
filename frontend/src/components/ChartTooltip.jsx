// Shared Recharts tooltip: series swatch + label in text colour, values right-aligned.
export default function ChartTooltip({ active, payload, label, labelFormatter, valueFormatter = (v) => v, sort = true }) {
  if (!active || !payload || !payload.length) return null
  const rows = [...payload].filter((p) => p.value !== null && p.value !== undefined)
  if (sort) rows.sort((a, b) => b.value - a.value)
  return (
    <div className="chart-tip">
      {label !== undefined && <div className="tip-title">{labelFormatter ? labelFormatter(label) : label}</div>}
      {rows.map((p) => (
        <div className="tip-row" key={p.dataKey || p.name}>
          <span>
            <i className="swatch" style={{ background: p.color || p.payload?.fill || p.fill }} />
            {p.name}
          </span>
          <b>{valueFormatter(p.value, p)}</b>
        </div>
      ))}
    </div>
  )
}
