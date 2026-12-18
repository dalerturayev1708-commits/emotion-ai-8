import { AlertTriangle, CheckCircle2, Info, Loader2, X, XCircle } from 'lucide-react'
import { useEffect } from 'react'

export function Card({ title, sub, icon: Icon, actions, children, className = '', glow = false, style }) {
  return (
    <section className={`card ${glow ? 'glow' : ''} ${className}`} style={style}>
      {(title || actions) && (
        <div className="card-head">
          <div>
            {title && (
              <div className="card-title">
                {Icon && <Icon size={17} />}
                {title}
              </div>
            )}
            {sub && <div className="card-sub">{sub}</div>}
          </div>
          {actions && <div className="row-wrap">{actions}</div>}
        </div>
      )}
      {children}
    </section>
  )
}

export function StatTile({ label, value, note, icon: Icon, accent }) {
  return (
    <div className="card stat">
      <div className="stat-top">
        <span className="stat-label">{label}</span>
        {Icon && (
          <span className="stat-icon" style={accent ? { color: accent } : undefined}>
            <Icon size={18} />
          </span>
        )}
      </div>
      <div className="stat-value">{value}</div>
      {note && <div className="stat-note">{note}</div>}
    </div>
  )
}

export function Badge({ tone = '', children, title }) {
  return (
    <span className={`badge ${tone}`} title={title}>
      {children}
    </span>
  )
}

const ALERT_ICONS = { warn: AlertTriangle, err: XCircle, info: Info, ok: CheckCircle2 }
export function Alert({ tone = 'info', title, children }) {
  const Icon = ALERT_ICONS[tone] || Info
  return (
    <div className={`alert ${tone}`}>
      <Icon size={17} />
      <div>
        {title && <strong>{title} </strong>}
        {children}
      </div>
    </div>
  )
}

export function Progress({ value, thin }) {
  const v = Math.max(0, Math.min(1, value || 0))
  return (
    <div className={`progress ${thin ? 'thin' : ''}`} role="progressbar" aria-valuenow={Math.round(v * 100)} aria-valuemin={0} aria-valuemax={100}>
      <div style={{ width: `${v * 100}%` }} />
    </div>
  )
}

export function Empty({ icon: Icon = Info, title, children, action }) {
  return (
    <div className="empty">
      <div className="empty-icon">
        <Icon size={26} />
      </div>
      {title && <h3>{title}</h3>}
      {children && <p>{children}</p>}
      {action}
    </div>
  )
}

export function Toggle({ checked, onChange, label, disabled }) {
  return (
    <label className="toggle" style={disabled ? { opacity: 0.5, pointerEvents: 'none' } : undefined}>
      <input type="checkbox" checked={!!checked} onChange={(e) => onChange(e.target.checked)} />
      <span className="track" />
      {label}
    </label>
  )
}

export function Field({ label, hint, children }) {
  return (
    <div className="field">
      {label && <label>{label}</label>}
      {children}
      {hint && <span className="hint">{hint}</span>}
    </div>
  )
}

export function Segmented({ value, options, onChange }) {
  return (
    <div className="segmented">
      {options.map((o) => (
        <button key={o.value} className={value === o.value ? 'on' : ''} onClick={() => onChange(o.value)} type="button">
          {o.label}
        </button>
      ))}
    </div>
  )
}

export function Spinner({ size = 16 }) {
  return <Loader2 size={size} className="spin" style={{ animation: 'spin 1s linear infinite' }} />
}

export function Modal({ open, onClose, title, children, actions }) {
  useEffect(() => {
    if (!open) return
    const onKey = (e) => e.key === 'Escape' && onClose()
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [open, onClose])
  if (!open) return null
  return (
    <div className="modal-backdrop" onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <div className="modal" role="dialog" aria-modal="true">
        <div className="card-head">
          <div className="card-title">{title}</div>
          <div className="row">
            {actions}
            <button className="btn ghost sm" onClick={onClose} aria-label="Close">
              <X size={16} />
            </button>
          </div>
        </div>
        {children}
      </div>
    </div>
  )
}

export function StatusIcon({ status, size = 17 }) {
  if (status === 'pass') return <CheckCircle2 size={size} className="ci-pass" />
  if (status === 'warn') return <AlertTriangle size={size} className="ci-warn" />
  return <XCircle size={size} className="ci-fail" />
}
