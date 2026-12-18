import { BarChart3, Bot, BrainCircuit, Gauge, LayoutDashboard, MonitorPlay, ScanFace, Settings, Smile } from 'lucide-react'
import { useLive } from '../context/LiveSession'
import { navigate } from '../hooks/useHashRoute'

export const NAV = [
  { id: 'overview', label: 'Overview', icon: LayoutDashboard },
  { id: 'live', label: 'Live Detection', icon: ScanFace },
  { id: 'reactions', label: 'AI Reactions', icon: Bot },
  { id: 'training', label: 'Model Training', icon: BrainCircuit },
  { id: 'evaluation', label: 'Model Evaluation', icon: Gauge },
  { id: 'analytics', label: 'Analytics', icon: BarChart3 },
  { id: 'settings', label: 'Settings', icon: Settings },
]

export default function Sidebar({ route, backendOk, training }) {
  const live = useLive()
  return (
    <aside className="sidebar">
      <div className="brand">
        <div className="brand-logo">
          <Smile size={22} color="#fff" />
        </div>
        <div className="brand-text">
          <div className="brand-name">
            EMOTION <span>AI 8</span>
          </div>
          <div className="brand-sub">Expression recognition</div>
        </div>
      </div>
      <div className="nav-label">Workspace</div>
      {NAV.map((n) => (
        <a key={n.id} className={`nav-item ${route === n.id ? 'active' : ''}`} href={`#/${n.id}`} title={n.label}>
          <n.icon size={18} />
          <span>{n.label}</span>
          {n.id === 'live' && live.running && <i className="nav-dot" title="Camera running" />}
          {n.id === 'training' && training && <i className="nav-dot" style={{ background: 'var(--primary-2)', boxShadow: '0 0 10px var(--primary)' }} title="Training" />}
        </a>
      ))}
      <div className="sidebar-footer">
        <button className="demo-btn" onClick={() => navigate('demo')} title="Presentation mode">
          <MonitorPlay size={18} />
          <span>Demo Mode</span>
        </button>
        <div className="conn">
          <i className="dot" style={{ background: backendOk ? 'var(--green)' : 'var(--red)' }} />
          <span>{backendOk ? 'Backend connected' : 'Backend offline'}</span>
        </div>
      </div>
    </aside>
  )
}
