import Sidebar from './components/Sidebar'
import { LiveSessionProvider } from './context/LiveSession'
import { ReactionProvider } from './context/Reactions'
import { ToastProvider } from './context/Toast'
import { useHashRoute } from './hooks/useHashRoute'
import { usePolling } from './hooks/usePolling'
import Analytics from './pages/Analytics'
import DemoMode from './pages/DemoMode'
import LiveDetection from './pages/LiveDetection'
import ModelEvaluation from './pages/ModelEvaluation'
import ModelTraining from './pages/ModelTraining'
import Reactions from './pages/Reactions'
import Overview from './pages/Overview'
import Settings from './pages/Settings'
import { api } from './services/api'

const PAGES = {
  overview: Overview,
  live: LiveDetection,
  reactions: Reactions,
  training: ModelTraining,
  evaluation: ModelEvaluation,
  analytics: Analytics,
  settings: Settings,
}

function Shell() {
  const route = useHashRoute('overview')
  const health = usePolling(api.health, 5000)
  const training = usePolling(api.trainingStatus, 4000)
  const backendOk = !!health.data && !health.error

  if (route === 'demo') return <DemoMode />
  const Page = PAGES[route] || Overview
  return (
    <div className="app">
      <Sidebar route={route} backendOk={backendOk} training={training.data?.state === 'running'} />
      <main className="main" key={route}>
        <Page health={health.data} backendOk={backendOk} />
      </main>
    </div>
  )
}

export default function App() {
  return (
    <ToastProvider>
      <LiveSessionProvider>
        <ReactionProvider>
          <Shell />
        </ReactionProvider>
      </LiveSessionProvider>
    </ToastProvider>
  )
}
