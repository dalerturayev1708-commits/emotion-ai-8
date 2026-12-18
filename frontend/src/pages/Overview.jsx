import { Activity, BrainCircuit, CheckCircle2, Circle, Gauge, Layers, MonitorPlay, ScanFace } from 'lucide-react'
import { Alert, Badge, Card, Empty, Progress, StatTile } from '../components/ui'
import { navigate } from '../hooks/useHashRoute'
import { usePolling } from '../hooks/usePolling'
import { api } from '../services/api'
import { ago, duration, num, pct } from '../services/format'

function Step({ done, active, title, detail }) {
  return (
    <div className="check-item">
      {done ? <CheckCircle2 size={18} className="ci-pass" /> : <Circle size={18} style={{ color: active ? 'var(--primary-2)' : 'var(--text-3)' }} />}
      <div>
        <div className="ci-label">{title}</div>
        <div className="ci-detail">{detail}</div>
      </div>
    </div>
  )
}

export default function Overview({ backendOk }) {
  const { data, error } = usePolling(api.overview, 5000)
  const model = data?.model
  const ev = data?.evaluation
  const tr = data?.training
  const m = ev?.metrics

  const trainingLabel =
    tr?.state === 'running' ? 'Training…' : tr?.state === 'completed' ? 'Completed' : tr?.state === 'failed' ? 'Failed' : tr?.state === 'stopped' ? 'Stopped' : model ? 'Model ready' : 'Not trained'

  return (
    <>
      <div className="page-head">
        <div>
          <div className="eyebrow">Real-time facial expression recognition</div>
          <h1 className="page-title">
            EMOTION <span style={{ background: 'var(--grad)', WebkitBackgroundClip: 'text', backgroundClip: 'text', color: 'transparent' }}>AI 8</span> — Overview
          </h1>
          <div className="page-sub">
            A CNN recognises facial expressions live from the webcam. Every number shown here comes from the actual trained model.
          </div>
        </div>
        <div className="head-actions">
          <button className="btn" onClick={() => navigate('live')}>
            <ScanFace size={16} /> Live Detection
          </button>
          <button className="btn primary" onClick={() => navigate('demo')}>
            <MonitorPlay size={16} /> Demo Mode
          </button>
        </div>
      </div>

      {!backendOk && (
        <div style={{ marginBottom: 18 }}>
          <Alert tone="err" title="Backend offline.">
            Start it in a terminal: <code>cd backend</code> then <code>..\.venv\Scripts\python -m uvicorn main:app --port 8000</code>
          </Alert>
        </div>
      )}
      {error && backendOk && <Alert tone="err">{error.message}</Alert>}

      <div className="grid g-3">
        <StatTile label="Expression classes" icon={Layers} value="8" note="Angry · Neutral · Sad · Happy · Sigma · Disgust · Fear · Surprise" accent="#a855f7" />
        <StatTile
          label="Model accuracy"
          icon={Gauge}
          value={m ? pct(m.accuracy) : '—'}
          note={m ? `${ev.evaluated_on} set · macro-F1 ${pct(m.macro.f1)}` : 'Available after training & evaluation'}
          accent="#22c55e"
        />
        <StatTile
          label="Training status"
          icon={BrainCircuit}
          value={<span style={{ fontSize: 24 }}>{trainingLabel}</span>}
          note={tr?.state === 'running' ? <Progress value={tr.progress?.overall} thin /> : model ? `${model.architecture_label || model.architecture} · ${ago(model.promoted_at)}` : 'Go to Model Training'}
          accent="#06b6d4"
        />
      </div>

      <div className="grid g-2 mt">
        <Card title="Pipeline" sub="From training to live predictions" icon={Activity}>
          <div className="check-list">
            <Step done={!!model} active title="1. CNN trained" detail={model ? `${model.architecture_label} · ${model.epochs_trained} epochs` : 'Model Training page'} />
            <Step done={!!m} active={!!model} title="2. Evaluated on held-out data" detail={m ? `accuracy ${pct(m.accuracy)}, macro-F1 ${pct(m.macro.f1)}` : 'Runs automatically after training'} />
            <Step done={!!data?.predictor?.loaded} active={!!m} title="3. Live inference" detail={data?.predictor?.loaded ? 'Model loaded — ready for the webcam' : 'Loads after a model is trained'} />
          </div>
        </Card>

        <Card title="Active model" icon={BrainCircuit} sub="models/best_emotion_model.keras">
          {model ? (
            <dl className="kv">
              <dt>Architecture</dt>
              <dd>{model.architecture_label}</dd>
              <dt>Parameters</dt>
              <dd>{num(model.params)}</dd>
              <dt>Input</dt>
              <dd>
                {model.image_size}×{model.image_size} RGB · {model.face_crop ? 'face crop' : 'full image'}
              </dd>
              <dt>Best val. accuracy</dt>
              <dd>{pct(model.best_val_accuracy)}</dd>
              <dt>Calibration</dt>
              <dd>temperature {model.temperature}</dd>
              <dt>Trained</dt>
              <dd>{ago(model.trained_at)}</dd>
            </dl>
          ) : (
            <Empty icon={BrainCircuit} title="No trained model">
              Train a model to enable live predictions.
            </Empty>
          )}
        </Card>
      </div>

      <div className="mt">
        <Card title="Recent training runs" icon={Gauge} actions={<button className="btn sm" onClick={() => navigate('evaluation')}>Evaluation →</button>}>
          {data?.runs?.length ? (
            <div className="table-wrap">
              <table className="table">
                <thead>
                  <tr>
                    <th>Run</th>
                    <th>Model</th>
                    <th>Status</th>
                    <th className="num">Val acc</th>
                    <th className="num">Test acc</th>
                    <th className="num">Macro F1</th>
                    <th className="num">Time</th>
                  </tr>
                </thead>
                <tbody>
                  {data.runs.slice(0, 6).map((r) => (
                    <tr key={r.run_id} className={r.active ? 'active-row' : ''}>
                      <td className="mono small">{r.run_id.split('_')[0]}</td>
                      <td>
                        {r.architecture_label?.split(' (')[0]} {r.active && <Badge tone="ok">active</Badge>}
                      </td>
                      <td>
                        <Badge tone={r.status === 'completed' ? 'ok' : r.status === 'running' ? 'info' : 'warn'}>{r.status}</Badge>
                      </td>
                      <td className="num">{pct(r.best_val_accuracy)}</td>
                      <td className="num">{pct(r.test_accuracy)}</td>
                      <td className="num">{pct(r.test_macro_f1)}</td>
                      <td className="num">{duration(r.duration_seconds)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <Empty icon={Gauge} title="No runs yet">
              Metrics appear here only after a real training run.
            </Empty>
          )}
        </Card>
      </div>

      <div className="mt">
        <Alert tone="info" title="Responsible use.">
          The model estimates which facial <b>expression</b> is visible. Expressions are not reliable indicators of what a person actually feels,
          and predictions can be wrong — especially for people, lighting and angles the model has not seen.
        </Alert>
      </div>
    </>
  )
}

