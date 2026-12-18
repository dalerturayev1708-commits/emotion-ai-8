import { BarChart3, FileText, Gauge, Grid3x3, RefreshCw, Scale, Target } from 'lucide-react'
import { useEffect, useMemo, useState } from 'react'
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import ChartTooltip from '../components/ChartTooltip'
import ConfusionMatrix from '../components/ConfusionMatrix'
import { Alert, Badge, Card, Empty, StatTile } from '../components/ui'
import { useToast } from '../context/Toast'
import { usePolling } from '../hooks/usePolling'
import { api } from '../services/api'
import { classOf } from '../services/classes'
import { ago, fixed, pct } from '../services/format'
import { RunsTable } from './ModelTraining'

const METRIC_COLORS = { precision: '#6366f1', recall: '#06b6d4', f1: '#a855f7' }

function PerClassChart({ perClass, height = 470 }) {
  const data = perClass.map((p) => ({ name: classOf(p.key).en, precision: p.precision, recall: p.recall, f1: p.f1 }))
  return (
    <div style={{ height }}>
      <ResponsiveContainer>
        <BarChart data={data} margin={{ top: 8, right: 8, left: -12, bottom: 0 }} barGap={2} barCategoryGap="20%">
          <CartesianGrid vertical={false} />
          <XAxis dataKey="name" tickLine={false} axisLine={false} interval={0} />
          <YAxis domain={[0, 1]} tickFormatter={(v) => `${Math.round(v * 100)}%`} tickLine={false} axisLine={false} />
          <Tooltip cursor={{ fill: 'rgba(148,163,220,0.06)' }} content={<ChartTooltip sort={false} valueFormatter={(v) => pct(v)} />} />
          <Legend iconType="square" wrapperStyle={{ fontSize: 12 }} formatter={(v) => <span style={{ color: "var(--text-2)" }}>{v}</span>} />
          {Object.entries(METRIC_COLORS).map(([k, c]) => (
            <Bar key={k} dataKey={k} name={k === 'f1' ? 'F1-score' : k[0].toUpperCase() + k.slice(1)} fill={c} radius={[4, 4, 0, 0]} maxBarSize={18} />
          ))}
        </BarChart>
      </ResponsiveContainer>
    </div>
  )
}

function ComparisonChart({ runs }) {
  const data = runs.map((r) => ({ label: `${r.architecture_label.split(' (')[0]} ${r.run_id.slice(9, 11)}:${r.run_id.slice(11, 13)}`, acc: r.test_accuracy, f1: r.test_macro_f1, val: r.best_val_accuracy }))
  return (
    <div style={{ height: 260 }}>
      <ResponsiveContainer>
        <BarChart data={data} margin={{ top: 8, right: 8, left: -12, bottom: 0 }} barGap={2}>
          <CartesianGrid vertical={false} />
          <XAxis dataKey="label" tickLine={false} axisLine={false} interval={0} />
          <YAxis domain={[0, 1]} tickFormatter={(v) => `${Math.round(v * 100)}%`} tickLine={false} axisLine={false} />
          <Tooltip cursor={{ fill: 'rgba(148,163,220,0.06)' }} content={<ChartTooltip sort={false} valueFormatter={(v) => pct(v)} />} />
          <Legend iconType="square" wrapperStyle={{ fontSize: 12 }} formatter={(v) => <span style={{ color: "var(--text-2)" }}>{v}</span>} />
          <Bar dataKey="val" name="Best validation accuracy" fill="#6366f1" radius={[4, 4, 0, 0]} maxBarSize={28} />
          <Bar dataKey="acc" name="Test accuracy" fill="#06b6d4" radius={[4, 4, 0, 0]} maxBarSize={28} />
          <Bar dataKey="f1" name="Test macro F1" fill="#a855f7" radius={[4, 4, 0, 0]} maxBarSize={28} />
        </BarChart>
      </ResponsiveContainer>
    </div>
  )
}

export default function ModelEvaluation() {
  const toast = useToast()
  const runs = usePolling(api.runs, 0)
  const [selected, setSelected] = useState(null)
  const [detail, setDetail] = useState(null)
  const [busy, setBusy] = useState(false)

  useEffect(() => {
    if (!selected && runs.data?.length) {
      const active = runs.data.find((r) => r.active) || runs.data.find((r) => r.status === 'completed') || runs.data[0]
      setSelected(active.run_id)
    }
  }, [runs.data, selected])

  useEffect(() => {
    if (!selected) return
    setDetail(null)
    api.run(selected).then(setDetail).catch((e) => toast(e.message, 'err'))
  }, [selected]) // eslint-disable-line react-hooks/exhaustive-deps

  const evaluate = async () => {
    setBusy(true)
    try {
      await api.evaluateRun(selected)
      setDetail(await api.run(selected))
      runs.refresh()
      toast('Evaluation updated', 'ok')
    } catch (e) {
      toast(e.message, 'err')
    } finally {
      setBusy(false)
    }
  }

  const completed = useMemo(() => (runs.data || []).filter((r) => r.test_accuracy !== undefined && r.test_accuracy !== null).slice().reverse(), [runs.data])
  const ev = detail?.evaluation
  const m = ev?.metrics
  const summary = detail?.summary

  return (
    <>
      <div className="page-head">
        <div>
          <div className="eyebrow">Held-out test set · real metrics only</div>
          <h1 className="page-title">Model Evaluation</h1>
          <div className="page-sub">
            Every number on this page is computed by scikit-learn from the model's predictions on test data it never saw during training.
          </div>
        </div>
        <div className="head-actions">
          {runs.data?.length > 0 && (
            <select className="select" style={{ width: 360 }} value={selected || ''} onChange={(e) => setSelected(e.target.value)}>
              {runs.data.map((r) => (
                <option key={r.run_id} value={r.run_id}>
                  {r.active ? '★ ' : ''}
                  {r.architecture_label} — {r.run_id}
                </option>
              ))}
            </select>
          )}
          <button className="btn" onClick={evaluate} disabled={!selected || busy}>
            <RefreshCw size={15} className={busy ? 'spin' : ''} style={busy ? { animation: 'spin 1s linear infinite' } : undefined} /> Re-evaluate
          </button>
        </div>
      </div>

      {!runs.data?.length ? (
        <Card>
          <Empty icon={Gauge} title="Nothing to evaluate yet">
            Train a model first. Accuracy, precision, recall, F1 and the confusion matrix appear here only after real training and evaluation.
          </Empty>
        </Card>
      ) : !detail ? (
        <div className="muted">Loading…</div>
      ) : !ev ? (
        <Card>
          <Empty
            icon={Gauge}
            title="This run has not been evaluated"
            action={
              summary?.status !== 'running' && (
                <button className="btn primary" onClick={evaluate} disabled={busy}>
                  Evaluate on the test set
                </button>
              )
            }
          >
            Status: {summary?.status}. Stopped or interrupted runs keep their best checkpoint and can still be evaluated.
          </Empty>
        </Card>
      ) : (
        <>
          {ev.evaluated_on !== 'test' && (
            <div style={{ marginBottom: 16 }}>
              <Alert tone="warn" title="No test set.">
                The test split is empty, so these metrics come from the validation set (also used for model selection) and are optimistic.
              </Alert>
            </div>
          )}
          {ev.warnings?.map((w) => (
            <div key={w} style={{ marginBottom: 16 }}>
              <Alert tone="warn">{w}</Alert>
            </div>
          ))}
          <div className="row-wrap" style={{ marginBottom: 14 }}>
            <Badge tone="info">{summary.architecture_label}</Badge>
            <Badge>{ev.evaluated_on} set</Badge>
            <Badge>evaluated {ago(ev.evaluated_at)}</Badge>
            {summary.active && <Badge tone="ok">active model</Badge>}
          </div>

          <div className="grid g-4">
            <StatTile label="Accuracy" icon={Target} value={pct(m.accuracy)} note={`Top-2 accuracy ${pct(m.top2_accuracy)}`} accent="#22c55e" />
            <StatTile label="Precision (macro)" icon={Gauge} value={pct(m.macro.precision)} note={`weighted ${pct(m.weighted.precision)}`} />
            <StatTile label="Recall (macro)" icon={Gauge} value={pct(m.macro.recall)} note={`weighted ${pct(m.weighted.recall)}`} accent="#06b6d4" />
            <StatTile label="F1-score (macro)" icon={Gauge} value={pct(m.macro.f1)} note={`weighted ${pct(m.weighted.f1)}`} accent="#a855f7" />
          </div>

          <div className="grid g-2 mt">
            <Card title="Confusion matrix" icon={Grid3x3} sub={`${ev.evaluated_on} set`}>
              <ConfusionMatrix normalized={m.confusion_matrix_normalized} />
            </Card>
            <Card title="Per-class performance" icon={BarChart3} sub="Precision, recall and F1 for each expression">
              <PerClassChart perClass={m.per_class} />
            </Card>
          </div>

          <div className="grid g-3 mt">
            <Card className="span-2" title="Classification report" icon={FileText}>
              <div className="table-wrap">
                <table className="table">
                  <thead>
                    <tr>
                      <th>Class</th>
                      <th className="num">Precision</th>
                      <th className="num">Recall</th>
                      <th className="num">F1-score</th>
                    </tr>
                  </thead>
                  <tbody>
                    {m.per_class.map((p) => {
                      const c = classOf(p.key)
                      const val = (v) => (!m.classes_evaluated || m.classes_evaluated.includes(p.key) ? fixed(v) : '—')
                      return (
                        <tr key={p.key}>
                          <td>
                            <span className="row" style={{ gap: 8 }}>
                              <i className="swatch" style={{ background: c.color }} />
                              {c.en} <span className="dim small">{c.uz}</span>
                            </span>
                          </td>
                          <td className="num">{val(p.precision)}</td>
                          <td className="num">{val(p.recall)}</td>
                          <td className="num">
                            <b>{val(p.f1)}</b>
                          </td>
                        </tr>
                      )
                    })}
                    <tr>
                      <td>
                        <b>Macro average</b>
                      </td>
                      <td className="num">{fixed(m.macro.precision)}</td>
                      <td className="num">{fixed(m.macro.recall)}</td>
                      <td className="num">
                        <b>{fixed(m.macro.f1)}</b>
                      </td>
                    </tr>
                    <tr>
                      <td>
                        <b>Weighted average</b>
                      </td>
                      <td className="num">{fixed(m.weighted.precision)}</td>
                      <td className="num">{fixed(m.weighted.recall)}</td>
                      <td className="num">{fixed(m.weighted.f1)}</td>
                    </tr>
                    <tr>
                      <td>
                        <b>Accuracy</b>
                      </td>
                      <td />
                      <td />
                      <td className="num">
                        <b>{fixed(m.accuracy)}</b>
                      </td>
                    </tr>
                  </tbody>
                </table>
              </div>
            </Card>
            <Card title="Probability calibration" icon={Scale} sub="Temperature scaling fitted on the validation set">
              <dl className="kv">
                <dt>Temperature T</dt>
                <dd>
                  <b>{ev.calibration.temperature}</b>
                </dd>
                <dt>Fitted on</dt>
                <dd>{ev.calibration.fitted_on}</dd>
                <dt>ECE before → after</dt>
                <dd>
                  {fixed(ev.calibration.ece_before)} → <b>{fixed(ev.calibration.ece_after)}</b>
                </dd>
                <dt>NLL before → after</dt>
                <dd>
                  {fixed(ev.calibration.nll_before)} → <b>{fixed(ev.calibration.nll_after)}</b>
                </dd>
                <dt>Validation accuracy</dt>
                <dd>{pct(ev.validation_accuracy)}</dd>
              </dl>
              <div className="small dim mt">
                ECE = expected calibration error (lower is better). Scaling by T changes confidence only, never the predicted class — so live percentages are
                calibrated without inflating them.
              </div>
            </Card>
          </div>

        </>
      )}

      {completed.length > 0 && (
        <Card className="mt" title="Model comparison" icon={BarChart3} sub="All evaluated runs — click a row to inspect it">
          {completed.length > 1 && <ComparisonChart runs={completed} />}
          <RunsTable runs={runs.data} onChanged={runs.refresh} selectable selected={selected} onSelect={setSelected} />
        </Card>
      )}
    </>
  )
}

