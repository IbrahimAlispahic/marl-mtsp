// Models page: registry list, metadata, eval report, actions.
import { useEffect, useState } from 'react'
import type { Job, ModelDetail, ModelMeta } from './api'
import { BASELINE_FALLBACK, DEFAULT_GRID, api, spec } from './api'
import { fmt, fmtDuration, fmtTime } from './lib'
import { BoxPlots, EvalTable, Toast } from './ui'

export function ModelsPage() {
  const [models, setModels] = useState<ModelMeta[]>([])
  const [sel, setSel] = useState<string | null>(null)
  const [detail, setDetail] = useState<ModelDetail | null>(null)
  const [msg, setMsg] = useState('')
  const [showMd, setShowMd] = useState(false)

  const refresh = () =>
    api<ModelMeta[]>('/models').then(
      (ms) => {
        setModels(ms)
        setSel((s) => s ?? ms[0]?.name ?? null)
      },
      (e) => setMsg(String(e)),
    )
  useEffect(() => {
    refresh()
  }, [])

  useEffect(() => {
    setDetail(null)
    if (sel) api<ModelDetail>(`/models/${encodeURIComponent(sel)}`).then(setDetail, (e) => setMsg(String(e)))
  }, [sel])

  const evaluate = async (name: string) => {
    try {
      const policies = [spec('model', name, { selection: 'argmax' }), ...BASELINE_FALLBACK.map((b) => spec('baseline', b))]
      const job = await api<Job>('/jobs/eval', { json: { policies, grid: DEFAULT_GRID, episodes: 100, seed: 10000 } })
      setMsg(`queued eval job ${job.id} — results appear in Experiments → Batch evaluation`)
    } catch (e) {
      setMsg(String(e))
    }
  }

  const remove = async (name: string) => {
    if (!confirm(`Delete model "${name}"? This removes models/${name}/ and cannot be undone.`)) return
    try {
      await api(`/models/${encodeURIComponent(name)}`, { method: 'DELETE' })
      setSel(null)
      setMsg(`deleted ${name}`)
      refresh()
    } catch (e) {
      setMsg(String(e))
    }
  }

  return (
    <div className="page">
      <Toast msg={msg} setMsg={setMsg} />
      <section className="panel">
        <h2>Models</h2>
        <table className="tbl" data-testid="models-table">
          <thead>
            <tr>
              <th>name</th>
              <th>algo</th>
              <th>action set</th>
              <th>net</th>
              <th>env steps</th>
              <th>wall time</th>
              <th>created (local)</th>
              <th>best val</th>
              <th />
            </tr>
          </thead>
          <tbody>
            {models.map((x) => (
              <tr key={x.name} className={x.name === sel ? 'sel' : ''} onClick={() => setSel(x.name)}>
                <td>
                  {x.name} {x.shipped && <span className="tag">shipped</span>}
                </td>
                <td>{x.algo}</td>
                <td>{x.action_set}</td>
                <td>
                  {x.net?.arch} {x.net?.hidden?.join('×')}
                  {x.net?.dueling ? ' dueling' : ''}
                </td>
                <td>{x.env_steps?.toLocaleString()}</td>
                <td>{fmtDuration(x.wall_time_s)}</td>
                <td>{fmtTime(x.created_at).slice(0, 16)}</td>
                <td>{fmt(x.best_val_score, 3)}</td>
                <td className="actions" onClick={(e) => e.stopPropagation()}>
                  <button onClick={() => (location.hash = `#/sim?policy=${encodeURIComponent(`model:${x.name}`)}`)}>Open in simulation</button>
                  <button onClick={() => evaluate(x.name)}>Evaluate</button>
                  <a className="button" href={`/api/models/${encodeURIComponent(x.name)}/download`} download>
                    Download
                  </a>
                  <button
                    className="danger"
                    onClick={() => remove(x.name)}
                    disabled={x.shipped}
                    title={x.shipped ? 'shipped models cannot be deleted' : `delete ${x.name}`}
                    data-testid={`delete-${x.name}`}
                  >
                    Delete
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
        {models.length === 0 && <p className="hint">No models in models/.</p>}
      </section>

      {detail && (
        <section className="panel">
          <h2>{detail.name}</h2>
          <p className="hint">
            run {detail.run || '–'} · episodes {detail.episodes?.toLocaleString() ?? '–'} · obs v{detail.obs_version} (dim {detail.obs_dim}) · {detail.n_actions} actions
            {detail.git_hash ? ` · git ${detail.git_hash.slice(0, 8)}` : ''}
          </p>
          {detail.eval_report ? (
            <>
              <h3>
                Eval report · {detail.eval_report.episodes} episodes · seed {detail.eval_report.seed} · {fmtTime(detail.eval_report.created_at).slice(0, 16)}
              </h3>
              <EvalTable rows={detail.eval_report.rows} />
              <BoxPlots rows={detail.eval_report.rows} />
              {detail.eval_report_md && (
                <>
                  <button onClick={() => setShowMd(!showMd)}>{showMd ? 'Hide' : 'Show'} eval_report.md</button>
                  {showMd && <pre className="md">{detail.eval_report_md}</pre>}
                </>
              )}
            </>
          ) : (
            <p className="hint">No eval report yet — use “Evaluate”.</p>
          )}
        </section>
      )}
    </div>
  )
}
