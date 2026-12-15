// Training page: TrainConfig form, job list, live charts over /ws/train/{id}, preview player.
import { useEffect, useMemo, useState } from 'react'
import type { Job, Metrics, ModelDetail, ModelMeta, TrainConfig, Trajectory } from './api'
import { api, wsUrl } from './api'
import { type AlgoUi, ENUMS, deepMerge, fieldKind, fmtDuration, fmtTime, formatField, getAlgoUi, getPath, groupFields, mergeSeries, parseField, setAlgoUi, setPath } from './lib'
import { Chart, PALETTE, Toast, TrajectoryModal, useDemo, usePoll } from './ui'

export const TRAIN_CHARTS: [string, string][] = [
  ['episode_reward', 'total reward'],
  ['episode_length', 'episode length'],
  ['success', 'success rate'],
  ['collisions', 'collisions'],
  ['epsilon', 'epsilon'],
  ['loss', 'loss'],
  ['mean_q', 'mean Q'],
  ['curriculum_level', 'curriculum level'],
  ['val_score', 'validation score'],
  ['entropy', 'entropy'],
]

export function TrainPage() {
  const demo = useDemo()
  const [defaults, setDefaults] = useState<TrainConfig | null>(null)
  const [cfg, setCfg] = useState<TrainConfig | null>(null)
  const [models, setModels] = useState<ModelMeta[]>([])
  const [yamls, setYamls] = useState<{ name: string; config: TrainConfig }[]>([])
  const [startFrom, setStartFrom] = useState('defaults')
  const [drafts, setDrafts] = useState<Record<string, string>>({})
  const [bad, setBad] = useState<Record<string, string>>({})
  const [jobs, setJobs] = useState<Job[]>([])
  const [jobId, setJobId] = useState<Job['id'] | null>(null)
  const [msg, setMsg] = useState('') // errors → toast
  const [submitted, setSubmitted] = useState<Job['id'] | null>(null)

  useEffect(() => {
    api<{ config: TrainConfig }>('/config/defaults').then(
      (d) => {
        setDefaults(d.config)
        setCfg(d.config)
      },
      (e) => setMsg(String(e)),
    )
    api<ModelMeta[]>('/models').then(setModels, () => {})
    api<{ name: string; config: TrainConfig }[]>('/configs').then(setYamls, () => {})
  }, [])

  usePoll(() => {
    api<Job[]>('/jobs').then(setJobs, () => {})
  }, 2000)

  const load = async (key: string) => {
    setStartFrom(key)
    if (!defaults) return
    try {
      let over: TrainConfig = {}
      if (key.startsWith('model:')) over = (await api<ModelDetail>(`/models/${encodeURIComponent(key.slice(6))}`)).config ?? {}
      if (key.startsWith('yaml:')) over = yamls.find((y) => y.name === key.slice(5))?.config ?? {}
      setCfg(deepMerge(defaults, over))
      setDrafts({})
      setBad({})
    } catch (e) {
      setMsg(String(e))
    }
  }

  const submit = async () => {
    if (!cfg) return
    if (Object.keys(bad).length) return setMsg(`fix invalid fields: ${Object.keys(bad).join(', ')}`)
    try {
      const job = await api<Job>('/jobs/train', { json: { config: cfg } })
      setSubmitted(job.id)
      setJobId(job.id)
      setJobs((js) => [job, ...js.filter((j) => j.id !== job.id)])
    } catch (e) {
      setMsg(String(e))
    }
  }

  const groups = useMemo(() => (cfg ? groupFields(cfg) : []), [cfg])

  const field = (path: string) => {
    if (!cfg) return null
    const value = getPath(cfg, path)
    const kind = fieldKind(path, value)
    const set = (v: unknown) => setCfg((c) => (c ? setPath(c, path, v) : c))
    let input
    if (kind === 'bool') input = <input type="checkbox" aria-label={path} checked={Boolean(value)} onChange={(e) => set(e.target.checked)} />
    else if (kind === 'enum')
      input = (
        <select aria-label={path} value={String(value)} onChange={(e) => set(typeof ENUMS[path][0] === 'number' ? Number(e.target.value) : e.target.value)}>
          {ENUMS[path].map((o) => (
            <option key={o}>{o}</option>
          ))}
        </select>
      )
    else if (kind === 'model')
      input = (
        <select aria-label={path} value={(value as string) ?? ''} onChange={(e) => set(e.target.value || null)}>
          <option value="">(none)</option>
          {models.map((x) => (
            <option key={x.name}>{x.name}</option>
          ))}
        </select>
      )
    else
      input = (
        <input
          aria-label={path}
          className={bad[path] ? 'invalid' : ''}
          title={bad[path] ?? ''}
          value={drafts[path] ?? formatField(kind, value)}
          placeholder={kind === 'nullable-number' ? 'none' : kind === 'pairs' ? 'e.g. 1x5, 4x20' : ''}
          onChange={(e) => {
            const text = e.target.value
            setDrafts((d) => ({ ...d, [path]: text }))
            try {
              set(parseField(kind, text))
              setBad(({ [path]: _, ...rest }) => rest)
            } catch (err) {
              setBad((b) => ({ ...b, [path]: String(err) }))
            }
          }}
        />
      )
    return (
      <label key={path} className={kind === 'bool' ? 'check' : ''}>
        {kind === 'bool' && input}
        <span title={path}>{path.split('.').pop()}</span>
        {kind !== 'bool' && input}
      </label>
    )
  }

  const act = async (j: Job, what: 'stop' | 'relaunch') => {
    try {
      const nj = await api<Job>(`/jobs/${j.id}/${what}`, { method: 'POST' })
      setJobs((js) => [nj, ...js.filter((x) => x.id !== nj.id)])
      if (what === 'relaunch') setJobId(nj.id)
    } catch (e) {
      setMsg(String(e))
    }
  }

  const job = jobs.find((j) => j.id === jobId) ?? null
  const submittedJob = jobs.find((j) => j.id === submitted) ?? null

  return (
    <div className="page">
      <section className="panel">
        <div className="row spread">
          <h2>New training run</h2>
          <div className="row">
            <label>
              start from{' '}
              <select value={startFrom} onChange={(e) => load(e.target.value)} data-testid="start-from">
                <option value="defaults">defaults</option>
                {models.length > 0 && (
                  <optgroup label="models">
                    {models.map((x) => (
                      <option key={x.name} value={`model:${x.name}`}>
                        {x.name}
                      </option>
                    ))}
                  </optgroup>
                )}
                {yamls.length > 0 && (
                  <optgroup label="configs/*.yaml">
                    {yamls.map((y) => (
                      <option key={y.name} value={`yaml:${y.name}`}>
                        {y.name}
                      </option>
                    ))}
                  </optgroup>
                )}
              </select>
            </label>
            <button
              className="primary"
              onClick={submit}
              disabled={!cfg || demo}
              title={demo ? 'Training is disabled in the public demo; run the app locally to train' : undefined}
              data-testid="train-submit"
            >
              Start training
            </button>
          </div>
        </div>
        <Toast msg={msg} setMsg={setMsg} />
        {submittedJob && (
          <p className="hint" data-testid="submitted-status">
            job {String(submittedJob.id)} ({submittedJob.name}): <span className={`status ${submittedJob.status}`}>{submittedJob.status}</span>
            {submittedJob.status === 'running' ? ` · ${Math.round(submittedJob.progress * 100)}%` : ''}
            {submittedJob.error ? ` · ${submittedJob.error}` : ''}
          </p>
        )}
        {cfg && (
          <div className="form-grid">
            {groups.map((g) => (
              <fieldset key={g.title}>
                <legend>{g.title}</legend>
                {g.title === 'General & budget' && (
                  <label>
                    <span>algo</span>
                    <select aria-label="algo" value={getAlgoUi(cfg)} onChange={(e) => setCfg(setAlgoUi(cfg, e.target.value as AlgoUi))}>
                      <option value="dqn">DQN</option>
                      <option value="ddqn">Double DQN</option>
                      <option value="reinforce">REINFORCE</option>
                    </select>
                  </label>
                )}
                {g.paths.map(field)}
              </fieldset>
            ))}
          </div>
        )}
      </section>

      <section className="panel">
        <h2>Jobs</h2>
        <JobsTable jobs={jobs} selected={jobId} onSelect={setJobId} onAct={act} />
      </section>

      {job && <JobCharts key={job.id} job={job} />}
    </div>
  )
}

export function JobsTable({ jobs, selected, onSelect, onAct }: { jobs: Job[]; selected: Job['id'] | null; onSelect: (id: Job['id']) => void; onAct: (j: Job, what: 'stop' | 'relaunch') => void }) {
  const [preview, setPreview] = useState<{ job: Job; traj: Trajectory } | null>(null)
  const [err, setErr] = useState('')
  const doPreview = async (j: Job) => {
    try {
      setErr('')
      const traj = await api<Trajectory>(`/jobs/${j.id}/preview`, { json: { n_agents: 4, n_targets: 20, seed: Math.floor(Math.random() * 1e6) } })
      setPreview({ job: j, traj })
    } catch (e) {
      setErr(String(e))
    }
  }
  if (!jobs.length) return <p className="hint">No jobs yet.</p>
  return (
    <>
      {err && <p className="hint error">{err}</p>}
      <table className="tbl" data-testid="jobs-table">
        <thead>
          <tr>
            <th>name</th>
            <th>kind</th>
            <th>status</th>
            <th style={{ width: '22%' }}>progress</th>
            <th>ETA</th>
            <th>created (local)</th>
            <th />
          </tr>
        </thead>
        <tbody>
          {jobs.map((j) => (
            <tr key={j.id} className={j.id === selected ? 'sel' : ''} onClick={() => onSelect(j.id)}>
              <td title={String(j.id)}>{j.name}</td>
              <td>{j.kind}</td>
              <td>
                <span className={`status ${j.status}`}>{j.status}</span>
                {j.error && <span className="error" title={j.error}> ⚠</span>}
              </td>
              <td>
                <div className="progress">
                  <div style={{ width: `${Math.round((j.progress ?? 0) * 100)}%` }} />
                  <span>{Math.round((j.progress ?? 0) * 100)}%</span>
                </div>
              </td>
              <td>{j.status === 'running' ? fmtDuration(j.eta_s) : '–'}</td>
              <td>{fmtTime(j.created_at)}</td>
              <td className="actions" onClick={(e) => e.stopPropagation()}>
                {(j.status === 'running' || j.status === 'queued') && <button onClick={() => onAct(j, 'stop')}>Stop</button>}
                <button onClick={() => onAct(j, 'relaunch')}>Relaunch</button>
                {j.kind === 'train' && j.status !== 'queued' && <button onClick={() => doPreview(j)}>Preview</button>}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      {preview && <TrajectoryModal traj={preview.traj} title={`preview · ${preview.job.name} (latest weights)`} onClose={() => setPreview(null)} />}
    </>
  )
}

function JobCharts({ job }: { job: Job }) {
  const [metrics, setMetrics] = useState<Metrics>({})
  const [live, setLive] = useState<Job>(job)
  const [smoothing, setSmoothing] = useState(0.9)

  useEffect(() => {
    if (job.kind !== 'train') return
    const sock = new WebSocket(wsUrl(`/ws/train/${job.id}`))
    sock.onmessage = (ev) => {
      const msg = JSON.parse(ev.data)
      if (msg.type === 'metrics')
        setMetrics((cur) => {
          const next = { ...cur }
          for (const [k, s] of Object.entries(msg.data as Metrics)) next[k] = mergeSeries(cur[k], s)
          return next
        })
      else if (msg.type === 'job') setLive(msg.job)
    }
    return () => sock.close()
  }, [job.id, job.kind])

  if (job.kind === 'eval')
    return (
      <section className="panel">
        <h2>{job.name}</h2>
        <p className="hint">Eval job — see the Experiments tab for its results table and box plots.</p>
      </section>
    )

  const charts = TRAIN_CHARTS.filter(([k]) => k !== 'entropy' || metrics.entropy?.length).filter(([k]) => k !== 'val_score' || metrics.val_score?.length)
  return (
    <section className="panel">
      <div className="row spread">
        <h2>
          {job.name} <span className={`status ${live.status}`}>{live.status}</span>
        </h2>
        <label>
          smoothing <b>{smoothing.toFixed(2)}</b>
          <input type="range" aria-label="smoothing (EMA)" min={0} max={0.99} step={0.01} value={smoothing} onChange={(e) => setSmoothing(Number(e.target.value))} />
        </label>
      </div>
      <div className="grid-charts">
        {charts.map(([k, title], i) => (
          <Chart key={k} title={title} smoothing={smoothing} lines={[{ label: k, data: metrics[k] ?? [], color: PALETTE[i % PALETTE.length] }]} />
        ))}
      </div>
    </section>
  )
}
