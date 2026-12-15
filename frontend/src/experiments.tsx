// Experiments page: run overlays, shipped ablation groups, presets, batch evaluation.
import { useEffect, useMemo, useState } from 'react'
import type { Job, Metrics, ModelMeta, PolicySpec, Preset, Run, Selection } from './api'
import { BASELINE_FALLBACK, DEFAULT_GRID, api, spec } from './api'
import { fmtTime, formatGrid, parseGrid, presetOf } from './lib'
import { BoxPlots, Chart, EvalTable, PALETTE, Toast, usePoll } from './ui'

const METRIC_KEYS = ['episode_reward', 'episode_length', 'success', 'collisions', 'val_score', 'loss', 'mean_q', 'epsilon', 'curriculum_level', 'entropy', 'lr', 'n_agents_max', 'n_targets_max']

export function ExperimentsPage() {
  const [runs, setRuns] = useState<Run[]>([])
  const [presets, setPresets] = useState<Preset[]>([])
  const [picked, setPicked] = useState<string[]>([])
  const [key, setKey] = useState('episode_reward')
  const [smoothing, setSmoothing] = useState(0.9)
  const [cache, setCache] = useState<Record<string, Metrics>>({}) // `${run}|${key}` -> metrics
  const [msg, setMsg] = useState('')

  useEffect(() => {
    api<Run[]>('/runs').then(setRuns, (e) => setMsg(String(e)))
    api<Preset[]>('/presets').then(setPresets, () => {})
  }, [])

  const shipped = useMemo(() => runs.filter((r) => r.shipped), [runs])
  const groups = useMemo(() => {
    const ids = presets.map((p) => p.id)
    const g = new Map<string, Run[]>()
    for (const r of shipped) {
      const p = presetOf(r.name, ids) ?? 'shipped (other)'
      g.set(p, [...(g.get(p) ?? []), r])
    }
    return [...g.entries()]
  }, [shipped, presets])

  // fetch the chosen metric for picked + shipped runs (cached per run/key)
  const wanted = useMemo(() => [...new Set([...picked, ...shipped.map((r) => r.name)])], [picked, shipped])
  useEffect(() => {
    for (const r of wanted) {
      const ck = `${r}|${key}`
      if (cache[ck]) continue
      setCache((c) => ({ ...c, [ck]: {} }))
      api<Metrics>(`/runs/${encodeURIComponent(r)}/metrics?keys=${key}`).then(
        (mt) => setCache((c) => ({ ...c, [ck]: mt })),
        () => {},
      )
    }
  }, [wanted, key, cache])

  const lines = (names: string[]) => names.map((n, i) => ({ label: n, data: cache[`${n}|${key}`]?.[key] ?? [], color: PALETTE[i % PALETTE.length] }))

  const launchPreset = async (id: string, variant: string) => {
    try {
      const jobs = await api<Job[]>(`/presets/${encodeURIComponent(id)}?variant=${variant}`, { method: 'POST' })
      setMsg(`queued ${jobs.length} job(s) for preset ${id} (${variant}) — follow them on the Training tab`)
    } catch (e) {
      setMsg(String(e))
    }
  }

  const toggle = (name: string) => setPicked((p) => (p.includes(name) ? p.filter((x) => x !== name) : [...p, name]))

  return (
    <div className="page">
      <Toast msg={msg} setMsg={setMsg} />
      <section className="panel">
        <div className="row spread">
          <h2>Learning curves</h2>
          <div className="row">
            <label>
              metric{' '}
              <select aria-label="metric" value={key} onChange={(e) => setKey(e.target.value)} data-testid="metric-key">
                {METRIC_KEYS.map((k) => (
                  <option key={k}>{k}</option>
                ))}
              </select>
            </label>
            <label>
              smoothing <b>{smoothing.toFixed(2)}</b>
              <input type="range" aria-label="smoothing (EMA)" min={0} max={0.99} step={0.01} value={smoothing} onChange={(e) => setSmoothing(Number(e.target.value))} />
            </label>
          </div>
        </div>
        <div className="split">
          <div className="run-list">
            {runs.length === 0 && <p className="hint">No runs.</p>}
            {runs.map((r) => (
              <label key={r.name} className="check">
                <input type="checkbox" aria-label={`overlay run ${r.name}`} checked={picked.includes(r.name)} onChange={() => toggle(r.name)} />
                <span title={r.name}>{r.name}</span>
                <span className={`status ${r.status}`}>{r.status}</span>
                {r.shipped && <span className="tag">shipped</span>}
              </label>
            ))}
          </div>
          <div style={{ flex: 1, minWidth: 0 }}>
            {picked.length ? <Chart title={`${key} — selected runs`} lines={lines(picked)} smoothing={smoothing} height={300} /> : <p className="hint">Select runs to overlay their curves.</p>}
          </div>
        </div>
      </section>

      <section className="panel">
        <h2>Ablation presets</h2>
        <div className="presets">
          {presets.map((p) => (
            <div key={p.id} className="preset">
              <b>{p.title}</b>
              {p.description && <span className="hint">{p.description}</span>}
              <span className="hint">
                {p.kind === 'eval' ? 'eval preset' : 'arms'}: {(p.arms ?? (Array.isArray(p.runs) ? p.runs : Object.values(p.runs).flat())).join(', ')}
              </span>
              <div className="btns">
                {p.variants.map((v) => (
                  <button key={v} onClick={() => launchPreset(p.id, v)} data-testid={`preset-${p.id}-${v}`}>
                    {v}
                  </button>
                ))}
              </div>
            </div>
          ))}
          {presets.length === 0 && <p className="hint">No presets.</p>}
        </div>
        {groups.length > 0 && (
          <>
            <h3>Shipped runs ({key})</h3>
            <div className="grid-charts">
              {groups.map(([g, rs]) => (
                <Chart key={g} title={presets.find((p) => p.id === g)?.title ?? g} lines={lines(rs.map((r) => r.name))} smoothing={smoothing} />
              ))}
            </div>
          </>
        )}
      </section>

      <EvalSection />
    </div>
  )
}

function EvalSection() {
  const [models, setModels] = useState<ModelMeta[]>([])
  const [baselines, setBaselines] = useState<string[]>(BASELINE_FALLBACK)
  const [pickedModels, setPickedModels] = useState<string[]>([])
  const [pickedBaselines, setPickedBaselines] = useState<string[]>(['greedy', 'classical'])
  const [selection, setSelection] = useState<Selection>('softmax')
  const [temperature, setTemperature] = useState(0.3)
  const [gridText, setGridText] = useState(formatGrid(DEFAULT_GRID))
  const [episodes, setEpisodes] = useState(100)
  const [seed, setSeed] = useState(10000)
  const [jobs, setJobs] = useState<Job[]>([])
  const [shownId, setShownId] = useState<string | null>(null) // stringified Job['id']
  const [msg, setMsg] = useState('')

  useEffect(() => {
    api<ModelMeta[]>('/models').then((ms) => {
      setModels(ms)
      setPickedModels([ms.find((x) => x.name === 'dqn_general')?.name ?? ms[0]?.name].filter((x): x is string => Boolean(x)))
    }, () => {})
    api<string[]>('/baselines').then(setBaselines, () => {})
  }, [])

  const evalJobs = jobs.filter((j) => j.kind === 'eval')
  const pending = evalJobs.some((j) => j.status === 'queued' || j.status === 'running')
  usePoll(() => {
    api<Job[]>('/jobs').then(setJobs, () => {})
  }, pending ? 1000 : 4000, [pending])

  const shown = evalJobs.find((j) => String(j.id) === shownId) ?? evalJobs.find((j) => j.status === 'finished') ?? null

  const submit = async () => {
    let grid
    try {
      grid = parseGrid(gridText)
    } catch (e) {
      return setMsg(String(e))
    }
    const policies: PolicySpec[] = [
      ...pickedModels.map((n) => spec('model', n, { selection, temperature })),
      ...pickedBaselines.map((n) => spec('baseline', n)),
    ]
    if (!policies.length) return setMsg('pick at least one policy')
    try {
      const job = await api<Job>('/jobs/eval', { json: { policies, grid, episodes, seed } })
      setJobs((js) => [job, ...js])
      setShownId(String(job.id))
    } catch (e) {
      setMsg(String(e))
    }
  }

  const toggle = (set: (f: (x: string[]) => string[]) => void, n: string) => set((x) => (x.includes(n) ? x.filter((y) => y !== n) : [...x, n]))

  return (
    <section className="panel">
      <h2>Batch evaluation</h2>
      <div className="row wrap top">
        <fieldset>
          <legend>models</legend>
          {models.map((x) => (
            <label key={x.name} className="check">
              <input type="checkbox" aria-label={`evaluate model ${x.name}`} checked={pickedModels.includes(x.name)} onChange={() => toggle(setPickedModels, x.name)} /> {x.name}
            </label>
          ))}
          {models.length === 0 && <p className="hint">no models</p>}
        </fieldset>
        <fieldset>
          <legend>baselines</legend>
          {baselines.map((b) => (
            <label key={b} className="check">
              <input type="checkbox" aria-label={`evaluate baseline ${b}`} checked={pickedBaselines.includes(b)} onChange={() => toggle(setPickedBaselines, b)} /> {b}
            </label>
          ))}
        </fieldset>
        <fieldset>
          <legend>settings</legend>
          <label>
            <span>selection (models)</span>
            <select value={selection} onChange={(e) => setSelection(e.target.value as Selection)}>
              <option>argmax</option>
              <option>softmax</option>
              <option>epsilon</option>
            </select>
          </label>
          {selection === 'softmax' && (
            <label>
              <span>temperature</span>
              <input type="number" step={0.05} min={0.01} max={2} value={temperature} onChange={(e) => setTemperature(Number(e.target.value))} />
            </label>
          )}
          <label>
            <span>grid N×M</span>
            <input value={gridText} onChange={(e) => setGridText(e.target.value)} data-testid="eval-grid" />
          </label>
          <label>
            <span>episodes</span>
            <input type="number" min={1} value={episodes} onChange={(e) => setEpisodes(Number(e.target.value))} />
          </label>
          <label>
            <span>seed</span>
            <input type="number" value={seed} onChange={(e) => setSeed(Number(e.target.value))} />
          </label>
          <button className="primary" onClick={submit} data-testid="eval-submit">
            Run evaluation
          </button>
        </fieldset>
      </div>
      <Toast msg={msg} setMsg={setMsg} />

      {evalJobs.length > 0 && (
        <label>
          results of{' '}
          <select aria-label="eval job" value={shown?.id ?? ''} onChange={(e) => setShownId(e.target.value)}>
            {evalJobs.map((j) => (
              <option key={j.id} value={j.id}>
                {j.name} · {j.status} · {fmtTime(j.created_at)}
              </option>
            ))}
          </select>
        </label>
      )}
      {shown && shown.status !== 'finished' && (
        <p className="hint">
          {shown.status} {Math.round((shown.progress ?? 0) * 100)}% {shown.error ?? ''}
        </p>
      )}
      {shown?.result?.rows && (
        <>
          <EvalTable rows={shown.result.rows} />
          <BoxPlots rows={shown.result.rows} />
        </>
      )}
    </section>
  )
}
