// Simulation page: live /ws/sim session, canvas renderer, manual layout editor, compare mode, exports.
import { useCallback, useEffect, useRef, useState } from 'react'
import type { Frame, LayoutJson, ModelMeta, PolicySpec, Selection, SimConfig, SimServerMsg, Summary, XY } from './api'
import { BASELINE_FALLBACK, api, spec, wsUrl } from './api'
import { type Scene, drawScene } from './draw'
import { AGENT_COLORS, appendFrames, clamp01, fmt, nearest, toWorld, type View } from './lib'
import { download } from './ui'

const VISIT_R = 0.05
const COLLISION_R = 0.03

type Show = Scene['show']
type Sel = Pick<PolicySpec, 'selection' | 'temperature' | 'epsilon'>
type Drag = { kind: 'agents' | 'targets'; i: number; moved: boolean } | null

const keyToSpec = (key: string, s: Pick<PolicySpec, 'selection' | 'temperature' | 'epsilon'>): PolicySpec => {
  const [kind, ...name] = key.split(':')
  return spec(kind as PolicySpec['kind'], name.join(':'), s)
}

export function SimPage({ initialPolicy }: { initialPolicy?: string }) {
  const [models, setModels] = useState<ModelMeta[]>([])
  const [baselines, setBaselines] = useState<string[]>(BASELINE_FALLBACK)
  const [n, setN] = useState(4)
  const [m, setM] = useState(20)
  const [mode, setMode] = useState<SimConfig['layout_mode']>('random')
  const [seed, setSeed] = useState(0)
  const [manual, setManual] = useState<LayoutJson>({ agents: [], targets: [] })
  const [policyKey, setPolicyKey] = useState('')
  const [sel, setSel] = useState<Sel>({ selection: 'softmax', temperature: 0.3, epsilon: 0.05 })
  const [cmpSel, setCmpSel] = useState<Sel>(sel) // compare side has its own selection (e.g. softmax vs argmax)
  const [compare, setCompare] = useState(false)
  const [compareKey, setCompareKey] = useState('baseline:greedy')
  const [speed, setSpeed] = useState(30)
  const [selected, setSelected] = useState(0)
  const [show, setShow] = useState<Show>({ visit: true, collision: false, assign: true, routes: false })
  const [connected, setConnected] = useState(false)
  const [error, setError] = useState('')
  const [init, setInit] = useState<Extract<SimServerMsg, { type: 'init' }> | null>(null)
  const [frames, setFrames] = useState<Frame[]>([])
  const [summaries, setSummaries] = useState<Summary[] | null>(null)
  const [playing, setPlaying] = useState(false)
  const [recording, setRecording] = useState(false)

  const ws = useRef<WebSocket | null>(null)
  const history = useRef<Frame[][]>([[], []])
  const canvases = useRef<(HTMLCanvasElement | null)[]>([null, null])
  const views = useRef<View[]>([])
  const applied = useRef('')
  const appliedConfig = useRef<SimConfig | null>(null)
  const raf = useRef(0)
  const drag = useRef<Drag>(null)
  const recorder = useRef<MediaRecorder | null>(null)

  // ---- data ----
  useEffect(() => {
    api<ModelMeta[]>('/models')
      .then((ms) => {
        setModels(ms)
        setPolicyKey((k) => {
          if (k) return k
          if (initialPolicy) return initialPolicy
          return ms.some((x) => x.name === 'dqn_general') ? 'model:dqn_general' : 'baseline:greedy'
        })
      })
      .catch((e) => {
        setError(String(e))
        setPolicyKey((k) => k || initialPolicy || 'baseline:greedy')
      })
    api<string[]>('/baselines').then(setBaselines, () => {})
  }, [initialPolicy])

  const editing = mode === 'manual' && !playing && (!frames[0] || frames[0].step === 0)

  // ---- config ----
  const buildConfig = (layoutOverride?: LayoutJson): SimConfig => {
    const lay = layoutOverride ?? manual
    const manualMode = mode === 'manual' && lay.agents.length > 0
    return {
      n_agents: manualMode ? lay.agents.length : n,
      n_targets: manualMode ? lay.targets.length : m,
      layout_mode: manualMode ? 'manual' : mode === 'manual' ? 'random' : mode,
      ...(mode === 'seeded' ? { seed } : {}),
      ...(manualMode ? { layout: lay } : {}),
      policy: keyToSpec(policyKey, sel),
      compare_policy: compare ? keyToSpec(compareKey, cmpSel) : null,
      speed,
      selected_agent: selected,
    }
  }
  const layoutKey = (c: SimConfig) => JSON.stringify([c.n_agents, c.n_targets, c.layout_mode, c.seed, c.layout, c.policy.kind, c.policy.name, c.compare_policy?.name ?? null, c.compare_policy?.kind ?? null])

  const send = (msg: object) => {
    if (ws.current?.readyState === WebSocket.OPEN) ws.current.send(JSON.stringify(msg))
  }
  const sendConfig = (layoutOverride?: LayoutJson) => {
    if (!policyKey) return
    const c = buildConfig(layoutOverride)
    applied.current = layoutKey(c)
    appliedConfig.current = c
    setPlaying(false)
    send({ type: 'config', config: c })
  }
  const sendConfigRef = useRef(sendConfig)
  useEffect(() => {
    sendConfigRef.current = sendConfig
  })

  // ---- drawing (once per animation frame, whatever the message rate) ----
  const render = useCallback(() => {
    raf.current = 0
    const latest = history.current.map((h) => h[h.length - 1]).filter(Boolean) as Frame[]
    setFrames(latest)
  }, [])
  const schedule = useCallback(() => {
    if (!raf.current) raf.current = requestAnimationFrame(render)
  }, [render])


  // ---- websocket ----
  useEffect(() => {
    let closed = false
    let retry: ReturnType<typeof setTimeout>
    const connect = () => {
      const sock = new WebSocket(wsUrl('/ws/sim'))
      ws.current = sock
      sock.onopen = () => {
        setConnected(true)
        setError('')
        sendConfigRef.current()
      }
      sock.onclose = () => {
        if (ws.current !== sock) return // stale socket (StrictMode remount)
        setConnected(false)
        if (!closed) retry = setTimeout(connect, 1500)
      }
      sock.onmessage = (ev) => {
        if (ws.current !== sock) return
        const msg = JSON.parse(ev.data) as SimServerMsg
        if (msg.type === 'error') {
          setError(msg.message)
          setPlaying(false)
          return
        }
        if (msg.type === 'init') {
          history.current = msg.frames.map((f) => [f])
          setInit(msg)
          setSummaries(null)
          setPlaying(false)
          setManual((cur) => (cur.agents.length && appliedConfig.current?.layout_mode === 'manual' ? cur : msg.layout))
        } else {
          // every step goes to trail + export buffer; repeated steps (a finished side in compare mode) are skipped
          for (const entry of (msg.type === 'frame' && msg.batch) || []) appendFrames(history.current, entry)
          appendFrames(history.current, msg.frames)
          if (msg.type === 'done') {
            setSummaries(msg.summaries)
            setPlaying(false)
            if (recorder.current?.state === 'recording') recorder.current.stop()
          }
        }
        schedule()
      }
    }
    connect()
    return () => {
      closed = true
      clearTimeout(retry)
      const s = ws.current
      ws.current = null
      s?.close()
    }
  }, [schedule])

  // policy / compare changes rebuild the sim (also sends the first config once models are known)
  useEffect(() => {
    if (connected && policyKey) sendConfigRef.current()
  }, [connected, policyKey, compare, compareKey])

  // live settings
  // live settings; also merged into appliedConfig so the JSON export reflects what is actually running
  const patchApplied = (p: Partial<SimConfig>) => {
    if (appliedConfig.current) appliedConfig.current = { ...appliedConfig.current, ...p }
  }
  useEffect(() => {
    send({ type: 'set', speed })
    patchApplied({ speed })
  }, [speed])
  useEffect(() => {
    send({ type: 'set', ...sel, index: 0 })
    if (appliedConfig.current) patchApplied({ policy: { ...appliedConfig.current.policy, ...sel } })
  }, [sel])
  useEffect(() => {
    if (!compare) return
    send({ type: 'set', ...cmpSel, index: 1 }) // backend SetMsg.index: 1 = compare policy
    const cp = appliedConfig.current?.compare_policy
    if (cp) patchApplied({ compare_policy: { ...cp, ...cmpSel } })
  }, [cmpSel, compare])
  useEffect(() => {
    send({ type: 'set', selected_agent: selected })
    patchApplied({ selected_agent: selected })
  }, [selected])

  // draw canvases whenever state changes
  const drawAll = useCallback(() => {
    const count = compare ? 2 : 1
    for (let i = 0; i < count; i++) {
      const c = canvases.current[i]
      if (!c) continue
      const f = editing ? null : (frames[i] ?? null)
      views.current[i] = drawScene(c, {
        frame: f,
        layout: editing ? manual : (init?.layout ?? null),
        history: editing ? [] : (history.current[i] ?? []).map((x) => x.positions),
        refRoutes: init?.reference_routes ?? null,
        show,
        selected,
        visitR: VISIT_R,
        collisionR: COLLISION_R,
        label: compare ? (init?.policies[i]?.name ?? '') : editing ? 'editing: drag · click = target · shift-click = agent · right-click = delete' : '',
      })
    }
  }, [compare, editing, frames, init, manual, selected, show])
  useEffect(drawAll, [drawAll])
  useEffect(() => {
    const ro = new ResizeObserver(() => drawAll())
    canvases.current.forEach((c) => c && ro.observe(c))
    window.addEventListener('resize', drawAll) // also fired on theme change
    return () => {
      ro.disconnect()
      window.removeEventListener('resize', drawAll)
    }
  }, [drawAll])

  // ---- controls ----
  const control = (action: string) => {
    if (action === 'reset' && mode !== 'manual' && layoutKey(buildConfig()) !== applied.current) {
      sendConfig()
      return
    }
    if (action === 'play' || action === 'run_to_end') setPlaying(true)
    if (action === 'pause' || action === 'reset' || action === 'restart') setPlaying(false)
    send({ type: 'control', action })
  }

  const changeMode = (mo: SimConfig['layout_mode']) => {
    setMode(mo)
    if (mo === 'manual') {
      const lay = init?.layout ?? { agents: [[0.2, 0.2]], targets: [[0.5, 0.5]] }
      setManual(lay)
    }
  }
  // entering manual mode: rebuild with the current layout so the editor starts at step 0
  useEffect(() => {
    if (mode === 'manual' && manual.agents.length) sendConfigRef.current(manual)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [mode])

  // ---- canvas mouse ----
  const worldAt = (e: React.MouseEvent<HTMLCanvasElement>, i: number): XY => {
    const r = e.currentTarget.getBoundingClientRect()
    const v = views.current[i] ?? { size: r.width, pad: 8 }
    return toWorld(v, e.clientX - r.left, e.clientY - r.top)
  }
  const onDown = (e: React.MouseEvent<HTMLCanvasElement>, i: number) => {
    if (e.button !== 0) return
    const p = worldAt(e, i)
    if (!editing) {
      const pos = frames[i]?.positions ?? []
      const hit = nearest(pos, p, 0.05)
      if (hit >= 0) setSelected(hit)
      return
    }
    const a = nearest(manual.agents, p, 0.03)
    const t = a < 0 ? nearest(manual.targets, p, 0.03) : -1
    drag.current = a >= 0 ? { kind: 'agents', i: a, moved: false } : t >= 0 ? { kind: 'targets', i: t, moved: false } : null
    if (!drag.current) {
      const add = e.shiftKey ? 'agents' : 'targets'
      if (manual[add].length >= (add === 'agents' ? 10 : 50)) return
      const next = { ...manual, [add]: [...manual[add], [clamp01(p[0]), clamp01(p[1])]] }
      setManual(next)
      sendConfig(next)
    }
  }
  const onMove = (e: React.MouseEvent<HTMLCanvasElement>, i: number) => {
    const d = drag.current
    if (!d) return
    const [x, y] = worldAt(e, i)
    d.moved = true
    setManual((cur) => ({ ...cur, [d.kind]: cur[d.kind].map((q, k) => (k === d.i ? [clamp01(x), clamp01(y)] : q)) }))
  }
  const onUp = () => {
    if (drag.current?.moved) sendConfig()
    drag.current = null
  }
  const onContext = (e: React.MouseEvent<HTMLCanvasElement>, i: number) => {
    if (!editing) return
    e.preventDefault()
    const p = worldAt(e, i)
    const a = nearest(manual.agents, p, 0.04)
    const t = a < 0 ? nearest(manual.targets, p, 0.04) : -1
    let next = manual
    if (a >= 0 && manual.agents.length > 1) next = { ...manual, agents: manual.agents.filter((_, k) => k !== a) }
    else if (t >= 0 && manual.targets.length > 1) next = { ...manual, targets: manual.targets.filter((_, k) => k !== t) }
    if (next !== manual) {
      setManual(next)
      setSelected((s) => Math.min(s, next.agents.length - 1))
      sendConfig(next)
    }
  }

  // ---- exports ----
  const exportJson = () => {
    const traj = {
      config: appliedConfig.current, // includes live `set` changes
      layout: init?.layout,
      reference_routes: init?.reference_routes,
      frames: history.current[0],
      ...(compare ? { compare_frames: history.current[1] } : {}),
      summaries,
    }
    download(`trajectory_${Date.now()}.json`, new Blob([JSON.stringify(traj)], { type: 'application/json' }))
  }
  const toggleRecording = () => {
    if (recording) return recorder.current?.stop()
    const c = canvases.current[0]
    if (!c || typeof MediaRecorder === 'undefined') return setError('MediaRecorder not supported in this browser')
    const chunks: Blob[] = []
    const rec = new MediaRecorder(c.captureStream(30), { mimeType: MediaRecorder.isTypeSupported('video/webm;codecs=vp9') ? 'video/webm;codecs=vp9' : 'video/webm' })
    rec.ondataavailable = (ev) => ev.data.size && chunks.push(ev.data)
    rec.onstop = () => {
      setRecording(false)
      download(`episode_${Date.now()}.webm`, new Blob(chunks, { type: 'video/webm' }))
    }
    rec.start(250)
    recorder.current = rec
    setRecording(true)
    if (!playing) control('play')
  }

  // ---- render ----
  const nAgentsNow = frames[0]?.positions.length ?? (mode === 'manual' ? manual.agents.length : n)
  const modelOf = (key: string) => models.find((x) => `model:${x.name}` === key)
  const meta = modelOf(policyKey)
  const policyOptions = (
    <>
      <optgroup label="models">
        {models.map((x) => (
          <option key={x.name} value={`model:${x.name}`}>
            {x.name} ({x.algo}, A={x.action_set})
          </option>
        ))}
      </optgroup>
      <optgroup label="baselines">
        {baselines.map((b) => (
          <option key={b} value={`baseline:${b}`}>
            {b}
          </option>
        ))}
      </optgroup>
    </>
  )

  return (
    <div className="sim-layout">
      <aside className="panel controls">
        <h3>Scenario</h3>
        {mode === 'manual' ? (
          <p className="hint">
            {manual.agents.length} agents · {manual.targets.length} targets — edit the layout on the canvas.
          </p>
        ) : (
          <>
            <label>
              agents <b>{n}</b>
              <input data-testid="agents-slider" aria-label="number of agents" type="range" min={1} max={10} value={n} onChange={(e) => setN(Number(e.target.value))} />
            </label>
            <label>
              targets <b>{m}</b>
              <input data-testid="targets-slider" aria-label="number of targets" type="range" min={1} max={50} value={m} onChange={(e) => setM(Number(e.target.value))} />
            </label>
            <p className="hint">N / M / layout apply on reset.</p>
          </>
        )}
        <div className="seg">
          {(['random', 'seeded', 'manual'] as const).map((mo) => (
            <button key={mo} className={mode === mo ? 'on' : ''} onClick={() => changeMode(mo)} data-testid={`layout-${mo}`}>
              {mo}
            </button>
          ))}
        </div>
        {mode === 'seeded' && (
          <label>
            seed <input type="number" aria-label="layout seed" value={seed} onChange={(e) => setSeed(Number(e.target.value))} />
          </label>
        )}

        <h3>Policy</h3>
        <select data-testid="policy-select" aria-label="policy" value={policyKey} onChange={(e) => setPolicyKey(e.target.value)}>
          {policyOptions}
        </select>
        <p className="hint">
          {meta ? `${meta.algo} · action set ${meta.action_set} · ${meta.net?.arch ?? ''}` : 'baseline'}
          {init?.action_names ? ` · actions: ${init.action_names.join(', ')}` : ''}
        </p>
        <SelectionControls value={sel} onChange={setSel} name="policy" />
        <label className="check">
          <input
            type="checkbox"
            aria-label="compare with a second policy"
            data-testid="compare-toggle"
            checked={compare}
            onChange={(e) => {
              if (e.target.checked) setCmpSel(sel) // compare side starts with the main selection
              setCompare(e.target.checked)
            }}
          />{' '}
          compare with
        </label>
        {compare && (
          <>
            <select data-testid="compare-select" aria-label="compare policy" value={compareKey} onChange={(e) => setCompareKey(e.target.value)}>
              {policyOptions}
            </select>
            <SelectionControls value={cmpSel} onChange={setCmpSel} name="compare policy" testid="cmp" />
          </>
        )}

        <h3>Playback</h3>
        <label>
          speed <b>{speed}</b> steps/s
          <input type="range" aria-label="speed in steps per second" min={1} max={300} value={speed} onChange={(e) => setSpeed(Number(e.target.value))} />
        </label>
        <div className="btns">
          <button data-testid="btn-play" className="primary" disabled={!connected} onClick={() => control(playing ? 'pause' : 'play')}>
            {playing ? '❚❚ Pause' : '▶ Play'}
          </button>
          <button data-testid="btn-step" disabled={!connected || playing} onClick={() => control('step')}>
            Step
          </button>
          <button data-testid="btn-reset" disabled={!connected} onClick={() => control('reset')}>
            Reset
          </button>
          <button data-testid="btn-restart" disabled={!connected} onClick={() => control('restart')} title="same layout again">
            Restart
          </button>
          <button data-testid="btn-run-to-end" disabled={!connected} onClick={() => control('run_to_end')}>
            Run to end
          </button>
        </div>

        <h3>Show</h3>
        {(
          [
            ['visit', 'visit radius (0.05)'],
            ['collision', 'collision radius (0.03)'],
            ['assign', 'assignment lines'],
            ['routes', 'classical reference routes'],
          ] as const
        ).map(([k, label]) => (
          <label className="check" key={k}>
            <input type="checkbox" aria-label={`show ${label}`} checked={show[k]} onChange={(e) => setShow({ ...show, [k]: e.target.checked })} /> {label}
          </label>
        ))}

        <h3>Export</h3>
        <div className="btns">
          <button onClick={exportJson} disabled={!history.current[0].length}>
            JSON trajectory
          </button>
          <button onClick={toggleRecording} className={recording ? 'danger' : ''}>
            {recording ? '■ Stop & save' : '● Record WebM'}
          </button>
        </div>
        <p className="hint">WebM records the {compare ? 'left' : ''} canvas while playing (stops at episode end). No GIF export — WebM only.</p>
      </aside>

      <main className={`canvases ${compare ? 'two' : ''}`}>
        {!connected && <div className="banner">connecting to /ws/sim…</div>}
        {error && <div className="banner error">{error}</div>}
        {[0, ...(compare ? [1] : [])].map((i) => (
          <canvas
            key={i}
            ref={(el) => {
              canvases.current[i] = el
            }}
            data-testid={`sim-canvas-${i}`}
            className={`sim-canvas ${editing ? 'editing' : ''}`}
            onMouseDown={(e) => onDown(e, i)}
            onMouseMove={(e) => onMove(e, i)}
            onMouseUp={onUp}
            onMouseLeave={onUp}
            onContextMenu={(e) => onContext(e, i)}
          />
        ))}
      </main>

      <aside className="panel stats">
        {(frames.length ? frames : [null]).map((f, i) => (
          <Stats key={i} f={f} title={compare ? (init?.policies[i]?.name ?? `policy ${i}`) : ''} idx={i} selected={selected} onSelect={setSelected} summary={summaries?.[i]} />
        ))}
        <Scores f={frames[0]} names={init?.action_names ?? []} selected={Math.min(selected, nAgentsNow - 1)} isModel={init?.policies[0]?.kind === 'model'} />
      </aside>
    </div>
  )
}

function Stats({ f, title, idx, selected, onSelect, summary }: { f: Frame | null; title: string; idx: number; selected: number; onSelect: (i: number) => void; summary?: Summary }) {
  const tid = (s: string) => (idx === 0 ? s : `${s}-${idx}`)
  return (
    <section>
      {title && <h3>{title}</h3>}
      <div className="kv">
        <span>step</span>
        <b data-testid={tid('step')}>
          {f?.step ?? 0} / {f?.max_steps ?? '–'}
        </b>
        <span>targets visited</span>
        <b>
          <span data-testid={tid('targets-visited')}>{f?.n_visited ?? 0}</span> / {f?.targets.length ?? '–'}
        </b>
        <span>total reward</span>
        <b>{fmt(f?.total_reward, 1)}</b>
        <span>collisions</span>
        <b>{f?.collisions ?? 0}</b>
        {summary && (
          <>
            <span>result</span>
            <b data-testid={tid('result')} className={summary.success ? 'ok' : 'bad'}>
              {summary.success ? 'success' : 'truncated'} · {summary.length} steps · path {fmt(summary.path_length, 2)}
            </b>
          </>
        )}
      </div>
      {f && (
        <table className="tbl compact">
          <thead>
            <tr>
              <th>agent</th>
              <th>reward</th>
              <th>path</th>
              <th>target</th>
            </tr>
          </thead>
          <tbody>
            {f.positions.map((_, i) => (
              <tr key={i} className={i === selected ? 'sel' : ''} onClick={() => onSelect(i)}>
                <td>
                  <span className="swatch" style={{ background: AGENT_COLORS[i % AGENT_COLORS.length] }} /> {i}
                </td>
                <td>{fmt(f.cum_rewards[i], 1)}</td>
                <td>{fmt(f.path_lengths[i], 2)}</td>
                <td>{f.assignments[i] >= 0 ? f.assignments[i] : '–'}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </section>
  )
}

function SelectionControls({ value, onChange, name, testid = 'sel' }: { value: Sel; onChange: (v: Sel) => void; name: string; testid?: string }) {
  return (
    <>
      <div className="seg" role="group" aria-label={`${name} action selection`}>
        {(['softmax', 'argmax', 'epsilon'] as const).map((s) => (
          <button key={s} className={value.selection === s ? 'on' : ''} aria-pressed={value.selection === s} onClick={() => onChange({ ...value, selection: s as Selection })} data-testid={`${testid}-${s}`}>
            {s}
          </button>
        ))}
      </div>
      {value.selection === 'softmax' && (
        <label>
          temperature <b>{value.temperature.toFixed(2)}</b>
          <input type="range" aria-label={`${name} softmax temperature`} min={0.01} max={2} step={0.01} value={value.temperature} onChange={(e) => onChange({ ...value, temperature: Number(e.target.value) })} />
        </label>
      )}
      {value.selection === 'epsilon' && (
        <label>
          ε <input type="number" aria-label={`${name} epsilon`} min={0} max={1} step={0.01} value={value.epsilon} onChange={(e) => onChange({ ...value, epsilon: Number(e.target.value) })} />
        </label>
      )}
    </>
  )
}

function Scores({ f, names, selected, isModel }: { f?: Frame; names: string[]; selected: number; isModel: boolean }) {
  const sc = f?.scores
  if (!sc) return <p className="hint">{isModel ? 'Q-values / probabilities: waiting for first step…' : 'No Q-values / probabilities for baseline policies.'}</p>
  const lo = sc.kind === 'probs' ? 0 : Math.min(...sc.values)
  const hi = sc.kind === 'probs' ? 1 : Math.max(...sc.values)
  const chosen = f.actions[sc.agent]
  return (
    <section>
      <h3>
        agent {sc.agent} · {sc.kind === 'q' ? 'Q-values' : 'action probabilities'}
        {sc.agent !== selected ? ' (updating…)' : ''}
      </h3>
      <div className="bars" data-testid="scores">
        {sc.values.map((v, a) => (
          <div key={a} className={`bar ${a === chosen ? 'chosen' : ''}`}>
            <span className="name">{names[a] ?? a}</span>
            <span className="track">
              <span className="fill" style={{ width: `${hi > lo ? ((v - lo) / (hi - lo)) * 100 : 100}%` }} />
            </span>
            <span className="val">{fmt(v, sc.kind === 'q' ? 2 : 3)}</span>
          </div>
        ))}
      </div>
    </section>
  )
}
