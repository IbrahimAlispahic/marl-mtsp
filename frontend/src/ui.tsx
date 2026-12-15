// Shared components: uPlot chart, eval table + box plots, trajectory player modal, small hooks.
import { useEffect, useMemo, useRef, useState } from 'react'
import uPlot from 'uplot'
import 'uplot/dist/uPlot.min.css'
import type { EvalRow, Series, Trajectory, XY } from './api'
import { api } from './api'
import { drawBoxes, drawScene } from './draw'
import { AGENT_COLORS, boxStats, ema, fmt, fmtSI, playerTick } from './lib'

export const PALETTE = AGENT_COLORS

/** Poll `fn` every `ms` while mounted (and once immediately). */
export function usePoll(fn: () => void, ms: number, deps: unknown[] = []) {
  const ref = useRef(fn)
  useEffect(() => {
    ref.current = fn
  })
  useEffect(() => {
    ref.current()
    const id = setInterval(() => ref.current(), ms)
    return () => clearInterval(id)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [ms, ...deps])
}

export interface LineSpec {
  label: string
  data: Series
  color: string
}

/** Each input line is drawn raw (thin, faded) + EMA-smoothed. Multiple lines are aligned with uPlot.join. */
export function Chart({ title, lines, smoothing, height = 180 }: { title: string; lines: LineSpec[]; smoothing: number; height?: number }) {
  const box = useRef<HTMLDivElement>(null)
  const plot = useRef<uPlot | null>(null)
  const shape = lines.map((l) => `${l.label}|${l.color}`).join(',')

  const data = useMemo<uPlot.AlignedData>(() => {
    const joined =
      lines.length === 0
        ? ([[]] as uPlot.AlignedData)
        : uPlot.join(lines.map((l) => [l.data.map((p) => p[0]), l.data.map((p) => p[1])] as uPlot.AlignedData))
    const out: (number | null | undefined)[][] = [joined[0] as number[]]
    for (let i = 1; i < joined.length; i++) {
      const raw = joined[i] as (number | null | undefined)[]
      // smooth over the line's own points only, then scatter back onto the joined x axis
      const idx: number[] = []
      raw.forEach((v, k) => v != null && idx.push(k))
      const sm = ema(idx.map((k) => raw[k] as number), smoothing)
      const full: (number | null)[] = raw.map(() => null)
      idx.forEach((k, j) => (full[k] = sm[j]))
      out.push(raw, full)
    }
    return out as uPlot.AlignedData
  }, [lines, smoothing])

  const dataRef = useRef(data)
  dataRef.current = data

  useEffect(() => {
    const el = box.current!
    const series: uPlot.Series[] = [{ label: 'step' }]
    for (const l of lines) {
      series.push({ label: `${l.label} (raw)`, stroke: `${l.color}55`, width: 1, spanGaps: true, show: smoothing > 0 })
      series.push({ label: l.label, stroke: l.color, width: 2, spanGaps: true })
    }
    const axis = { stroke: '#888', grid: { stroke: '#8883', width: 1 }, ticks: { stroke: '#8883' } }
    plot.current = new uPlot(
      {
        title,
        width: el.clientWidth || 400,
        height,
        series,
        legend: { show: lines.length > 1, live: false },
        padding: [null, 28, null, null], // room for the last x tick label
        scales: { x: { time: false } },
        axes: [{ ...axis, values: (_u, splits) => splits.map(fmtSI) }, { ...axis, size: 56 }],
        cursor: { drag: { x: true, y: false } },
      },
      dataRef.current,
      el,
    )
    const ro = new ResizeObserver(() => plot.current?.setSize({ width: el.clientWidth, height }))
    ro.observe(el)
    return () => {
      ro.disconnect()
      plot.current?.destroy()
      plot.current = null
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [shape, title, height])

  useEffect(() => {
    const p = plot.current
    if (!p) return
    p.setData(data)
    for (let i = 0; i < lines.length; i++) p.setSeries(1 + 2 * i, { show: smoothing > 0 })
  }, [data, lines.length, smoothing, shape])

  return <div className="chart" ref={box} />
}

export function EvalTable({ rows }: { rows: EvalRow[] }) {
  return (
    <table className="tbl" data-testid="eval-table">
      <thead>
        <tr>
          <th>policy</th>
          <th>N×M</th>
          <th>episodes</th>
          <th>success</th>
          <th>median len</th>
          <th>mean len</th>
          <th>path len</th>
          <th>opt. gap</th>
          <th>collisions</th>
          <th>reward</th>
        </tr>
      </thead>
      <tbody>
        {rows.map((r, i) => (
          <tr key={i}>
            <td>{r.policy}</td>
            <td>
              {r.n_agents}×{r.n_targets}
            </td>
            <td>{r.episodes}</td>
            <td>{fmt(r.success_rate * 100, 1)}%</td>
            <td>{fmt(r.median_length, 0)}</td>
            <td>{fmt(r.mean_length, 1)}</td>
            <td>{fmt(r.mean_path_length, 2)}</td>
            <td>{r.optimality_gap == null ? '–' : `${fmt(r.optimality_gap * 100, 1)}%`}</td>
            <td>{fmt(r.collisions_mean, 2)}</td>
            <td>{fmt(r.reward_mean, 1)}</td>
          </tr>
        ))}
      </tbody>
    </table>
  )
}

function BoxCanvas({ rows, title, policies }: { rows: EvalRow[]; title: string; policies: string[] }) {
  const ref = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    const draw = () =>
      drawBoxes(
        ref.current!,
        policies.map((p, i) => ({
          label: p,
          color: PALETTE[i % PALETTE.length],
          stats: boxStats(rows.find((r) => r.policy === p)?.lengths ?? []),
        })),
        title,
      )
    draw()
    window.addEventListener('resize', draw)
    return () => window.removeEventListener('resize', draw)
  }, [rows, title, policies])
  return <canvas ref={ref} className="boxplot" />
}

/** Box plots of episode lengths: one canvas per (N, M) config, one box per policy. */
export function BoxPlots({ rows }: { rows: EvalRow[] }) {
  const policies = useMemo(() => [...new Set(rows.map((r) => r.policy))], [rows])
  const configs = [...new Set(rows.map((r) => `${r.n_agents}x${r.n_targets}`))]
  return (
    <>
      <div className="legend" aria-label="box plot legend">
        {policies.map((p, i) => (
          <span key={p}>
            <span className="swatch" style={{ background: PALETTE[i % PALETTE.length] }} /> {p}
          </span>
        ))}
      </div>
      {/* ~80px per box so labels stay readable; full names are in the legend above */}
      <div className="grid-auto" style={{ gridTemplateColumns: `repeat(auto-fill, minmax(min(100%, ${Math.max(340, 80 * policies.length)}px), 1fr))` }}>
      {configs.map((c) => (
        <BoxCanvas key={c} title={`episode length, N×M = ${c.replace('x', '×')}`} rows={rows.filter((r) => `${r.n_agents}x${r.n_targets}` === c)} policies={policies} />
      ))}
      </div>
    </>
  )
}

/** Plays a Trajectory locally (no server), e.g. a training preview. */
export function TrajectoryModal({ traj, onClose, title }: { traj: Trajectory; onClose: () => void; title: string }) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const [pos, setPosState] = useState(0)
  const posRef = useRef(0)
  const setPos = (p: number) => {
    posRef.current = p
    setPosState(p)
  }
  const [playing, setPlaying] = useState(true)
  const [speed, setSpeed] = useState(60)
  const n = traj.frames.length
  const idx = Math.floor(pos)

  useEffect(() => {
    if (!playing) return
    let last = performance.now()
    let raf = 0
    const tick = (now: number) => {
      const r = playerTick(posRef.current, (now - last) / 1000, speed, n)
      last = now
      posRef.current = r.pos
      setPosState(r.pos)
      if (r.done) setPlaying(false)
      else raf = requestAnimationFrame(tick)
    }
    raf = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(raf)
  }, [playing, speed, n])

  useEffect(() => {
    const f = traj.frames[idx]
    if (!canvas.current || !f) return
    drawScene(canvas.current, {
      frame: f,
      layout: traj.layout,
      history: traj.frames.slice(0, idx + 1).map((fr) => fr.positions as XY[]),
      refRoutes: traj.reference_routes ?? null,
      show: { visit: true, collision: false, assign: true, routes: false },
      selected: -1,
      visitR: 0.05,
      collisionR: 0.03,
    })
  }, [idx, traj])

  const f = traj.frames[idx]
  return (
    <div className="modal-bg" onClick={onClose}>
      <div className="modal" onClick={(e) => e.stopPropagation()}>
        <div className="row spread">
          <h3>{title}</h3>
          <button onClick={onClose}>✕</button>
        </div>
        <canvas ref={canvas} className="sim-canvas" style={{ width: 480 }} />
        <div className="row">
          <button onClick={() => (idx >= n - 1 ? (setPos(0), setPlaying(true)) : setPlaying(!playing))}>{playing ? 'Pause' : idx >= n - 1 ? 'Replay' : 'Play'}</button>
          <input type="range" aria-label="frame" min={0} max={Math.max(0, n - 1)} value={idx} onChange={(e) => (setPlaying(false), setPos(Number(e.target.value)))} style={{ flex: 1 }} />
          <label>
            speed {speed}
            <input type="range" aria-label="playback speed" min={1} max={300} value={speed} onChange={(e) => setSpeed(Number(e.target.value))} />
          </label>
        </div>
        {f && (
          <p className="muted">
            step {f.step}/{f.max_steps} · visited {f.n_visited}/{f.targets.length} · reward {fmt(f.total_reward, 1)} · collisions {f.collisions}
            {f.done ? (f.success ? ' · success' : ' · truncated') : ''}
          </p>
        )}
      </div>
    </div>
  )
}

/** Fixed-position status message (doesn't shift layout); auto-hides. Pass the setState of the message. */
export function Toast({ msg, setMsg }: { msg: string; setMsg: (s: string) => void }) {
  useEffect(() => {
    if (!msg) return
    const t = setTimeout(() => setMsg(''), 6000)
    return () => clearTimeout(t)
  }, [msg, setMsg])
  if (!msg) return null
  return (
    <div className={`toast ${/error|\b[45]\d\d\b/i.test(msg) ? 'error' : ''}`} role="status" onClick={() => setMsg('')} data-testid="toast">
      {msg}
    </div>
  )
}

export function download(name: string, blob: Blob) {
  const a = document.createElement('a')
  a.href = URL.createObjectURL(blob)
  a.download = name
  a.click()
  setTimeout(() => URL.revokeObjectURL(a.href), 1000)
}

// Public demo deployments (MARL_MTSP_DEMO=1) disable training and model deletion server-side.
const demoMode: Promise<boolean> = api<{ demo?: boolean }>('/health').then((h) => !!h.demo, () => false)

export function useDemo(): boolean {
  const [demo, setDemo] = useState(false)
  useEffect(() => {
    void demoMode.then(setDemo)
  }, [])
  return demo
}
