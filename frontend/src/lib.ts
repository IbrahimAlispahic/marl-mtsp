// Pure logic (unit-tested in lib.test.ts): smoothing, box-plot stats, coordinates, frame player, config form mapping.
import type { Frame, Series, TrainConfig, XY } from './api'

// ---- smoothing ----

/** TensorBoard-style EMA: s_t = a*s_{t-1} + (1-a)*x_t, debiased so early points aren't pulled to 0. NaN/null pass through. */
export function ema(values: readonly (number | null)[], alpha: number): (number | null)[] {
  if (alpha <= 0) return values.slice()
  let s = 0
  let w = 0
  return values.map((x) => {
    if (x == null || !Number.isFinite(x)) return null
    s = alpha * s + (1 - alpha) * x
    w = alpha * w + (1 - alpha)
    return s / w
  })
}

/** Append incoming points whose step is newer than the last known one (WS pushes may overlap). */
export function mergeSeries(a: Series | undefined, b: Series): Series {
  if (!a?.length) return b.slice()
  const last = a[a.length - 1][0]
  const fresh = b.filter((p) => p[0] > last)
  return fresh.length ? a.concat(fresh) : a
}

// ---- sim frames ----

/**
 * Append the frames of one server message to per-policy histories (mutates `hist`).
 * Accepts one Frame per policy or a list of Frames per policy (batched / skipped intermediate steps);
 * frames not newer than the last kept step are dropped.
 */
export function appendFrames(hist: Frame[][], frames: readonly (Frame | readonly Frame[])[]): void {
  frames.forEach((entry, i) => {
    const h = (hist[i] ??= [])
    for (const f of Array.isArray(entry) ? entry : [entry as Frame]) if (!h.length || h[h.length - 1].step < f.step) h.push(f)
  })
}

/** Backend timestamps are UTC ISO strings (offset optional) → local "YYYY-MM-DD HH:MM:SS"-ish. */
export function fmtTime(iso: string | null | undefined): string {
  if (!iso) return '–'
  const d = new Date(/[zZ]|[+-]\d\d:?\d\d$/.test(iso) ? iso : `${iso}Z`)
  if (Number.isNaN(d.getTime())) return iso
  const p = (x: number) => String(x).padStart(2, '0')
  return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())} ${p(d.getHours())}:${p(d.getMinutes())}:${p(d.getSeconds())}`
}

// ---- box plots ----

export interface BoxStats {
  min: number
  q1: number
  median: number
  q3: number
  max: number
  n: number
}

/** Linear-interpolated quantile (numpy default) of a sorted array. */
export function quantile(sorted: readonly number[], q: number): number {
  if (!sorted.length) return NaN
  const pos = (sorted.length - 1) * q
  const lo = Math.floor(pos)
  const hi = Math.ceil(pos)
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo)
}

export function boxStats(values: readonly number[]): BoxStats | null {
  if (!values.length) return null
  const s = [...values].sort((x, y) => x - y)
  return {
    min: s[0],
    q1: quantile(s, 0.25),
    median: quantile(s, 0.5),
    q3: quantile(s, 0.75),
    max: s[s.length - 1],
    n: s.length,
  }
}

// ---- world <-> canvas (world is [0,1]², y up; canvas y down) ----

export interface View {
  size: number
  pad: number
}

export function toCanvas(v: View, x: number, y: number): XY {
  const s = v.size - 2 * v.pad
  return [v.pad + x * s, v.size - v.pad - y * s]
}

export function toWorld(v: View, cx: number, cy: number): XY {
  const s = v.size - 2 * v.pad
  return [(cx - v.pad) / s, (v.size - v.pad - cy) / s]
}

export const clamp01 = (x: number) => Math.min(1, Math.max(0, x))

/** Index of the nearest point within radius r (world units), or -1. */
export function nearest(points: readonly XY[], p: XY, r: number): number {
  let best = -1
  let bd = r * r
  points.forEach(([x, y], i) => {
    const d = (x - p[0]) ** 2 + (y - p[1]) ** 2
    if (d <= bd) {
      bd = d
      best = i
    }
  })
  return best
}

// ---- local frame player (trajectory previews) ----

/** Advance a fractional frame cursor by dt seconds at `speed` frames/s; stops at the last frame. */
export function playerTick(pos: number, dtS: number, speed: number, nFrames: number): { pos: number; done: boolean } {
  const end = Math.max(0, nFrames - 1)
  const next = Math.min(end, pos + dtS * speed)
  return { pos: next, done: next >= end }
}

// ---- grid text "1x5, 4x20" ----

export function parseGrid(text: string): XY[] {
  return text
    .split(/[,;\s]+/)
    .filter(Boolean)
    .map((t) => {
      const m = /^(\d+)\s*[x×]\s*(\d+)$/i.exec(t)
      if (!m) throw new Error(`bad grid entry "${t}" (use NxM)`)
      return [Number(m[1]), Number(m[2])] as XY
    })
}

export const formatGrid = (g: readonly (readonly number[])[]) => g.map(([n, m]) => `${n}x${m}`).join(', ')

// ---- TrainConfig <-> form ----

export type FieldKind = 'bool' | 'number' | 'nullable-number' | 'text' | 'enum' | 'numlist' | 'pairs' | 'model'

export const ENUMS: Record<string, (string | number)[]> = {
  eval_selection: ['softmax', 'argmax'],
  'layout.mode': ['random', 'seeded'],
  'env.action_set': [9, 4],
  'reward.progress_mode': ['sign', 'potential', 'none'],
  'net.arch': ['mlp', 'attention'],
  'dqn.target_update': ['soft', 'hard'],
}
const NULLABLE_NUMBERS = new Set(['wall_time_s', 'dqn.lr_final'])

export function fieldKind(path: string, value: unknown): FieldKind {
  if (path === 'warm_start') return 'model'
  if (ENUMS[path]) return 'enum'
  if (NULLABLE_NUMBERS.has(path)) return 'nullable-number'
  if (typeof value === 'boolean') return 'bool'
  if (typeof value === 'number') return 'number'
  if (Array.isArray(value)) return value.some(Array.isArray) ? 'pairs' : 'numlist'
  return 'text'
}

const isObj = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null && !Array.isArray(v)

/** Leaf paths of a nested config, in declaration order. */
export function flatten(cfg: TrainConfig, prefix = ''): [string, unknown][] {
  return Object.entries(cfg).flatMap(([k, v]) =>
    isObj(v) ? flatten(v, `${prefix}${k}.`) : [[`${prefix}${k}`, v] as [string, unknown]],
  )
}

export function getPath(cfg: TrainConfig, path: string): unknown {
  return path.split('.').reduce<unknown>((o, k) => (isObj(o) ? o[k] : undefined), cfg)
}

/** Immutable set. */
export function setPath(cfg: TrainConfig, path: string, value: unknown): TrainConfig {
  const [k, ...rest] = path.split('.')
  return { ...cfg, [k]: rest.length ? setPath(isObj(cfg[k]) ? cfg[k] : {}, rest.join('.'), value) : value }
}

/** Overlay a partial config (e.g. a YAML) onto the defaults. */
export function deepMerge(base: TrainConfig, over: TrainConfig): TrainConfig {
  const out: TrainConfig = { ...base }
  for (const [k, v] of Object.entries(over ?? {})) out[k] = isObj(v) && isObj(base[k]) ? deepMerge(base[k], v) : v
  return out
}

export function formatField(kind: FieldKind, value: unknown): string {
  if (value == null) return ''
  if (kind === 'numlist') return (value as number[]).join(', ')
  if (kind === 'pairs') return formatGrid(value as number[][])
  return String(value)
}

/** Parse a form input string back into the config value. Throws on invalid input. */
export function parseField(kind: FieldKind, text: string): unknown {
  const t = text.trim()
  switch (kind) {
    case 'number':
    case 'nullable-number': {
      if (t === '' && kind === 'nullable-number') return null
      const n = Number(t)
      if (t === '' || !Number.isFinite(n)) throw new Error(`not a number: "${text}"`)
      return n
    }
    case 'numlist':
      return t
        .split(/[,\s]+/)
        .filter(Boolean)
        .map((x) => {
          const n = Number(x)
          if (!Number.isFinite(n)) throw new Error(`not a number: "${x}"`)
          return n
        })
    case 'pairs':
      return parseGrid(t)
    case 'model':
      return t === '' ? null : t
    case 'bool':
      return t === 'true'
    default:
      return t
  }
}

export type AlgoUi = 'dqn' | 'ddqn' | 'reinforce'

export function getAlgoUi(cfg: TrainConfig): AlgoUi {
  if (cfg.algo === 'reinforce') return 'reinforce'
  return cfg.dqn?.double ? 'ddqn' : 'dqn'
}

export function setAlgoUi(cfg: TrainConfig, ui: AlgoUi): TrainConfig {
  if (ui === 'reinforce') return { ...cfg, algo: 'reinforce' }
  return setPath({ ...cfg, algo: 'dqn' }, 'dqn.double', ui === 'ddqn')
}

const ABLATION = ['dqn.target_update', 'dqn.hard_update_every', 'dqn.weight_decay', 'dqn.double', 'dqn.prioritized', 'dqn.per_alpha', 'dqn.per_beta']

export const GROUPS: { title: string; match: (p: string) => boolean }[] = [
  { title: 'Ablation toggles', match: (p) => ABLATION.includes(p) },
  { title: 'Network', match: (p) => p.startsWith('net.') || p === 'dqn.dueling' },
  { title: 'Layout & fixed size', match: (p) => p.startsWith('layout.') || p === 'n_agents' || p === 'n_targets' },
  { title: 'Curriculum', match: (p) => p.startsWith('curriculum.') },
  { title: 'Reward weights', match: (p) => p.startsWith('reward.') },
  { title: 'Env / observation', match: (p) => p.startsWith('env.') },
  { title: 'DQN', match: (p) => p.startsWith('dqn.') },
  { title: 'REINFORCE', match: (p) => p.startsWith('reinforce.') },
  { title: 'General & budget', match: () => true },
]

/** Group every leaf path of the config (first matching group wins; 'algo' is rendered separately). */
export function groupFields(cfg: TrainConfig): { title: string; paths: string[] }[] {
  const groups = GROUPS.map((g) => ({ title: g.title, paths: [] as string[] }))
  for (const [p] of flatten(cfg)) {
    if (p === 'algo') continue
    groups[GROUPS.findIndex((g) => g.match(p))].paths.push(p)
  }
  const order = ['General & budget', 'Layout & fixed size', 'Curriculum', 'Reward weights', 'Env / observation', 'Network', 'DQN', 'REINFORCE', 'Ablation toggles']
  return order.map((t) => groups.find((g) => g.title === t)!).filter((g) => g.paths.length)
}

// ---- misc ----

export function presetOf(run: string, presetIds: readonly string[]): string | null {
  if (!run.startsWith('abl_')) return null
  const rest = run.slice(4)
  const hit = [...presetIds].sort((a, b) => b.length - a.length).find((id) => rest.startsWith(`${id}_`) || rest === id)
  return hit ?? rest.split('_')[0]
}

export function fmtDuration(s: number | null | undefined): string {
  if (s == null || !Number.isFinite(s)) return '–'
  s = Math.round(s)
  if (s < 60) return `${s}s`
  if (s < 3600) return `${Math.floor(s / 60)}m ${s % 60}s`
  return `${Math.floor(s / 3600)}h ${Math.floor((s % 3600) / 60)}m`
}

/** Compact axis label: 1500000 → "1.5M", 2000 → "2k". */
export function fmtSI(x: number): string {
  const a = Math.abs(x)
  if (a >= 1e6) return `${+(x / 1e6).toFixed(2)}M`
  if (a >= 1e3) return `${+(x / 1e3).toFixed(1)}k`
  return String(+x.toFixed(2))
}

export const fmt = (x: number | null | undefined, d = 2) => (x == null || !Number.isFinite(x) ? '–' : x.toFixed(d))

/** Distinct agent colours (up to 10 agents). */
export const AGENT_COLORS = ['#4e79a7', '#f28e2b', '#b07aa1', '#17becf', '#edc948', '#9c755f', '#ff9da7', '#3949ab', '#8d8d8d', '#a0a03c'] // no red/green: those mark targets
