// Types + fetch helpers for the backend contract (CONTRACTS.md §3–§9).

export type XY = [number, number]
export type Selection = 'softmax' | 'argmax' | 'epsilon'

export interface PolicySpec {
  kind: 'model' | 'baseline'
  name: string
  selection: Selection
  temperature: number
  epsilon: number
}

export interface LayoutJson {
  agents: XY[]
  targets: XY[]
}

export interface SimConfig {
  n_agents: number
  n_targets: number
  layout_mode: 'random' | 'seeded' | 'manual'
  seed?: number
  layout?: LayoutJson
  policy: PolicySpec
  compare_policy?: PolicySpec | null
  speed: number
  selected_agent: number
}

export interface Frame {
  step: number
  max_steps: number
  positions: XY[]
  velocities: XY[]
  targets: XY[]
  visited: boolean[]
  assignments: number[]
  cum_rewards: number[]
  path_lengths: number[]
  collisions: number
  n_visited: number
  collisions_step: number
  total_reward: number
  done: boolean
  success: boolean
  actions: number[]
  scores: { agent: number; kind: 'q' | 'probs'; values: number[] } | null
}

export interface Trajectory {
  config: SimConfig
  layout: LayoutJson
  frames: Frame[]
  reference_routes?: XY[][]
}

export interface Summary {
  success: boolean
  length: number
  total_reward: number
  collisions: number
  path_length: number
}

export type SimServerMsg =
  | {
      type: 'init'
      layout: LayoutJson
      reference_routes: XY[][]
      action_names: string[]
      policies: PolicySpec[]
      frames: Frame[]
    }
  // frames = latest [main, compare?] (render these); batch = every env step since the previous message,
  // oldest first, each entry shaped like `frames` (batch[-1] == frames). run_to_end streams ≤200-step batches.
  | { type: 'frame'; frames: Frame[]; batch?: Frame[][] }
  | { type: 'done'; frames: Frame[]; summaries: Summary[] }
  | { type: 'error'; message: string }

export interface ModelMeta {
  name: string
  algo: string
  obs_version: number
  obs_dim: number
  n_actions: number
  action_set: number
  net: { arch: string; hidden: number[]; dueling: boolean }
  env_steps: number
  episodes: number
  wall_time_s: number
  git_hash?: string
  created_at: string
  best_val_score: number | null
  shipped: boolean
  run: string
  has_eval_report?: boolean
}

export interface EvalRow {
  policy: string
  n_agents: number
  n_targets: number
  episodes: number
  success_rate: number
  median_length: number
  mean_length: number
  mean_path_length: number
  optimality_gap: number | null
  collisions_mean: number
  reward_mean: number
  lengths: number[]
}

export interface ModelDetail extends ModelMeta {
  eval_report: { created_at: string; episodes: number; seed: number; rows: EvalRow[] } | null
  eval_report_md?: string | null
  config?: TrainConfig
}

export type JobStatus = 'queued' | 'running' | 'finished' | 'stopped' | 'failed'

export interface Job {
  id: number | string // backend uses integer ids
  kind: 'train' | 'eval'
  status: JobStatus
  name: string
  config: unknown
  seed?: number
  created_at: string
  started_at?: string | null
  finished_at?: string | null
  progress: number
  eta_s: number | null
  run?: string | null
  model?: string | null
  result?: { rows?: EvalRow[] } | null
  error?: string | null
}

export interface Run {
  name: string
  algo: string
  config: unknown
  status: string
  created_at: string
  updated_at: string
  shipped: boolean
}

export interface Preset {
  id: string
  title: string
  description?: string
  kind?: 'train' | 'eval'
  variants: string[]
  arms?: string[]
  runs: string[] | Record<string, string[]> // backend: {variant: [run names]}
}

export type Series = [number, number][]
export type Metrics = Record<string, Series>

// TrainConfig is handled generically (see lib.ts form mapping); keep it a loose JSON object.
// eslint-disable-next-line @typescript-eslint/no-explicit-any
export type TrainConfig = Record<string, any>

export async function api<T>(path: string, init?: RequestInit & { json?: unknown }): Promise<T> {
  const { json, ...rest } = init ?? {}
  const res = await fetch(`/api${path}`, {
    ...rest,
    ...(json !== undefined
      ? { method: rest.method ?? 'POST', body: JSON.stringify(json), headers: { 'Content-Type': 'application/json' } }
      : {}),
  })
  if (!res.ok) {
    let msg = `${res.status} ${res.statusText}`
    try {
      const body = await res.json()
      msg += `: ${typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail ?? body)}`
    } catch {
      /* not json */
    }
    throw new Error(msg)
  }
  return res.json() as Promise<T>
}

export const wsUrl = (path: string) => `${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}${path}`

export const BASELINE_FALLBACK = ['random', 'greedy', 'classical']
export const DEFAULT_GRID: XY[] = [
  [1, 5],
  [4, 20],
  [8, 40],
]

export const spec = (kind: PolicySpec['kind'], name: string, rest?: Partial<PolicySpec>): PolicySpec => ({
  kind,
  name,
  selection: 'softmax',
  temperature: 0.3,
  epsilon: 0.05,
  ...rest,
})
