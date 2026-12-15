// Mock backend for frontend development: REST (/api) + /ws/sim + /ws/train with a trivial greedy simulation.
// `npm run mock` → http://localhost:8000. The real FastAPI backend replaces this.
import http from 'node:http'
import { WebSocketServer } from 'ws'

const PORT = Number(process.env.PORT ?? 8000)
const STEP = 0.01
const VISIT_R = 0.05
const COLL_R = 0.03
const NAMES9 = ['stay', 'up', 'down', 'left', 'right', 'up-left', 'up-right', 'down-left', 'down-right']
const D = Math.SQRT1_2
const ACT9 = [[0, 0], [0, 1], [0, -1], [-1, 0], [1, 0], [-D, D], [D, D], [-D, -D], [D, -D]]
const now = () => new Date().toISOString().slice(0, 19)

// ---------- simulation ----------
function rng(seed) {
  let a = seed >>> 0 || 0x9e3779b9
  return () => {
    a = (a + 0x6d2b79f5) >>> 0
    let t = a
    t = Math.imul(t ^ (t >>> 15), t | 1)
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}
const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1])

function makeLayout(cfg) {
  if (cfg.layout_mode === 'manual' && cfg.layout) return structuredClone(cfg.layout)
  const r = rng(cfg.layout_mode === 'seeded' ? (cfg.seed ?? 0) + 1 : Math.floor(Math.random() * 2 ** 31))
  const pt = () => [0.1 + 0.8 * r(), 0.1 + 0.8 * r()]
  return {
    agents: Array.from({ length: cfg.n_agents }, pt),
    targets: Array.from({ length: cfg.n_targets }, pt),
  }
}

function referenceRoutes(layout) {
  const owner = layout.targets.map((t) => layout.agents.reduce((b, a, i) => (dist(a, t) < dist(layout.agents[b], t) ? i : b), 0))
  return layout.agents.map((a, i) => {
    const left = layout.targets.filter((_, j) => owner[j] === i)
    const route = [a]
    while (left.length) {
      const cur = route[route.length - 1]
      left.sort((p, q) => dist(cur, p) - dist(cur, q))
      route.push(left.shift())
    }
    return route
  })
}

class Sim {
  constructor(layout, policy) {
    this.layout = layout
    this.policy = policy
    this.restart()
  }
  restart() {
    const L = this.layout
    this.pos = L.agents.map((p) => [...p])
    this.vel = L.agents.map(() => [0, 0])
    this.visited = L.targets.map(() => false)
    this.assign = L.agents.map(() => -1)
    this.cum = L.agents.map(() => 0)
    this.path = L.agents.map(() => 0)
    this.t = 0
    this.collisions = 0
    this.collStep = 0
    this.actions = L.agents.map(() => 0)
    this.scores = null
    const n = L.agents.length
    const m = L.targets.length
    this.maxSteps = Math.min(400 + 40 * Math.ceil(m / n), 3000)
    this.reassign()
    if (this.policy.kind === 'model') this.choose(0, 0) // like the backend: step-0 frame carries scores
  }
  get done() {
    return this.visited.every(Boolean) || this.t >= this.maxSteps
  }
  reassign() {
    const taken = new Set()
    this.pos.forEach((p, i) => {
      let best = -1
      this.layout.targets.forEach((t, j) => {
        if (this.visited[j] || taken.has(j)) return
        if (best < 0 || dist(p, t) < dist(p, this.layout.targets[best])) best = j
      })
      if (best < 0) {
        // spare agent: nearest unvisited even if taken
        this.layout.targets.forEach((t, j) => {
          if (!this.visited[j] && (best < 0 || dist(p, t) < dist(p, this.layout.targets[best]))) best = j
        })
      } else taken.add(best)
      this.assign[i] = best
    })
  }
  choose(i, selected) {
    const p = this.pos[i]
    const tgt = this.assign[i] >= 0 ? this.layout.targets[this.assign[i]] : p
    const q = ACT9.map(([dx, dy]) => -10 * dist([p[0] + dx * STEP, p[1] + dy * STEP], tgt))
    const sp = this.policy
    let a
    if (sp.name === 'random') a = Math.floor(Math.random() * 9)
    else if (sp.selection === 'argmax') a = q.indexOf(Math.max(...q))
    else if (sp.selection === 'epsilon') a = Math.random() < sp.epsilon ? Math.floor(Math.random() * 9) : q.indexOf(Math.max(...q))
    else {
      const T = Math.max(sp.temperature, 0.01)
      const mx = Math.max(...q)
      const w = q.map((v) => Math.exp((v - mx) / T / 0.1))
      const s = w.reduce((x, y) => x + y)
      let u = Math.random() * s
      a = w.findIndex((v) => (u -= v) <= 0)
      if (a < 0) a = 8
    }
    if (i === selected && sp.kind === 'model') this.scores = { agent: i, kind: 'q', values: q }
    return a
  }
  step(selected) {
    if (this.done) return
    this.scores = null
    const r = this.pos.map(() => -0.05)
    this.actions = this.pos.map((_, i) => this.choose(i, selected))
    this.pos.forEach((p, i) => {
      const [dx, dy] = ACT9[this.actions[i]]
      const nx = Math.min(1, Math.max(0, p[0] + dx * STEP))
      const ny = Math.min(1, Math.max(0, p[1] + dy * STEP))
      this.path[i] += Math.hypot(nx - p[0], ny - p[1])
      this.vel[i] = [dx, dy]
      p[0] = nx
      p[1] = ny
    })
    this.layout.targets.forEach((t, j) => {
      if (this.visited[j]) return
      let best = -1
      this.pos.forEach((p, i) => {
        if (dist(p, t) < VISIT_R && (best < 0 || dist(p, t) < dist(this.pos[best], t))) best = i
      })
      if (best >= 0) {
        this.visited[j] = true
        r[best] += 20
      }
    })
    this.collStep = 0
    for (let i = 0; i < this.pos.length; i++)
      for (let k = i + 1; k < this.pos.length; k++)
        if (dist(this.pos[i], this.pos[k]) < COLL_R) {
          this.collStep++
          r[i] -= 1
          r[k] -= 1
        }
    this.collisions += this.collStep
    r.forEach((v, i) => (this.cum[i] += v))
    this.t++
    this.reassign()
  }
  frame() {
    const done = this.done
    return {
      step: this.t,
      max_steps: this.maxSteps,
      positions: this.pos.map((p) => [...p]),
      velocities: this.vel.map((v) => [...v]),
      targets: this.layout.targets,
      visited: [...this.visited],
      assignments: [...this.assign],
      cum_rewards: [...this.cum],
      path_lengths: [...this.path],
      collisions: this.collisions,
      n_visited: this.visited.filter(Boolean).length,
      collisions_step: this.collStep,
      total_reward: this.cum.reduce((a, b) => a + b, 0),
      done,
      success: this.visited.every(Boolean),
      actions: this.t === 0 ? [] : [...this.actions],
      scores: this.scores,
    }
  }
  summary() {
    const f = this.frame()
    return { success: f.success, length: f.step, total_reward: f.total_reward, collisions: f.collisions, path_length: f.path_lengths.reduce((a, b) => a + b, 0) }
  }
}

function runEpisode(cfg) {
  const layout = makeLayout(cfg)
  const sim = new Sim(layout, cfg.policy)
  const frames = [sim.frame()]
  while (!sim.done) {
    sim.step(cfg.selected_agent ?? 0)
    frames.push(sim.frame())
  }
  return { config: cfg, layout, frames, reference_routes: referenceRoutes(layout) }
}

// ---------- fixtures ----------
const DEFAULTS = {
  name: 'dqn_run', algo: 'dqn', seed: 0, num_envs: 32, total_env_steps: 2000000, wall_time_s: null, torch_threads: 2,
  warm_start: null, eval_every: 200000, eval_episodes: 50, eval_configs: [[1, 5], [4, 20]], eval_selection: 'softmax',
  eval_temperature: 0.3, log_every: 2000,
  env: { step_size: 0.01, visit_radius: 0.05, collision_radius: 0.03, max_steps_base: 400, max_steps_per_target: 40, max_steps_cap: 3000, action_set: 9, k_targets: 8, k_agents: 4 },
  reward: { step: -0.05, visit: 20, progress_mode: 'sign', progress_closer: 0.2, progress_away: -0.5, progress_away_last: -5, potential_coef: 10, potential_gamma: 0.95, boundary: -1, collision: -1, team_lambda: 0 },
  layout: { mode: 'random', seed: 0 },
  curriculum: { enabled: true, n_agents: [1, 6], n_targets: [1, 25], start_n_agents_max: 2, start_n_targets_max: 5, agents_increment: 1, targets_increment: 5, success_threshold: 0.9, window: 200, min_episodes_per_level: 300 },
  net: { arch: 'mlp', hidden: [256, 256] },
  dqn: { buffer_size: 1000000, batch_size: 256, lr: 0.001, lr_final: null, weight_decay: 0.0001, gamma: 0.95, tau: 0.005, target_update: 'soft', hard_update_every: 1000, eps_start: 1, eps_end: 0.05, eps_fraction: 0.3, learning_starts: 10000, train_freq: 4, gradient_steps: 1, double: true, dueling: false, prioritized: false, per_alpha: 0.6, per_beta: 0.4, grad_clip: 10 },
  reinforce: { lr: 0.0003, gamma: 0.95, entropy_coef: 0.01, grad_clip: 10 },
  n_agents: 4, n_targets: 20,
}
const GRID = [[1, 5], [4, 20], [8, 40]]

function fakeRows(policies, grid, episodes) {
  return policies.flatMap((p, pi) =>
    grid.map(([n, m]) => {
      const base = 60 + (40 * m) / n
      const lengths = Array.from({ length: episodes }, () => Math.round(base * (1 + 0.15 * pi) * (0.7 + 0.6 * Math.random())))
      const sorted = [...lengths].sort((a, b) => a - b)
      return {
        policy: p.name, n_agents: n, n_targets: m, episodes,
        success_rate: p.name === 'random' ? 0.05 : 0.95 - 0.05 * pi,
        median_length: sorted[Math.floor(sorted.length / 2)], mean_length: lengths.reduce((a, b) => a + b) / lengths.length,
        mean_path_length: base * 0.01 * n, optimality_gap: p.name === 'classical' ? 0 : 0.1 + 0.05 * pi,
        collisions_mean: 0.3 * pi, reward_mean: 20 * m - base * 0.05, lengths,
      }
    }),
  )
}

const models = new Map()
for (const [name, algo, action_set] of [['dqn_general', 'dqn', 9], ['reinforce_small', 'reinforce', 4]]) {
  const pols = [{ name, kind: 'model' }, { name: 'greedy' }, { name: 'classical' }]
  const rows = fakeRows(pols, GRID, 50)
  models.set(name, {
    name, algo, obs_version: 1, obs_dim: 87, n_actions: action_set, action_set, net: { arch: 'mlp', hidden: [256, 256], dueling: false },
    env_steps: 2000000, episodes: 12000, wall_time_s: 1800, git_hash: 'mock', created_at: now(), best_val_score: 0.91, shipped: true, run: name,
    has_eval_report: true,
    eval_report: { created_at: now(), episodes: 50, seed: 10000, rows },
    eval_report_md: `# ${name}\n\n| policy | N×M | success |\n|---|---|---|\n${rows.map((r) => `| ${r.policy} | ${r.n_agents}×${r.n_targets} | ${r.success_rate.toFixed(2)} |`).join('\n')}\n`,
    config: { ...DEFAULTS, name, algo },
  })
}

function curve(n, f) {
  return Array.from({ length: n }, (_, i) => [(i + 1) * 2000, f(i / n) + (Math.random() - 0.5) * 0.15 * Math.abs(f(i / n) || 1)])
}
function fakeMetrics(speed = 1) {
  return {
    episode_reward: curve(300, (x) => -50 + 150 * (1 - Math.exp(-4 * x * speed))),
    episode_length: curve(300, (x) => 600 - 400 * (1 - Math.exp(-3 * x * speed))),
    success: curve(300, (x) => Math.min(1, x * 1.5 * speed)),
    collisions: curve(300, (x) => 3 * Math.exp(-3 * x)),
    epsilon: curve(300, (x) => Math.max(0.05, 1 - x / 0.3)),
    loss: curve(300, (x) => 2 * Math.exp(-2 * x) + 0.1),
    mean_q: curve(300, (x) => 20 * x),
    curriculum_level: curve(300, (x) => Math.floor(x * 6 * speed)),
    val_score: curve(10, (x) => x * speed),
  }
}
// same shape as the backend's presets.list_presets(): run names abl_<preset>_<arm>_<variant>
const PRESETS = [
  ['soft_update', 'Soft vs hard target update', ['soft', 'hard']],
  ['weight_decay', 'Weight decay', ['wd', 'nowd']],
].map(([id, title, arms]) => ({
  id, title, description: `mock preset ${id}`, kind: 'train', variants: ['quick', 'full'], arms,
  runs: { quick: arms.map((a) => `abl_${id}_${a}_quick`), full: arms.map((a) => `abl_${id}_${a}_full`) },
}))
const runs = new Map()
PRESETS.forEach((p) => p.runs.full.forEach((r, i) => runs.set(r, { run: { name: r, algo: 'dqn', config: DEFAULTS, status: 'finished', created_at: now(), updated_at: now(), shipped: true }, metrics: fakeMetrics(1 - 0.3 * i) })))
for (const name of models.keys()) runs.set(name, { run: { name, algo: models.get(name).algo, config: DEFAULTS, status: 'finished', created_at: now(), updated_at: now(), shipped: true }, metrics: fakeMetrics() })

// ---------- jobs ----------
const jobs = new Map()
let jobSeq = 1
function newJob(kind, name, config, durationS) {
  const id = jobSeq++
  const job = { id, kind, status: 'running', name, config, seed: 0, created_at: now(), started_at: now(), finished_at: null, progress: 0, eta_s: durationS, run: kind === 'train' ? name : null, model: kind === 'train' ? name : null, result: null, error: null, versions: {}, _t0: Date.now(), _dur: durationS * 1000 }
  jobs.set(String(id), job)
  if (kind === 'train') runs.set(name, { run: { name, algo: config.algo, config, status: 'running', created_at: now(), updated_at: now(), shipped: false }, metrics: {} })
  return job
}
const pub = (j) => Object.fromEntries(Object.entries(j).filter(([k]) => !k.startsWith('_')))
setInterval(() => {
  for (const j of jobs.values()) {
    if (j.status !== 'running') continue
    j.progress = Math.min(1, (Date.now() - j._t0) / j._dur)
    j.eta_s = ((1 - j.progress) * j._dur) / 1000
    if (j.kind === 'train') {
      const r = runs.get(j.name)
      const step = Math.round(j.progress * j.config.total_env_steps)
      const full = fakeMetrics()
      for (const [k, s] of Object.entries(full)) {
        const pt = s[Math.min(s.length - 1, Math.floor(j.progress * s.length))]
        ;(r.metrics[k] ??= []).push([step, pt[1]])
      }
    }
    if (j.progress >= 1) {
      j.status = 'finished'
      j.finished_at = now()
      if (j.kind === 'eval') j.result = { rows: fakeRows(j.config.policies, j.config.grid, j.config.episodes) }
      if (j.kind === 'train') runs.get(j.name).run.status = 'finished'
    }
  }
}, 500)

// ---------- http ----------
const send = (res, code, body) => {
  res.writeHead(code, { 'Content-Type': 'application/json' })
  res.end(JSON.stringify(body))
}
const readBody = (req) =>
  new Promise((ok) => {
    let s = ''
    req.on('data', (c) => (s += c))
    req.on('end', () => ok(s ? JSON.parse(s) : {}))
  })

const routes = [
  ['GET', /^\/api\/health$/, () => ({ ok: true })],
  ['GET', /^\/api\/config\/defaults$/, () => ({ config: DEFAULTS, schema: {} })],
  ['GET', /^\/api\/configs$/, () => [{ name: 'dqn_general.yaml', config: { name: 'dqn_general', curriculum: { n_agents: [1, 8] } } }]],
  ['GET', /^\/api\/baselines$/, () => ['random', 'greedy', 'classical']],
  ['GET', /^\/api\/models$/, () => [...models.values()].map(({ eval_report: _e, eval_report_md: _m, config: _c, ...meta }) => meta)],
  ['GET', /^\/api\/models\/([^/]+)$/, (m) => models.get(decodeURIComponent(m[1])) ?? [404, { detail: 'no such model' }]],
  ['DELETE', /^\/api\/models\/([^/]+)$/, (m) => ({ ok: models.delete(decodeURIComponent(m[1])) })],
  ['GET', /^\/api\/jobs$/, () => [...jobs.values()].reverse().map(pub)],
  ['POST', /^\/api\/jobs\/train$/, (_m, b) => pub(newJob('train', b.config.name, b.config, 40))],
  ['POST', /^\/api\/jobs\/eval$/, (_m, b) => pub(newJob('eval', `eval ${b.policies.map((p) => p.name).join(',')}`, b, 3))],
  ['GET', /^\/api\/jobs\/([^/]+)$/, (m) => (jobs.has(m[1]) ? pub(jobs.get(m[1])) : [404, { detail: 'no such job' }])],
  ['POST', /^\/api\/jobs\/([^/]+)\/stop$/, (m) => {
    const j = jobs.get(m[1])
    if (j?.status === 'running') Object.assign(j, { status: 'stopped', finished_at: now() })
    return j ? pub(j) : [404, { detail: 'no such job' }]
  }],
  ['POST', /^\/api\/jobs\/([^/]+)\/relaunch$/, (m) => {
    const j = jobs.get(m[1])
    return j ? pub(newJob(j.kind, j.name, j.config, j._dur / 1000)) : [404, { detail: 'no such job' }]
  }],
  ['POST', /^\/api\/jobs\/([^/]+)\/preview$/, (_m, b) =>
    runEpisode({ n_agents: b.n_agents ?? 4, n_targets: b.n_targets ?? 20, layout_mode: 'seeded', seed: b.seed ?? 0, policy: { kind: 'model', name: 'x', selection: 'softmax', temperature: 0.3, epsilon: 0.05 }, speed: 30, selected_agent: 0 })],
  ['GET', /^\/api\/runs$/, () => [...runs.values()].map((r) => r.run)],
  ['GET', /^\/api\/runs\/([^/]+)\/metrics$/, (m, _b, url) => {
    const r = runs.get(decodeURIComponent(m[1]))
    if (!r) return [404, { detail: 'no such run' }]
    const keys = url.searchParams.get('keys')?.split(',').filter(Boolean)
    return Object.fromEntries(Object.entries(r.metrics).filter(([k]) => !keys || keys.includes(k)))
  }],
  ['POST', /^\/api\/episodes\/run$/, (_m, b) => runEpisode(b)],
  ['GET', /^\/api\/presets$/, () => PRESETS],
  ['POST', /^\/api\/presets\/([^/]+)$/, (m, _b, url) => {
    const p = PRESETS.find((x) => x.id === m[1])
    if (!p) return [404, { detail: 'no such preset' }]
    const v = url.searchParams.get('variant') ?? 'quick'
    return p.runs[v].map((r) => pub(newJob('train', r, { ...DEFAULTS, name: r }, v === 'quick' ? 20 : 60)))
  }],
]

const server = http.createServer(async (req, res) => {
  const url = new URL(req.url, 'http://x')
  for (const [method, re, fn] of routes) {
    const m = re.exec(url.pathname)
    if (!m || method !== req.method) continue
    if (url.pathname.endsWith('/download')) break
    const out = fn(m, method === 'POST' ? await readBody(req) : {}, url)
    return Array.isArray(out) && typeof out[0] === 'number' ? send(res, out[0], out[1]) : send(res, 200, out)
  }
  if (/^\/api\/models\/[^/]+\/download$/.test(url.pathname)) {
    res.writeHead(200, { 'Content-Type': 'application/zip', 'Content-Disposition': 'attachment; filename="model.zip"' })
    return res.end('mock zip')
  }
  send(res, 404, { detail: 'not found' })
})

// ---------- websockets ----------
const wss = new WebSocketServer({ noServer: true })
server.on('upgrade', (req, sock, head) => {
  const path = new URL(req.url, 'http://x').pathname
  if (path === '/ws/sim' || path.startsWith('/ws/train/')) wss.handleUpgrade(req, sock, head, (ws) => (path === '/ws/sim' ? simSession(ws) : trainSession(ws, path.split('/').pop())))
  else sock.destroy()
})

function simSession(ws) {
  let cfg = null
  let sims = []
  let timer = null
  let playing = false
  const out = (m) => ws.readyState === 1 && ws.send(JSON.stringify(m))
  const frames = () => sims.map((s) => s.frame())
  const stop = () => {
    playing = false
    clearTimeout(timer)
  }
  const build = (layout) => {
    stop()
    const policies = [cfg.policy, ...(cfg.compare_policy ? [cfg.compare_policy] : [])]
    sims = policies.map((p) => new Sim(structuredClone(layout), { ...p }))
    out({ type: 'init', layout, reference_routes: referenceRoutes(layout), action_names: NAMES9, policies, frames: frames() })
  }
  const tick = () => {
    sims.forEach((s) => s.step(cfg.selected_agent))
    if (sims.every((s) => s.done)) {
      stop()
      out({ type: 'frame', frames: frames(), batch: [frames()] })
      out({ type: 'done', frames: frames(), summaries: sims.map((s) => s.summary()) })
    } else out({ type: 'frame', frames: frames(), batch: [frames()] })
  }
  const loop = () => {
    if (!playing) return
    tick()
    if (playing) timer = setTimeout(loop, 1000 / Math.max(1, cfg.speed))
  }
  ws.on('message', (raw) => {
    const msg = JSON.parse(String(raw))
    if (msg.type === 'config') {
      cfg = msg.config
      build(makeLayout(cfg))
      return
    }
    if (!cfg) return out({ type: 'error', message: 'send config first' })
    if (msg.type === 'set') {
      for (const k of ['speed', 'selected_agent']) if (msg[k] != null) cfg[k] = msg[k]
      const sim = sims[msg.index ?? 0] // like the backend: `index` picks the policy (0 main, 1 compare)
      for (const k of ['selection', 'temperature', 'epsilon']) if (msg[k] != null && sim) sim.policy[k] = msg[k]
      return
    }
    switch (msg.action) {
      case 'play':
        if (!playing) {
          playing = true
          loop()
        }
        break
      case 'pause':
        stop()
        break
      case 'step':
        stop()
        tick()
        break
      case 'reset':
        build(makeLayout(cfg))
        break
      case 'restart':
        build(sims[0].layout)
        break
      case 'run_to_end':
        stop()
        // streamed like the backend: frame messages carrying ≤200-step batches, then done
        for (let batch = []; !sims.every((s) => s.done); ) {
          sims.forEach((s) => s.step(cfg.selected_agent))
          batch.push(frames())
          if (batch.length === 200 || sims.every((s) => s.done)) {
            out({ type: 'frame', frames: batch[batch.length - 1], batch })
            batch = []
          }
        }
        out({ type: 'done', frames: frames(), summaries: sims.map((s) => s.summary()) })
        break
    }
  })
  ws.on('close', stop)
}

function trainSession(ws, id) {
  const sent = {}
  let lastStatus = ''
  const push = () => {
    const j = jobs.get(id)
    if (!j) return ws.send(JSON.stringify({ type: 'error', message: 'no such job' }))
    const r = runs.get(j.name)
    const data = {}
    for (const [k, s] of Object.entries(r?.metrics ?? {})) {
      data[k] = s.slice(sent[k] ?? 0)
      sent[k] = s.length
    }
    ws.send(JSON.stringify({ type: 'metrics', data }))
    const st = `${j.status}|${j.progress.toFixed(3)}`
    if (st !== lastStatus) ws.send(JSON.stringify({ type: 'job', job: pub(j) }))
    lastStatus = st
  }
  push()
  const t = setInterval(push, 1000)
  ws.on('close', () => clearInterval(t))
}

server.listen(PORT, () => console.log(`mock backend on http://localhost:${PORT}`))
