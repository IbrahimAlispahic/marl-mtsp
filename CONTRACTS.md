# CONTRACTS

Shared interfaces between env / RL / backend / frontend. Change only via the orchestrator.

## 1. Repo layout

```
backend/marl_mtsp/config.py          Pydantic config models (source of truth for §3)
backend/marl_mtsp/env/core.py        VecMtspEnv, MtspEnv, Layout, obs builder
backend/marl_mtsp/models/nets.py     QNet, AttnQNet, PolicyNet, build_net()
backend/marl_mtsp/algos/             dqn.py, reinforce.py, replay.py, baselines.py, policies.py
backend/marl_mtsp/training/          trainer.py (run_training), curriculum.py
backend/marl_mtsp/eval/              evaluate.py (evaluate, write_report)
backend/marl_mtsp/registry/          models.py (checkpoint I/O), metrics.py (SQLite metrics)
backend/marl_mtsp/train.py           CLI: python -m marl_mtsp.train --config X.yaml
backend/marl_mtsp/evaluate.py        CLI: python -m marl_mtsp.evaluate --model M ...
backend/api/                         FastAPI app (api.main:app)
backend/configs/*.yaml               TrainConfig YAMLs (shipped models + ablations)
backend/tests/                       pytest
frontend/                            React + TS + Vite
models/<name>/                       checkpoints (§4)
runs/<run>/                          TensorBoard events + summary.json (shipped summaries committed)
data/app.sqlite                      metrics + jobs DB (gitignored, created on demand)
```

## 2. Environment

`from marl_mtsp.env import VecMtspEnv, MtspEnv, Layout`

- World `[0,1]²`, N∈[1,10] agents, M∈[1,50] targets. Constants in `EnvConfig`.
- `max_steps = min(400 + 40·⌈M/N⌉, 3000)`.
- Layout: `Layout(agents: (N,2) float32, targets: (M,2) float32)`; `layout.to_json() -> {"agents": [[x,y]..], "targets": [[x,y]..]}`.
  random: uniform in `[0.1,0.9]²`, targets ≥ 2·visit_radius apart, agents ≥ 2·collision_radius apart.
  seeded: `seeded_layout(seed, N, M, cfg)` (identical every time). manual: explicit Layout.
- Actions (9): `0 stay, 1 up(+y), 2 down, 3 left, 4 right, 5 up-left, 6 up-right, 7 down-left, 8 down-right`,
  all of length `step_size`. Action set 4: `0 up, 1 down, 2 left, 3 right`. `action_names(action_set)`.
  y grows upward (frontend flips for canvas).

### 2.1 VecMtspEnv
```python
VecMtspEnv(num_envs, n_max, m_max, env_cfg=None, reward_cfg=None, seed=None,
           auto_reset=True, sampler=None, layout_seed=None)
reset(layouts: list[Layout] | None = None, seed=None) -> obs (B, n_max, OBS_DIM) float32
step(actions (B, n_max) int) -> obs, rewards (B,n_max) float32, terminated (B,) bool, truncated (B,) bool, info: StepInfo
```
- `sampler(rng) -> (n, m)` draws per-episode N,M (curriculum). `layout_seed` fixes the layout (seeded mode).
- Masks: `agent_mask (B,n_max)`, `target_mask (B,m_max)`; padded agents get zero obs and zero reward.
- auto_reset=True: finished envs are reset inside `step`; `info.final_obs` holds the pre-reset obs.
  auto_reset=False: finished envs become inactive (`env.active[i] == False`) and ignore actions.
- `info.episodes: list[(env_index, EpisodeStats)]` for episodes finished this step.
  `EpisodeStats(n_agents, n_targets, length, success, collisions, total_reward, path_length, makespan_path, targets_visited)`.
- Public state arrays: `pos, vel, tpos, visited, assigned (-1 = none), t, max_steps, cum_reward, path_len, collisions`.
- `frame(i) -> dict` (keys of the WS frame in §6.2 marked [env]).
- Truncation is NOT terminal for bootstrapping.

### 2.2 MtspEnv (B=1 wrapper)
```python
env = MtspEnv(env_cfg=None, reward_cfg=None, seed=None)
obs = env.reset(n_agents=4, n_targets=20, mode="random"|"seeded"|"manual", layout_seed=None, layout=None, seed=None)  # (N, D)
obs, rewards (N,), terminated: bool, truncated: bool, info = env.step(actions (N,))
env.state() -> frame dict; env.layout -> Layout; env.env -> underlying VecMtspEnv
```

### 2.3 Step order
move (clip to [0,1], −1 if clipped) → visits (closest agent within visit_radius gets each target, +20)
→ collisions (pairs < collision_radius, −1 per partner) → progress shaping vs. the *previous* assignment
→ team mixing → reassign (greedy global-closest matching; spare agents take nearest unvisited) → termination.

### 2.4 Observation (OBS_VERSION = 1, dim = 15 + 6·K_t + 6·K_a = **87** for K_t=8, K_a=4)
All coordinates are raw world units, relative vectors are `other − me`.

| offset | size | content |
|---|---|---|
| 0 | 2 | own x, y |
| 2 | 2 | last velocity / step_size (vx, vy) ∈ [-1,1] |
| 4 | 1 | t / max_steps |
| 5 | 3 | assigned target dx, dy, dist (zeros if none) |
| 8 | 6·K_t | K_t nearest unvisited targets sorted by dist: dx, dy, dist, is_assigned_to_me, is_assigned_to_other, mask |
| 8+6K_t | 6·K_a | K_a nearest other agents: dx, dy, dist, their_target_dx, their_target_dy (relative to *me*), mask |
| 8+6K_t+6K_a | 3 | fraction targets remaining, n_agents/10, n_targets/50 |
| … | 4 | wall distances: x, 1−x, y, 1−y |

Padding slots are all-zero with mask 0.

## 3. Config schema
`marl_mtsp.config`: `TrainConfig` (with nested `EnvConfig`, `RewardConfig`, `LayoutConfig`, `CurriculumConfig`,
`NetConfig`, `DQNConfig`, `ReinforceConfig`) and `PolicySpec`. JSON form = `model_dump(mode="json")`;
JSON Schema = `TrainConfig.model_json_schema()`. YAML files in `backend/configs/` are `TrainConfig` dumps
(partial allowed, defaults fill the rest). `algo ∈ {"dqn","reinforce"}`; "Double DQN" = dqn with `dqn.double=true`
(UI shows DQN / Double DQN / REINFORCE).

`PolicySpec = {kind: "model"|"baseline", name, selection: "softmax"|"argmax"|"epsilon", temperature, epsilon}`.
Baseline names: `random`, `greedy`, `classical`.

## 4. Checkpoint format (`models/<name>/`)
- `model.pt` — `state_dict` of the net (float32).
- `meta.json` — `{name, algo, obs_version, obs_dim, n_actions, action_set, net: {arch, hidden, dueling}, train_config,
  env_steps, episodes, wall_time_s, git_hash, created_at, best_val_score, shipped, run}`.
- `eval_report.json` — `{created_at, episodes, seed, rows: [EvalRow]}` and `eval_report.md` (same tables).
- `config.yaml` — the TrainConfig used.
- Registry API (`marl_mtsp.registry.models`): `list_models() -> list[dict]` (meta + `has_eval_report`),
  `get_model(name) -> dict` (meta + `eval_report` or null), `load_net(name) -> (nn.Module, meta)`,
  `save_model(name, net, meta, cfg)`, `delete_model(name)`, `model_dir(name)`.

## 5. Policies, evaluation, training (Python API)
```python
from marl_mtsp.algos.policies import make_policy, Policy, classical_routes
p = make_policy(spec: PolicySpec, env_cfg: EnvConfig, seed=None) -> Policy
p.score_kind: "q" | "probs" | None;  p.action_set: int
p.reset(env: VecMtspEnv) -> None                      # call after every env.reset
actions, scores = p.act(env, obs)                      # (B,n_max) int, (B,n_max,A) float or None
classical_routes(layout: Layout, env_cfg) -> list[list[[x,y]]]  # per-agent planned tour incl. start

from marl_mtsp.eval.evaluate import evaluate, EvalRow
rows = evaluate(specs: list[PolicySpec], grid: list[(N,M)], episodes=200, seed=10_000, env_cfg=None) -> list[EvalRow]
EvalRow: {policy, n_agents, n_targets, episodes, success_rate, median_length, mean_length, mean_path_length,
          optimality_gap, collisions_mean, reward_mean, lengths: list[int]}
          optimality_gap = mean over successful episodes of (total path / classical executed total path) − 1
Eval layouts: episode k of config (N,M) uses seeded_layout(seed + 1000·N + 100_000·M + k) — held out
(training seeds are < 10_000 and random-stream based).

from marl_mtsp.training.trainer import run_training
result = run_training(cfg: TrainConfig, run_name: str | None = None,
                      should_stop: Callable[[], bool] | None = None) -> dict  # {model, run, env_steps, wall_time_s, best_val_score}
```
`run_training` writes: `models/<cfg.name>/` (best by validation → `model.pt`; latest → `latest.pt`, refreshed at
every log), TensorBoard to `runs/<run>/`, metrics to SQLite, and `runs/<run>/summary.json` at the end.
Stopping (should_stop → True) saves the latest checkpoint and a model dir (best so far, or latest if no validation yet).

## 6. Metrics DB (`marl_mtsp.registry.metrics`)
SQLite at `data/app.sqlite` (env `MARL_MTSP_DB` overrides). Tables (SQLModel):
- `Run(name PK, algo, config_json, status: running|finished|stopped|failed, created_at, updated_at, shipped: bool)`
- `Metric(id PK, run, step, key, value)` — `step` = agent transitions so far.
Metric keys: `episode_reward, episode_length, success, collisions, epsilon, loss, mean_q, curriculum_level,
n_agents_max, n_targets_max, val_score, val_success_<N>x<M>, val_length_<N>x<M>, entropy, lr`.
Episode metrics are logged as means over the last `log_every` transitions.
API: `log_metrics(run, step, dict)`, `get_metrics(run, keys=None, since_step=-1) -> {key: [[step, value],..]}`,
`upsert_run(name, **fields)`, `list_runs() -> list[dict]`, `import_summaries()` (loads `runs/*/summary.json` of shipped runs).
`summary.json = {run, algo, config, shipped, metrics: {key: [[step, value], ...]}}` (≤ 2000 points per key).

## 7. REST API (prefix `/api`)
| method | path | body / result |
|---|---|---|
| GET | /health | `{ok: true}` |
| GET | /config/defaults | `{config: TrainConfig, schema: JSONSchema}` |
| GET | /configs | `[{name, config}]` from backend/configs |
| GET | /baselines | `["random","greedy","classical"]` |
| GET | /models | `[meta + has_eval_report]` |
| GET | /models/{name} | meta + `eval_report` + `config` |
| GET | /models/{name}/download | zip of the model dir |
| DELETE | /models/{name} | `{ok}` |
| GET | /jobs | `[Job]` |
| POST | /jobs/train | `{config: TrainConfig}` → Job |
| POST | /jobs/eval | `{policies: [PolicySpec], grid: [[N,M]], episodes, seed}` → Job (result = `{rows: [EvalRow]}`) |
| GET | /jobs/{id} | Job |
| POST | /jobs/{id}/stop | Job |
| POST | /jobs/{id}/relaunch | new Job |
| POST | /jobs/{id}/preview | `{n_agents, n_targets, seed}` → Trajectory with latest weights |
| GET | /runs | `[Run]` |
| GET | /runs/{name}/metrics?keys=a,b&since=-1 | `{key: [[step, value]]}` |
| POST | /episodes/run | SimConfig → Trajectory (runs to end) |
| GET | /presets | `[{id, title, description, kind: "train"|"eval", variants: ["quick","full"], arms, runs: {variant: [run names]}}]` |
| POST | /presets/{id}?variant=quick | `[Job]` |

`Job = {id: int, kind: "train"|"eval", status: queued|running|finished|stopped|failed, name, config, seed, created_at,
started_at, finished_at, progress (0..1), eta_s, run, model, result, error, versions}`.
`Trajectory = {config: SimConfig, layout: {agents, targets}, frames: [Frame], reference_routes}`.

## 8. WebSocket `/ws/sim`
Client → server (JSON):
```jsonc
{"type": "config", "config": SimConfig}            // (re)builds sim; server replies "init"
{"type": "control", "action": "play"|"pause"|"step"|"reset"|"restart"|"run_to_end"}
{"type": "set", "speed"?: number, "selected_agent"?: number, "selection"?: ..., "temperature"?: number, "epsilon"?: number,
 "index"?: 0|1}   // index = which policy a selection/temperature/epsilon change applies to (compare mode)
```
`reset` = new layout (per layout mode), `restart` = same layout again.
```ts
SimConfig = {
  n_agents: number, n_targets: number,
  layout_mode: "random"|"seeded"|"manual", seed?: number,
  layout?: {agents: [x,y][], targets: [x,y][]},           // manual
  policy: PolicySpec, compare_policy?: PolicySpec | null,  // compare mode: same layout, lockstep
  speed: number,            // steps/s, 1..300
  selected_agent: number,
}
```
Server → client:
```jsonc
{"type": "init", "layout": {...}, "reference_routes": [[[x,y]...]...], "action_names": [...],
 "policies": [PolicySpec, PolicySpec?], "frames": [Frame, Frame?]}
{"type": "frame", "frames": [Frame, Frame?],      // latest frame per policy (index 1 only in compare mode)
 "batch": [[Frame, Frame?], ...]}               // every env step since the previous message, oldest first; batch[-1] == frames
{"type": "done",  "frames": [...], "summaries": [{success, length, total_reward, collisions, path_length}]}
{"type": "error", "message": string}
```
```ts
Frame = { // [env] = from env.frame()
  step, max_steps, positions, velocities, targets, visited, assignments, cum_rewards, path_lengths,
  collisions, n_visited,                                    // [env]
  collisions_step: number, total_reward: number, done: boolean, success: boolean,
  actions: number[], scores: {agent: number, kind: "q"|"probs", values: number[]} | null
}
```
## 9. WebSocket `/ws/train/{job_id}`
Server pushes `{"type": "metrics", "data": {key: [[step, value]]}}` (incremental, since last push, ~1 Hz) and
`{"type": "job", "job": Job}` on status/progress change.

## 10. Additive details (as implemented)
- `GET /models/{name}` also returns `config` (= train_config), `eval_report_md`, `best_at_env_steps`.
- `POST /jobs/eval` accepts an optional `name`. Train jobs get run name `<cfg.name>_<UTC timestamp>`; presets use `cfg.name`
  (suffixed `_2`, `_3`… if the run exists). Models with `meta.shipped == true` cannot be overwritten or deleted (409); the trainer refuses too unless
  `MARL_MTSP_OVERWRITE_SHIPPED=1` (set by `make train-default`).
- `POST /jobs/{id}/preview` → 404 until a checkpoint exists.
- Frames: the initial frame has `actions: []` and `scores` for model policies. High speed and run_to_end deliver every step via `batch`
  (run_to_end streams frame messages of ≤ 200 steps, then `done`). `set` with `index` changes only that policy.
  `/episodes/run` returns policy 0's frames only.
- NaN/inf in JSON responses are sent as `null`.
