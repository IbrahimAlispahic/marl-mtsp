# Multi-agent TSP with deep reinforcement learning

Several agents (think inspection drones) share a 2D area with several targets and must visit every target as fast as
possible without chasing the same target or colliding. One **shared DQN** (parameter sharing, agent-centric
fixed-size observation) controls any number of agents (1–10) on any number of targets (1–50). A REINFORCE baseline,
three non-learning baselines and an interactive simulation/training app are included.

Results, tuning history and ablation findings: [REPORT.md](REPORT.md). Interfaces: [CONTRACTS.md](CONTRACTS.md).
Judgement calls: [DECISIONS.md](DECISIONS.md).

## Quick start

```bash
make setup     # Python 3.11 venv (uv if available) + npm ci + Playwright chromium
make dev       # backend :8000 + Vite :5173, opens http://localhost:5173
make test      # pytest (env, algos, API, WebSocket) + vitest
make e2e       # Playwright: plays dqn_general in the browser and checks targets get visited
make lint      # ruff, mypy, eslint, tsc
make train-default   # retrain every shipped model + ablation run and rewrite eval reports (~9 min on a 14-core M3 Max)
docker compose up --build   # one container, app on http://localhost:8000
```

Requirements: Python 3.11, Node ≥ 20, CPU only (PyTorch CPU build).

### Hosting (Railway or any Docker host)

The `Dockerfile` builds the frontend and serves it from FastAPI on `$PORT` (default 8000); `railway.json` points
Railway at it with a `/api/health` health check. Set `MARL_MTSP_DEMO=1` on a public deployment: simulation, model
browsing and small evaluations stay on, while training jobs, training presets and model deletion return 403 (the UI
shows a "public demo" badge). Set `MARL_MTSP_MAX_JOBS=1` to cap concurrent eval jobs.

## Architecture

```mermaid
flowchart LR
  subgraph Browser["React + Vite (frontend/)"]
    SIM[Simulation page<br/>canvas, compare, export]
    TRN[Training page<br/>form, jobs, live charts]
    EXP[Experiments page<br/>curves, batch eval, presets]
    MOD[Models page]
  end
  subgraph API["FastAPI (backend/api)"]
    REST[REST /api/*]
    WSS[WS /ws/sim]
    WST[WS /ws/train/id]
    Q[Job queue<br/>1-2 concurrent]
  end
  subgraph Core["marl_mtsp (backend/marl_mtsp)"]
    ENV[VecMtspEnv<br/>batched NumPy]
    ALG[DQN / REINFORCE<br/>baselines]
    TR[trainer + curriculum]
    EV[evaluate]
    REG[registry]
  end
  SIM <--> WSS
  TRN --> REST
  TRN <--> WST
  EXP --> REST
  MOD --> REST
  WSS --> ENV & ALG
  REST --> Q
  Q -- spawn process --> TR
  Q -- spawn process --> EV
  TR --> ENV & ALG
  TR --> DB[(SQLite metrics<br/>data/app.sqlite)]
  TR --> TB[TensorBoard runs/]
  TR --> CK[models/name/]
  WST --> DB
  REG --> CK
```

## Environment

Unit square, `N` agents and `M` targets set at every reset (`random`, `seeded` = fixed layout from a seed, or
`manual` = explicit positions). Agents and targets are sampled in `[0.1, 0.9]²`, targets ≥ 2·visit_radius apart and
agents ≥ 2·collision_radius apart.

| constant | default |
|---|---|
| step_size | 0.01 |
| visit_radius | 0.05 |
| collision_radius | 0.03 |
| max_steps | min(400 + 40·⌈M/N⌉, 3000) |

Actions: 9 (stay, 4 axis moves, 4 normalised diagonals) or 4 (axis moves). All agents move simultaneously, then:
visits (closest agent within the radius gets each target) → greedy assignment (repeatedly take the globally closest
agent/unvisited-target pair; spare agents take their nearest unvisited target) → collisions → termination
(`terminated` = all visited; `truncated` = step limit, which is bootstrapped through, not treated as terminal).

### Reward (per agent; all weights in `RewardConfig`)

| term | value |
|---|---|
| time | −0.05 per step |
| visit | +20 per target this agent visits |
| progress to *assigned* target | +0.2 closer, −0.5 farther (−5 farther when one target is left); or potential-based `c·(γΦ(s')−Φ(s))`, `Φ = −dist` |
| wall | −1 when the move was clipped |
| collision | −1 per colliding partner |
| team mixing | `r_i ← (1−λ) r_i + λ mean(r)`, λ = 0 |

### Observation (agent-centric, fixed 87 floats for any N, M)

| size | content |
|---|---|
| 5 | own x, y; last velocity / step_size; t / max_steps |
| 3 | assigned target dx, dy, dist |
| 8 × 6 | 8 nearest unvisited targets: dx, dy, dist, assigned-to-me, assigned-to-other, mask |
| 4 × 6 | 4 nearest other agents: dx, dy, dist, their target dx, dy (relative to me), mask |
| 3 | fraction of targets left, N/10, M/50 |
| 4 | distance to each wall |

Exact offsets: [CONTRACTS.md §2.4](CONTRACTS.md). `VecMtspEnv` steps B envs with per-env N and M in padded NumPy
arrays (≈0.5 ms per step for 32 envs × 6 agents × 25 targets).

## Algorithms

- **DQN, parameter sharing** (main): every agent's transition goes into one replay buffer; MLP 87→256→256→9;
  Double DQN, Huber loss, grad clip 10, soft target τ=0.005, Adam lr 1e-3 with weight decay 1e-4, γ=0.95,
  ε 1→0.05 over the first 30% of steps, optional dueling head, prioritized replay and attention set-encoder.
- **REINFORCE**: same net trunk with a softmax head, full on-policy episodes, per-agent discounted returns,
  mean-return baseline (normalised advantages), entropy bonus.
- **Baselines**: `random`; `greedy` (best discrete move toward the assigned target); `classical` (k-means partition
  seeded at agent positions + Hungarian cluster→agent matching, nearest-neighbour + 2-opt open tours, then follow them).
  The classical executed path is the reference for the *optimality gap*.
- **Inference selection**: softmax over Q/T (default T=0.3), argmax, or ε-greedy.

## Training and evaluation

CLI (from `backend/`):

```bash
.venv/bin/python -m marl_mtsp.train --config configs/dqn_general.yaml --set name=my_dqn --set dqn.lr=5e-4
.venv/bin/python -m marl_mtsp.evaluate --model dqn_general --grid 1x5,4x20,8x40 --episodes 200
.venv/bin/python -m marl_mtsp.ship            # everything shipped (= make train-default)
.venv/bin/tensorboard --logdir ../runs
```

`name` is the model directory (`models/<name>/`); shipped models refuse to be overwritten except by
`make train-default`. Configs are YAML dumps of `TrainConfig` (`backend/marl_mtsp/config.py`), partial files allowed. `configs/`:
`dqn_general.yaml`, `reinforce_general.yaml`, `dqn_fixed_4a20t.yaml`, `ablation_base.yaml`, smoke configs.

Curriculum: N and M are drawn per episode from `[1, a_max] × [1, t_max]`, starting at (2, 5) and growing by
(+1, +5) whenever the success rate over the last 200 episodes is ≥ 90% (at least 300 episodes per level), up to (6, 25).

Validation runs every `eval_every` transitions on held-out seeded layouts (seed base 20000); the best checkpoint by
`mean(success − median_length / max_steps)` becomes `model.pt`. Final evaluation uses a different held-out seed base
(10000), 200 layouts per (N, M).

From the UI: **Training** page → fill/prefill the form → *Start*. Live charts stream over `/ws/train/{id}`,
*Preview* plays one episode with the latest weights, *Stop* saves a checkpoint and the model appears on the
**Models** page and in the Simulation policy list.

## Shipped models

`models/<name>/`: `model.pt` (state_dict), `meta.json`, `config.yaml`, `eval_report.json`, `eval_report.md`.

Each cell: success rate · median episode length (steps) · collisions per episode · optimality gap (total path vs
the `classical` planner's executed path). 200 held-out layouts per configuration; training used N ≤ 6, M ≤ 25, so
8×40 and 10×50 test generalisation.

| policy | 1×5 | 2×8 | 4×20 | 6×25 | 8×40 | 10×50 |
|---|---|---|---|---|---|---|
| dqn_general (softmax T=0.3) | 100% · 168 · 0.00 · +18% | 100% · 115 · 0.00 · +43% | 100% · 100 · 0.12 · +58% | 100% · 79 · 0.38 · +74% | 100% · 73 · 0.93 · +69% | 100% · 68 · 2.18 · +77% |
| dqn_general (argmax) | 100% · 140 · 0.00 · +5% | 100% · 97 · 0.06 · +27% | 100% · 89 · 0.63 · +45% | 100% · 70 · 0.79 · +61% | 100% · 68 · 1.51 · +60% | 100% · 63 · 2.54 · +68% |
| reinforce_general (softmax T=1) | 100% · 149 · 0.00 · +11% | – | 100% · 100 · 1.43 · +64% | – | 100% · 82 · 7.79 · +92% | – |
| reinforce_general (argmax) | 100% · 137 · 0.00 · +3% | – | 100% · 90 · 2.13 · +47% | – | 100% · 70 · 4.03 · +66% | – |
| greedy | 100% · 137 · 0.00 · +3% | 100% · 98 · 0.36 · +26% | 100% · 89 · 1.50 · +45% | 100% · 70 · 1.64 · +61% | 100% · 69 · 3.61 · +61% | 100% · 64 · 3.69 · +72% |
| classical | 100% · 134 · 0.00 · +0% | 100% · 98 · 0.00 · +0% | 100% · 91 · 0.00 · +0% | 100% · 73 · 0.03 · +0% | 100% · 72 · 0.04 · +0% | 100% · 67 · 0.05 · +0% |
| random | 0% · 600 · 0.00 | 0% · 560 · 1.79 | 0% · 600 · 10.36 | 0% · 600 · 25.65 | 0% · 600 · 48.02 | 0% · 600 · 75.47 |

`dqn_general` meets every quality bar: 100% success everywhere (incl. 8×40 and 10×50), median 100 vs greedy 89 on 4×20
(bar: ≤ 1.5×), and fewer collisions than greedy in every multi-agent configuration. Softmax (T=0.3) trades 7–20% longer
episodes for 1.2–5× fewer collisions than argmax. `dqn_fixed_4a20t` (fine-tuned on one seeded 4×20 layout) solves that
layout in 77 steps with argmax (greedy 79, classical 83). Details and ablations: [REPORT.md](REPORT.md).


## Ablation presets

The Experiments page has one-click presets; each queues training runs named `abl_<preset>_<arm>_<variant>` from
`configs/ablation_base.yaml` (general curriculum, 3M transitions for `full`, 300k for `quick`):

| preset | arms |
|---|---|
| `soft_update` | soft τ=0.005 every step vs hard copy every 1000 gradient steps |
| `weight_decay` | Adam weight decay 1e-4 vs 0 |
| `dqn_vs_reinforce` | DQN vs REINFORCE, same budget |
| `general_vs_fixed` | random layouts + curriculum vs one seeded 4×20 layout, both from scratch |
| `softmax_vs_argmax` | eval job: dqn_general with softmax T=0.3 vs argmax on 1×5, 4×20, 8×40 |

The `full` runs are shipped (`runs/abl_*_full/summary.json`) and load into the Experiments page on first start.

## Repo layout

```
backend/marl_mtsp/{env,models,algos,training,eval,registry}/   core library
backend/api/            FastAPI app, job queue, simulation sessions
backend/configs/        training configs (shipped models + ablations)
backend/tests/          pytest
frontend/               React + TypeScript + Vite (canvas, uPlot)
models/                 shipped checkpoints + eval reports
runs/                   TensorBoard logs (only summary.json is committed)
```
