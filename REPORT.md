# Final report: multi-agent TSP with deep RL

## How to run

```bash
make setup          # venv + npm ci + Playwright chromium
make dev            # backend :8000 + frontend :5173 (opens the browser)
make test           # pytest (78 tests) + vitest (20 tests);  make e2e for the Playwright test
make train-default  # retrain all shipped models + ablations + eval reports (~9 min on an M3 Max, 6 workers)
docker compose up --build   # single container on :8000
```

## Final hyperparameters

| | value |
|---|---|
| network | shared MLP 87 → 256 → 256 → 9 (ReLU), no dueling, float32 |
| algorithm | Double DQN, Huber loss, grad-norm clip 10 |
| replay | one shared buffer, 1M transitions, uniform sampling, batch 256 |
| optimiser | Adam lr 1e-3 (constant), weight decay 1e-4 |
| γ | 0.95 |
| target net | soft update τ = 0.005 every gradient step |
| exploration | ε 1.0 → 0.05 linearly over the first 30% of transitions |
| learning starts | 10k transitions |
| update ratio | 1 gradient step per vectorised env step (32 envs ≈ 110 agent transitions) |
| vectorised envs | 32, per-episode N, M from the curriculum |
| curriculum | N ∈ [1, a], M ∈ [1, t], (a, t) = (2,5) → (3,10) → (4,15) → (5,20) → (6,25); advance at ≥ 90% success over 200 episodes (≥ 300 per level) |
| budget | 10M agent transitions (`dqn_general`), 5.8 min wall time |
| inference | softmax over Q, T = 0.3 |

Reward weights are the spec defaults: −0.05/step, +20/visit, +0.2 closer / −0.5 farther (−5 when one target is left)
from the agent's assigned target, −1 wall, −1 per collision partner, λ = 0 (no team mixing), sign-based shaping.

REINFORCE (`reinforce_general`): same net trunk with a softmax head, Adam lr 2e-3, entropy bonus 0.03, γ 0.95,
16 envs per on-policy batch of full episodes, normalised advantages from a mean-return baseline, 10M transitions (6.0 min).

`dqn_fixed_4a20t`: warm start from `dqn_general`, seeded layout 42 (4 agents, 20 targets), ε 0.2 → 0.02, lr 5e-4,
1M transitions (17 s).

### What changed during tuning and why

- **Update ratio.** The spec suggests 1 gradient step per 4 vectorised steps. I used 1 per step: the env (0.5 ms per
  batched step) and the MLP update (~1.5 ms) are cheap, and the higher replay ratio converged faster in wall-clock
  terms. A 6M-transition first run already met every quality bar in 2.7 min, so DQN needed no further reward or
  architecture tuning. The shipped run uses 10M for margin. The attention set-encoder, the dueling head and
  prioritised replay are implemented but not needed.
- **REINFORCE.** The first probe (lr 3e-4, entropy 0.01, 32 envs) barely moved in 1.5M transitions. Of three
  follow-up probes, lr 5e-4/1e-3 with entropy 0.01/0.02 **collapsed to a deterministic policy** (entropy → 0, 0%
  success). lr 2e-3 with entropy 0.03 and 16 envs per batch learned, so it ships with those settings.
- **Evaluation.** The optimality gap first used the classical planner's route through target centres. That ignores
  the 0.05 visit radius and made every policy look "better than optimal". The reference is now the classical policy's
  *executed* path. The softmax RNG is reseeded per (N, M), so the same policy/config gives the same numbers in every
  report.
- **Env.** Profiling showed the agent–target distance matrix was computed 3× per step; it is now computed once
  (−25% step time). Layout sampling relaxed the target spacing too eagerly at M = 50; the counter now resets on progress.

## Results (200 held-out layouts per config, seed base 10000)

Cell: success · median episode length · collisions per episode · optimality gap (total path vs the `classical`
executed path). Training range was N ≤ 6, M ≤ 25.

| policy | 1×5 | 2×8 | 4×20 | 6×25 | 8×40 | 10×50 |
|---|---|---|---|---|---|---|
| dqn_general (softmax T=0.3) | 100% · 168 · 0.00 · +18% | 100% · 115 · 0.00 · +43% | 100% · 100 · 0.12 · +58% | 100% · 79 · 0.38 · +74% | 100% · 73 · 0.93 · +69% | 100% · 68 · 2.18 · +77% |
| dqn_general (argmax) | 100% · 140 · 0.00 · +5% | 100% · 97 · 0.06 · +27% | 100% · 89 · 0.63 · +45% | 100% · 70 · 0.79 · +61% | 100% · 68 · 1.51 · +60% | 100% · 63 · 2.54 · +68% |
| reinforce_general (softmax T=1) | 100% · 149 · 0.00 · +11% | – | 100% · 100 · 1.43 · +64% | – | 100% · 82 · 7.79 · +92% | – |
| reinforce_general (argmax) | 100% · 137 · 0.00 · +3% | – | 100% · 90 · 2.13 · +47% | – | 100% · 70 · 4.03 · +66% | – |
| greedy | 100% · 137 · 0.00 · +3% | 100% · 98 · 0.36 · +26% | 100% · 89 · 1.50 · +45% | 100% · 70 · 1.64 · +61% | 100% · 69 · 3.61 · +61% | 100% · 64 · 3.69 · +72% |
| classical | 100% · 134 · 0.00 · +0% | 100% · 98 · 0.00 · +0% | 100% · 91 · 0.00 · +0% | 100% · 73 · 0.03 · +0% | 100% · 72 · 0.04 · +0% | 100% · 67 · 0.05 · +0% |
| random | 0% · 600 · 0.00 | 0% · 560 · 1.79 | 0% · 600 · 10.36 | 0% · 600 · 25.65 | 0% · 600 · 48.02 | 0% · 600 · 75.47 |

### Quality bars (`dqn_general`, softmax T=0.3): all pass

| bar | result |
|---|---|
| 1×5 success ≥ 98% | 100% |
| 4×20 success ≥ 95% | 100% |
| 4×20 median length ≤ 1.5× greedy | 100 vs 89 (1.12×) |
| 8×40 success ≥ 80% (generalisation) | 100%, and 100% at 10×50 |
| beats random by a wide margin | random never finishes (0%) |
| fewer collisions than greedy | yes in every multi-agent config (e.g. 4×20: 0.12 vs 1.50) |

Generalisation: the one shared network runs unchanged from 1×1 to 10×50. It never saw more than 6 agents or 25
targets in training and still finishes 100% of 8×40 and 10×50 layouts.

### Fixed-layout model (`models/dqn_fixed_4a20t/eval_report.md`)

On its seeded 4×20 layout, `dqn_fixed_4a20t` finishes in 77 steps with argmax (84 median with softmax), with zero
collisions. Greedy takes 79 and classical 83. Fine-tuning reached its best validation score after 50k transitions
(17 s). `dqn_general` was already as good on this layout (77 with argmax), so the fine-tune's value is speed of
convergence, not a better final policy. On random 4×20 layouts the fine-tuned model is slightly worse than the general
one (median 102 vs 100), which is the expected specialisation trade-off.

## Ablations (shipped `full` runs, 3M transitions each, seed 0, validation on 30 held-out 1×5 and 4×20 layouts)

| ablation | finding |
|---|---|
| **Soft vs hard target update** | Soft (τ = 0.005): best val score 0.782, reached at 1.2M transitions, final 4×20 median 98, loss std (last 30%) 0.008. Hard (copy every 1000 steps): 0.772, reached only at 2.4M, final 4×20 median 104, loss std 0.037, so about 4–5× noisier. Soft updates converge faster and more smoothly. |
| **Weight decay 1e-4 vs 0** | Small effect: best val 0.782 vs 0.772. Without weight decay, 1×5 median is 189.5 vs 175.5 (worse) but training-time collisions are 0.40 vs 0.88 (better). Inconclusive with one seed; kept on per the spec. |
| **Softmax vs argmax at validation** | Argmax gives the shortest episodes (4×20: 89 vs 100). Softmax T=0.3 gives 5× fewer collisions there (0.12 vs 0.63) and 1.2–2× fewer at 6×25–10×50. Small random perturbations break symmetric head-on situations instead of repeating them. Neither mode got stuck at this scale (100% success both ways). The temperature slider in the UI shows the trade-off. |
| **DQN vs REINFORCE** | DQN reaches 100% validation success after 150k transitions; REINFORCE needs ~930k (6× more) and only after a collapse-prone lr/entropy search. At the end, REINFORCE's greedy (argmax) paths are about as short as DQN's, but it collides 1.5–3× more (4×20: 2.13 vs 0.63; 8×40: 4.03 vs 1.51), and its update loss is noisier (std 0.019 vs 0.008). DQN is faster and more stable to train. REINFORCE's *validation* score (success − length/max_steps, softmax) is slightly higher because the score ignores collisions. |
| **General vs fixed layout** | From scratch, the fixed seeded 4×20 layout reaches its best validation (median 87 on that layout) in 64 s wall time. The general curriculum run takes 115 s and must also cover N ≤ 6, M ≤ 25. Fine-tuning `dqn_general` on the fixed layout converges in 50k transitions / 17 s. Targeted training converges much faster, but only solves its one layout well. |

The soft/wd arms, `dqn_vs_reinforce/dqn` and `general_vs_fixed/general` share one config and seed and gave identical
curves, which confirms training is deterministic.

## Training wall times (Apple M3 Max, 14 cores, CPU only, 2 torch threads per job)

| run | transitions | wall time |
|---|---|---|
| dqn_general (6 jobs in parallel) | 10M | 346 s |
| dqn_general alone (first tuning run) | 6M | 162 s |
| reinforce_general | 10M | 362 s |
| dqn_fixed_4a20t (fine-tune) | 1M | 17 s |
| each ablation arm | 3M | 64–124 s |
| smoke N=1, M=1 | 40k | 5 s (pytest smoke test: ~6 s) |
| full `make train-default` incl. eval reports | – | ≈ 8.5 min |

## Known limitations and next steps

- Every result is one seed. Ablation differences such as weight decay are within run-to-run noise. Next: 3–5 seeds
  with confidence intervals, which costs minutes, not hours.
- The learned policy follows the hand-crafted greedy assignment in the observation. It does not learn coordination
  beyond it, so episode length tracks greedy. The classical planner's total path is 30–45% shorter in multi-agent
  configurations, while its makespan is similar. Next: drop or soften the assignment features and add a team reward
  (λ > 0) or a makespan-aware reward, then use the set-encoder.
- The softmax temperature works on raw Q-values, so its effect depends on reward scale. Q gaps between "direct" and
  "oblique" approach moves are small with sign-based shaping, which is why T=0.3 lengthens 1×5 episodes by ~20%.
- Collisions rise with density (10×50: 2.2 per episode at T=0.3). There is no hard collision avoidance.
- WebM export only (no GIF). Compare-mode export records the left canvas.
- The API's job queue is in-process (spawned children). It is not distributed and jobs don't survive a server restart
  (they are marked failed).
