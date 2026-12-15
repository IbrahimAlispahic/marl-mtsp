# Paper A: findings (first full run, 14 arms × 5 seeds, 3M transitions each)

Numbers: `results.md` (mean ± 95% CI, Welch t-test vs `default`). Curves: `figures/`. Rerun: `make paper-a`.

## Thesis claims revisited

| Thesis claim | Result | Evidence (4x20, softmax) |
|---|---|---|
| Soft target updates help | **Confirmed (small effect)** | hard copy: median 106.6 vs 101.4 steps, p = 0.009 |
| Weight decay is crucial | **Refuted** | 1e-4 vs 0: no difference (p = 0.22). The thesis value 0.01 is harmful: 336 vs 101 steps, 77 collisions, and validation **collapses to 0% after ~1.5M transitions in 5/5 seeds**. Only best-checkpoint selection rescues it. |
| Softmax selection avoids local minima | **Reframed as a trade-off** | argmax is 12% shorter (89 vs 101 steps) with 4.7× more collisions (1.12 vs 0.24); neither gets stuck |
| Training on a fixed layout is faster | **Confirmed, but it doesn't generalise** | fixed: 1x5 success 80%, collisions on 4x20 up to 130 |
| DQN beats policy optimisation | **Partly** | REINFORCE needs ~6× more transitions to reach 95% val (959k vs 150k), then is 8% shorter but has 9× more collisions |

## What actually matters

1. **Discount γ.** γ = 0.8 → 18% longer episodes (p < 0.001) and 12% longer paths. At step size 0.01 the +20 visit reward is ~30 steps away, and 0.8³⁰ ≈ 0.001, so it barely reaches the decision.
2. **Weight-decay strength relative to Q scale.** 0.01 collapses training at γ = 0.95 but is survivable inside the full thesis recipe (γ = 0.8 keeps Q-values ~4× smaller). Hypothesis worth testing: L2 shrinkage hurts in proportion to the Q-value magnitude ≈ r/(1−γ).
3. **The full thesis recipe** (γ 0.8, MSE, no Double DQN, wd 0.01, batch 64, no clipping): +17% steps, 6× collisions, 3× slower to 95% validation, with a validation crash early in training.
4. **No significant effect at this budget:** Double DQN, Huber vs MSE, dueling head, attention encoder, prioritised replay, curriculum (curriculum only speeds reaching 95% validation: 150k vs 240k). Attention and PER cost 3–4× wall time.
5. **Everything generalises to 8x40** (outside the training range) except `wd_0.01`/`fixed`.

## Limitations of this run (fix before submission)

- **Validation saturates:** almost every arm is ≥95% at the first validation (150k transitions), so "transitions to 95%" is quantised at 150k. Needs denser early validation (e.g. every 25k for the first 600k).
- **The task is easy with the greedy assignment in the observation**, which is why most knobs don't matter. Repeat the key arms in Paper B's harder `assignment: none` setting, where stability tricks should matter much more.
- Single budget (3M) and a single environment configuration; one CPU type; wall times measured with 6 concurrent runs.
- Test the Q-scale × weight-decay hypothesis with a small grid (γ ∈ {0.8, 0.9, 0.95, 0.99} × wd ∈ {0, 1e-4, 1e-3, 1e-2}).
