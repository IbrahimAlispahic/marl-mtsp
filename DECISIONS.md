# Decisions

Ambiguities resolved during the build (newest last).

1. **Single batched env implementation.** `VecMtspEnv` (padded arrays + masks) is the only dynamics code; `MtspEnv` wraps it with B=1. Avoids two diverging implementations.
2. **Other-agent target vector** in the observation is relative to the *observing* agent (same frame as its own targets), not to the other agent.
3. **Progress shaping** compares old vs new distance to the target assigned at the *previous* step (the one in the agent's observation).
4. **Layout sampling** is sequential rejection sampling; if it jams (only near M=50) the min distance is relaxed by 10% steps.
5. **Optimality gap** reference = the `classical` baseline's executed total path on the same layout (not its planned route through target centres, which ignores the visit radius and makes every policy look "better than optimal"). Averaged over successful episodes only.
6. **Eval layouts** are `seeded_layout(10000 + 1000·N + 100000·M + k)`; training layouts come from the trainer's RNG stream, so eval layouts are held out.
7. **"Double DQN"** is `algo: dqn` with `dqn.double: true` (UI offers three choices).
8. **Compare mode** is server side: one WS session steps two envs on the same layout in lockstep.
9. **Update ratio** 1 gradient step per vectorised step (not 1 per 4): cheap updates, faster wall-clock convergence.
10. **REINFORCE hyperparameters** lr 2e-3, entropy 0.03, 16 envs per batch (lower lr/entropy collapsed to a deterministic policy).
11. **Ablation arms ship as learning curves only** (`runs/abl_*_full/summary.json`); their model dirs are deleted by the ship script so the Models page lists only the three shipped models.
12. **Eval softmax RNG is reseeded per (N, M)** so identical policy/config pairs give identical numbers across reports.
13. **Validation score** = mean over val configs of `success − median_len / max_steps` (best checkpoint becomes `model.pt`). It ignores collisions by design (collisions are a reported metric, not a selection criterion).
14. **Seeded/manual `reset`** in the simulator re-creates the same layout (there is no "new" layout in those modes); `restart` is identical for them.
