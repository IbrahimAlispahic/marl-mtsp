# Progress

- M1 Contracts + config schema + env core, policies/baselines, eval, registry (orchestrator).
- M2 Env + baseline tests: 56 tests (sub-agent A); one bit-identical speed-up (distance matrix computed once, −25% step time).
- M3 DQN / Double DQN / REINFORCE, curriculum, trainer, CLIs. Smoke 1×1: 300 → 55 steps in 5 s; 1×4 learned in 16 s.
- M4 Backend (sub-agent C): REST, job queue (spawned processes), /ws/sim, /ws/train, 10 API/WS tests.
- M5 Frontend (sub-agent D): Simulation / Training / Experiments / Models pages, mock server, 17 vitest, Playwright e2e.
- M6 Training:
  - dqn_general_v1 (6M transitions, 2.7 min) already met every quality bar → shipped config uses 10M for margin.
  - REINFORCE probes: lr 3e-4/ent 0.01 stalled; 5e-4 & 1e-3 collapsed (entropy→0); 2e-3/ent 0.03/16 envs learned → shipped.
  - `make train-default` (marl_mtsp.ship): all 3 models + 8 ablation arms + reports in 7.4 min + 1 min eval.
  - Quality bars: all pass (see models/dqn_general/eval_report.md).
- M7 UI checked in browser: sim 4×20 / 8×40 with same model, compare mode, trails, Q-bars, training job start → live charts → preview → stop → model listed.
- M8 Independent verification (fresh reviewer, clean clone): every checklist item PASS; independent eval reproduced eval_report.md exactly;
  3M-step reduced repro within variance (4×20 median 102 vs 100). Fixed after review: shipped models guarded against overwrite/delete
  (API 409 + trainer refusal), committed stray UI test runs removed (+ .gitignore whitelist), run-to-end/high-speed now stream every
  frame (`batch`), per-policy selection in compare mode (softmax vs argmax side by side), step-0 Q-values, export reflects live
  settings, doc number mismatches, docker volumes for models/runs, Experiments/Models/Training UX and a11y fixes.
- M9 Docs: README, REPORT, CONTRACTS updated.
