# Evaluation report: dqn_fixed_4a20t

100 episodes per config (layout seed base 42).

| policy | N | M | success | median len | mean len | path len | opt. gap | collisions | reward |
|---|---|---|---|---|---|---|---|---|---|
| dqn_fixed_4a20t (softmax T=0.3) [fixed layout] | 4 | 20 | 100.0% | 84 | 85.1 | 3.31 | +29.9% | 0.00 | 444.6 |
| dqn_fixed_4a20t (argmax) [fixed layout] | 4 | 20 | 100.0% | 77 | 77.0 | 3.08 | +20.8% | 0.00 | 446.2 |
| dqn_general (softmax T=0.3) [fixed layout] | 4 | 20 | 100.0% | 82 | 84.6 | 3.31 | +29.6% | 0.18 | 445.3 |
| dqn_general (argmax) [fixed layout] | 4 | 20 | 100.0% | 77 | 77.0 | 3.08 | +20.8% | 0.00 | 446.2 |
| greedy [fixed layout] | 4 | 20 | 100.0% | 79 | 79.0 | 3.16 | +23.9% | 0.00 | 447.4 |
| classical [fixed layout] | 4 | 20 | 100.0% | 83 | 83.0 | 2.55 | +0.0% | 0.00 | 425.3 |
| dqn_fixed_4a20t (softmax T=0.3) | 4 | 20 | 100.0% | 102 | 103.3 | 3.97 | +60.2% | 0.45 | 449.9 |
| dqn_general (softmax T=0.3) | 4 | 20 | 100.0% | 100 | 102.6 | 3.95 | +59.6% | 0.03 | 452.2 |
| greedy | 4 | 20 | 100.0% | 90 | 91.8 | 3.67 | +48.2% | 2.05 | 451.0 |

First block: the fixed training layout (seeded_layout seed=42), 100 episodes (differences come from softmax sampling). Second block: random held-out 4x20 layouts.
