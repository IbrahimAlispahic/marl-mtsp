# Evaluation report: reinforce_general

200 episodes per config (layout seed base 10000).

| policy | N | M | success | median len | mean len | path len | opt. gap | collisions | reward |
|---|---|---|---|---|---|---|---|---|---|
| reinforce_general (softmax T=1) | 1 | 5 | 100.0% | 149 | 149.1 | 1.49 | +11.4% | 0.00 | 120.8 |
| reinforce_general (softmax T=1) | 4 | 20 | 100.0% | 100 | 102.4 | 4.09 | +63.5% | 1.43 | 453.8 |
| reinforce_general (softmax T=1) | 8 | 40 | 100.0% | 82 | 82.3 | 6.56 | +91.9% | 7.79 | 871.7 |
| reinforce_general (argmax) | 1 | 5 | 100.0% | 137 | 137.3 | 1.37 | +2.7% | 0.00 | 120.6 |
| reinforce_general (argmax) | 4 | 20 | 100.0% | 90 | 92.0 | 3.68 | +47.4% | 2.13 | 450.8 |
| reinforce_general (argmax) | 8 | 40 | 100.0% | 70 | 71.1 | 5.68 | +66.3% | 4.03 | 876.6 |
| dqn_general (softmax T=0.3) | 1 | 5 | 100.0% | 168 | 167.3 | 1.58 | +17.9% | 0.00 | 121.6 |
| dqn_general (softmax T=0.3) | 4 | 20 | 100.0% | 100 | 102.5 | 3.95 | +57.9% | 0.12 | 452.1 |
| dqn_general (softmax T=0.3) | 8 | 40 | 100.0% | 73 | 74.6 | 5.77 | +68.5% | 0.93 | 873.2 |
| random | 1 | 5 | 0.0% | 600 | 600.0 | 5.31 | +nan% | 0.00 | -105.4 |
| random | 4 | 20 | 0.0% | 600 | 600.0 | 21.27 | +nan% | 10.36 | -359.5 |
| random | 8 | 40 | 0.0% | 600 | 600.0 | 42.57 | +nan% | 48.02 | -608.2 |
| greedy | 1 | 5 | 100.0% | 137 | 137.8 | 1.38 | +3.0% | 0.00 | 120.7 |
| greedy | 4 | 20 | 100.0% | 89 | 90.8 | 3.63 | +45.3% | 1.50 | 451.5 |
| greedy | 8 | 40 | 100.0% | 69 | 68.9 | 5.51 | +61.1% | 3.61 | 875.5 |
| classical | 1 | 5 | 100.0% | 134 | 133.9 | 1.34 | +0.0% | 0.00 | 119.1 |
| classical | 4 | 20 | 100.0% | 91 | 93.1 | 2.51 | +0.0% | 0.00 | 421.5 |
| classical | 8 | 40 | 100.0% | 72 | 74.6 | 3.42 | +0.0% | 0.04 | 821.1 |

REINFORCE baseline trained on the same curriculum; dqn_general shown for comparison.
