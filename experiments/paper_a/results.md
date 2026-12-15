# Paper A results

3M agent transitions per run, up to 5 seeds per arm. Final evaluation of each run's best checkpoint on 100 seeded layouts per config. Values are mean ± 95% CI over seeds (t-distribution); p = Welch t-test vs `default` on the 4x20 softmax metric.

## 4 agents / 20 targets (softmax T=0.3)

| arm | seeds | success % | median len | path | collisions | p(len) | p(coll) | transitions to 95% val (runs reaching) | wall s |
|---|---|---|---|---|---|---|---|---|---|
| default | 5 | 100.0 ± 0.0 | 101.4 ± 1.2 | 4.06 ± 0.04 | 0.24 ± 0.08 | nan | nan | 150 ± 0k (5/5) | 140 ± 31 |
| hard_target | 5 | 100.0 ± 0.0 | 106.6 ± 3.3 | 4.15 ± 0.09 | 0.57 ± 0.40 | 0.009 | 0.079 | 150 ± 0k (5/5) | 141 ± 31 |
| no_double | 5 | 100.0 ± 0.0 | 101.5 ± 2.1 | 4.04 ± 0.05 | 0.39 ± 0.35 | 0.912 | 0.294 | 150 ± 0k (5/5) | 138 ± 36 |
| mse | 5 | 100.0 ± 0.0 | 101.0 ± 2.5 | 3.99 ± 0.07 | 0.19 ± 0.15 | 0.701 | 0.489 | 150 ± 0k (5/5) | 148 ± 36 |
| gamma_0.8 | 5 | 100.0 ± 0.0 | 119.9 ± 2.9 | 4.59 ± 0.07 | 0.41 ± 0.29 | 0.000 | 0.162 | 150 ± 0k (5/5) | 147 ± 49 |
| no_wd | 5 | 100.0 ± 0.0 | 102.9 ± 2.8 | 4.08 ± 0.09 | 0.36 ± 0.14 | 0.224 | 0.069 | 150 ± 0k (5/5) | 150 ± 37 |
| wd_0.01 | 5 | 97.2 ± 1.6 | 335.6 ± 39.5 | 10.80 ± 1.26 | 76.78 ± 29.13 | 0.000 | 0.002 | 563 ± 119k (4/5) | 211 ± 50 |
| no_curriculum | 5 | 100.0 ± 0.0 | 102.7 ± 2.3 | 4.09 ± 0.09 | 0.24 ± 0.35 | 0.220 | 0.965 | 240 ± 102k (5/5) | 133 ± 26 |
| dueling | 5 | 100.0 ± 0.0 | 102.4 ± 1.1 | 4.05 ± 0.07 | 0.42 ± 0.32 | 0.127 | 0.196 | 150 ± 0k (5/5) | 152 ± 34 |
| attention | 5 | 100.0 ± 0.0 | 102.3 ± 2.8 | 4.06 ± 0.12 | 0.44 ± 0.26 | 0.441 | 0.095 | 150 ± 0k (5/5) | 396 ± 96 |
| per | 5 | 100.0 ± 0.0 | 100.9 ± 1.3 | 4.07 ± 0.07 | 0.32 ± 0.16 | 0.449 | 0.230 | 150 ± 0k (5/5) | 556 ± 64 |
| thesis_recipe | 5 | 100.0 ± 0.0 | 118.6 ± 6.1 | 4.50 ± 0.14 | 1.44 ± 0.49 | 0.001 | 0.002 | 480 ± 306k (5/5) | 92 ± 18 |
| reinforce | 5 | 100.0 ± 0.0 | 92.9 ± 2.2 | 3.81 ± 0.06 | 2.22 ± 0.91 | 0.000 | 0.004 | 959 ± 87k (5/5) | 118 ± 21 |
| fixed | 5 | 98.6 ± 3.2 | 140.6 ± 42.2 | 5.46 ± 1.52 | 57.65 ± 102.29 | 0.061 | 0.194 | 150 ± 0k (5/5) | 74 ± 22 |

## Generalisation and selection rule

| arm | 1x5 softmax | 8x40 softmax (out of training range) | 4x20 argmax len | 4x20 argmax coll |
|---|---|---|---|---|
| default | 100.0 ± 0.0% / 167.7 ± 2.1 | 100.0 ± 0.0% / 78.3 ± 1.2 | 89.4 ± 1.9 | 1.12 ± 0.44 |
| hard_target | 100.0 ± 0.0% / 175.0 ± 3.6 | 100.0 ± 0.0% / 80.1 ± 5.1 | 92.1 ± 3.6 | 1.25 ± 0.84 |
| no_double | 100.0 ± 0.0% / 168.0 ± 3.9 | 100.0 ± 0.0% / 77.8 ± 2.6 | 89.7 ± 1.2 | 1.42 ± 0.59 |
| mse | 100.0 ± 0.0% / 168.3 ± 3.1 | 100.0 ± 0.0% / 76.9 ± 1.5 | 90.4 ± 1.4 | 0.37 ± 0.19 |
| gamma_0.8 | 100.0 ± 0.0% / 197.4 ± 6.3 | 100.0 ± 0.0% / 87.3 ± 2.6 | 92.7 ± 0.7 | 1.35 ± 0.66 |
| no_wd | 100.0 ± 0.0% / 174.2 ± 4.5 | 100.0 ± 0.0% / 78.7 ± 1.8 | 90.9 ± 1.5 | 3.81 ± 8.88 |
| wd_0.01 | 70.2 ± 7.3% / 420.0 ± 50.5 | 99.2 ± 1.0% / 284.0 ± 59.7 | 600.0 ± 0.0 | 21.06 ± 33.01 |
| no_curriculum | 100.0 ± 0.0% / 165.9 ± 4.2 | 100.0 ± 0.0% / 78.3 ± 1.9 | 89.3 ± 1.3 | 0.83 ± 1.00 |
| dueling | 100.0 ± 0.0% / 169.0 ± 2.8 | 100.0 ± 0.0% / 78.4 ± 0.8 | 89.5 ± 1.2 | 0.91 ± 1.17 |
| attention | 100.0 ± 0.0% / 169.2 ± 6.8 | 100.0 ± 0.0% / 78.3 ± 2.3 | 89.7 ± 1.9 | 1.21 ± 0.68 |
| per | 100.0 ± 0.0% / 158.3 ± 3.5 | 100.0 ± 0.0% / 79.2 ± 2.4 | 90.4 ± 1.7 | 1.33 ± 0.74 |
| thesis_recipe | 100.0 ± 0.0% / 174.1 ± 4.1 | 100.0 ± 0.0% / 92.7 ± 4.9 | 97.6 ± 4.2 | 3.13 ± 0.53 |
| reinforce | 100.0 ± 0.0% / 139.0 ± 3.6 | 100.0 ± 0.0% / 75.2 ± 3.5 | 92.2 ± 2.5 | 2.15 ± 0.90 |
| fixed | 80.2 ± 16.8% / 328.3 ± 70.1 | 100.0 ± 0.0% / 96.2 ± 16.2 | 123.7 ± 34.4 | 131.59 ± 182.14 |

## Arms

- `default`: Double DQN, Huber, soft tau=0.005, wd 1e-4, gamma 0.95, curriculum, MLP 256x2
- `hard_target`: hard target copy every 1000 updates
- `no_double`: vanilla max target (no Double DQN)
- `mse`: MSE loss instead of Huber (thesis)
- `gamma_0.8`: gamma 0.8 (thesis)
- `no_wd`: no weight decay
- `wd_0.01`: weight decay 0.01 (thesis)
- `no_curriculum`: full N/M range sampled from the start
- `dueling`: dueling head
- `attention`: attention set encoder instead of MLP
- `per`: prioritized replay
- `thesis_recipe`: thesis hyperparameters: gamma 0.8, MSE, no Double DQN, wd 0.01, batch 64, no grad clip
- `reinforce`: REINFORCE, same observation/curriculum/budget
- `fixed`: one seeded 4x20 layout, no curriculum (validated on random 4x20)

Figures: `figures/*.png` (mean ± 95% CI bands over seeds).
