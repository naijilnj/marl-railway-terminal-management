# Phase 1: Independent Experimental Audit & Result Validation

## 1. Dataset Validation

Independent inspection of [results.csv](file:///e:/Documents/station_master_marl/experiments/ppo_multiseed/results.csv) and [algorithm_summary.csv](file:///e:/Documents/station_master_marl/experiments/ppo_multiseed/algorithm_summary.csv) confirms:

- **Record counts**: `2,610` episode records in `results.csv` (`36` columns) and `54` aggregated group rows in `algorithm_summary.csv` (`69` columns).
- **Integrity**: `0` duplicate `(algorithm, coordination, training_seed, test_profile, evaluation_seed)` keys. `0` missing metric values. The only empty field is `training_seed` in the `360` deterministic non-learning rows (`4` algorithms × `6` profiles × `15` evaluation seeds).
- **Exact summary reconciliation**: Recalculating all group means and standard deviations directly from `results.csv` matches `algorithm_summary.csv` with a maximum discrepancy of **`0.00e+00`**.
- **Evaluation & training seeds**:
  - `15` held-out evaluation seeds (`1000001`–`1000015`), strictly disjoint from the `5` training seeds (`11, 22, 33, 44, 55`).
  - `6` traffic profiles (`435` records each): `low_traffic`, `moderate_traffic`, `high_traffic`, `peak_hour`, `platform_disruption`, `extreme_stress`.

### Sample-Size & Condition Imbalance
| Algorithm | Coordination | Records (`N`) | Per-Profile `n` | Notes |
|---|---|---:|---:|---|
| `matching` | `matching` | 90 | 15 | Global bipartite graph matcher |
| `best_fit` | `lowest_id` | 90 | 15 | Centralized queue-level heuristic |
| `fcfs` | `lowest_id` | 90 | 15 | Centralized queue-level heuristic |
| `priority_first` | `lowest_id` | 90 | 15 | Centralized queue-level heuristic |
| `mappo` | `lowest_id` | 450 | 75 | 5 training seeds × 15 eval seeds |
| `independent_ppo` | `lowest_id` | 450 | 75 | 5 training seeds × 15 eval seeds |
| `centralized_ppo` | `lowest_id`, `random`, `coordinated` | 1,350 (450 each) | 75 each | 3 coordination modes × 5 × 15 |

> [!WARNING]
> **Methodological Limitations in Raw Aggregation:**
> 1. **Pseudoreplication:** Treating `n = 75` RL rows per profile as independent inflates sample size 5× over `n = 15` evaluation seeds. All paired tests below collapse the 5 training seeds per `(profile, evaluation_seed)` first (`n = 90` matched blocks across all 6 profiles).
> 2. **Asymmetric Information:** `fcfs`, `priority_first`, `best_fit`, and `matching` observe the full free-platform set centrally and never collide (`0.0` conflicts), whereas `mappo`, `independent_ppo`, and `centralized_ppo(lowest_id/random)` act simultaneously without inter-agent communication.
> 3. **Survivorship Bias in Wait Time:** `independent_ppo` reports `4.09` ticks average wait **only because it serves 4.75% of trains** (mostly early arrivals when the queue is empty) while stranding/diverting the remaining 95.25%.

---

## 2. Recalculated Overall Comparison (By Algorithm & Coordination)

Each row averages equally across all 6 traffic profiles (`90` evaluation blocks for baselines, `450` runs = `90` matched blocks for each RL configuration):

| Rank (Service / Wait) | Algorithm (Coordination) | Avg Wait (ticks) | Service % | Stranded | Diverted | Invalid | Conflicts | Util. | Priority Comp. | Total Reward |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | `matching` (`matching`) | **19.44** | **74.01%** | 5.29 | 34.80 | 0.0 | 0.0 | **0.527** | 0.770 | **-286.68** |
| **2** | `best_fit` (`lowest_id`) | 19.81 | 73.84% | 5.34 | 34.93 | 0.0 | 0.0 | 0.526 | 0.770 | -291.67 |
| **3** | `fcfs` (`lowest_id`) | 19.96 | 73.84% | 5.43 | 34.86 | 0.0 | 0.0 | 0.526 | **0.771** | -293.87 |
| **4** | `priority_first` (`lowest_id`) | 20.06 | 73.68% | 5.31 | 35.21 | 0.0 | 0.0 | 0.524 | 0.767 | -293.21 |
| **5** | `mappo` (`lowest_id`) | 20.24 | 73.19% | **5.06** | 36.14 | **0.0** | 26.06 | 0.516 | 0.755 | -307.70 |
| **6** | `centralized_ppo` (`coordinated`) | 33.02 | 35.74% | 10.97 | 67.67 | 554.69 | 0.0 | 0.193 | 0.343 | -988.55 |
| **7** | `centralized_ppo` (`random`) | 34.06 | 34.71% | 11.23 | 68.46 | 427.79 | 160.52 | 0.184 | 0.333 | -915.56 |
| **8** | `centralized_ppo` (`lowest_id`) | 25.98 | 22.53% | 13.49 | 75.47 | 524.88 | 315.63 | 0.114 | 0.223 | -1095.60 |
| **9** | `independent_ppo` (`lowest_id`) | 4.09* | **4.75%** | 15.89 | 85.41 | 115.69 | 3.79 | 0.019 | 0.037 | -681.76 |

*\*Survivorship bias: `independent_ppo` only serves ~4.75% of trains, so its wait metric is not comparable.*

---

## 3. Scenario-by-Scenario Breakdown (Selected Key Regimes)

| Scenario | `matching` (Srv / Wait) | `best_fit` (Srv / Wait) | `mappo` (Srv / Wait / Conf) | `centralized_ppo (coord)` (Srv / Wait / Inv) | `independent_ppo` (Srv / Wait) |
|---|---|---|---|---|---|
| `low_traffic` | 100.0% / **0.00** | 100.0% / 0.95 | 100.0% / 1.93 / 28.6 | 76.6% / 3.58 / 728.9 | 16.1% / 3.00 |
| `moderate_traffic` | 100.0% / **0.71** | 100.0% / 1.70 | 100.0% / 2.77 / 45.5 | 55.3% / 24.45 / 646.2 | 4.9% / 4.81 |
| `high_traffic` | **76.7%** / **26.49** | 75.7% / 26.88 | 74.9% / 26.92 / 20.0 | 24.7% / 43.13 / 514.1 | 2.0% / 3.57 |
| `peak_hour` | 54.3% / 27.31 | **54.7%** / 27.23 | 53.5% / **26.90** / 26.0 | 19.5% / 35.72 / 499.1 | 1.8% / 3.94 |
| `platform_disruption` | **80.1%** / 26.51 | 79.9% / 26.70 | 79.0% / **26.50** / 20.3 | 26.8% / 43.87 / 482.1 | 2.7% / 4.30 |
| `extreme_stress` | **33.0%** / 35.63 | 32.8% / **35.41** | 31.7% / 36.42 / 16.0 | 11.5% / 47.41 / 457.7 | 1.1% / 4.93 |

---

## 4. Paired Statistical Significance (`n = 90` Matched Blocks)

Collapsing the 5 training seeds per `(test_profile, evaluation_seed)` yields `n = 90` matched pairs:

| Comparison | Metric | Mean Diff (A − B) | Cohen's $d_z$ | Paired $t$-test $p$ | Wilcoxon $p$ | Conclusion |
|---|---|---:|---:|---:|---:|---|
| `mappo` vs `matching` | `avg_wait` | +0.802 | +0.526 | `2.95e-06` | `2.96e-06` | `matching` significantly lower wait |
| `mappo` vs `matching` | `service_%` | -0.829% | -0.457 | `3.81e-05` | `2.00e-05` | `matching` significantly higher service |
| `mappo` vs `fcfs` | `avg_wait` | +0.284 | +0.263 | `0.0143` | `0.0103` | `fcfs` slightly lower wait (small effect) |
| `mappo` vs `priority_first` | `avg_wait` | +0.184 | +0.148 | `0.163` | `0.0711` | **No significant difference** in wait |
| `mappo` vs `centralized_ppo (lowest_id)` | `service_%` | **+50.66%** | **+3.191** | `< 1e-15` | `1.74e-16` | `mappo` massively outperforms |
| `mappo` vs `centralized_ppo (coord)` | `service_%` | **+37.44%** | **+2.683** | `< 1e-15` | `1.74e-16` | `mappo` massively outperforms |
| `mappo` vs `independent_ppo` | `service_%` | **+68.44%** | **+3.131** | `< 1e-15` | `1.74e-16` | `mappo` massively outperforms |

**Key Audit Takeaway:** `mappo` already closes ~99% of the gap to OR heuristics (`73.19%` vs `73.68%–74.01%` service, `20.24` vs `19.44–20.06` ticks wait, `0.0` invalid actions), and even beats all OR heuristics on `avg_wait` in `peak_hour` (`26.90`) and `platform_disruption` (`26.50`), **but** suffers from `26.06` claim conflicts/episode (under `lowest_id` resolution) and slightly lower service completion (`-0.83%` vs `matching`).
