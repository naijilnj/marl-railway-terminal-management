# Phase 7: Comprehensive Performance Evaluation Report (30 Held-Out Seeds)

## 1. Experimental Setup
- **Evaluation Seeds:** `30` held-out seeds (`2000001`–`2000030`) across all `6` traffic profiles (`low_traffic`, `moderate_traffic`, `high_traffic`, `peak_hour`, `platform_disruption`, `extreme_stress`) = `180` matched scenario blocks (`4,320` total episodes in [results_30seed.csv](file:///e:/Documents/station_master_marl/experiments/evaluation/results_30seed.csv)).
- **RL Seeds:** `5` independent training seeds (`11, 22, 33, 44, 55`) per RL architecture.
- **Ablation Study:** `3` training seeds (`11, 22, 33`) × `30` held-out eval seeds × `6` profiles = `540` episodes per variant ([ablation_results.csv](file:///e:/Documents/station_master_marl/experiments/ablation/ablation_results.csv)).

---

## 2. Overall Algorithm Performance (`summary_overall.csv`)

| Algorithm (Coordination) | `n` | Service % (95% CI) | Avg Wait | Med Wait | Max Wait | Stranded | Diverted | Invalid | Conflicts | Util. | Prio Comp. | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Best-Fit** (`lowest_id`) | 180 | **76.13%** (72.7–79.6) | 19.13 | 10.96 | 77.11 | 4.75 | 32.39 | 0.0 | 0.0 | **55.0%** | **80.3%** | 0.072 |
| **FCFS** (`lowest_id`) | 180 | 76.00% (72.6–79.4) | 19.32 | 14.28 | **58.86** | 4.82 | 32.52 | 0.0 | 0.0 | 54.8% | 80.1% | **0.068** |
| **Matching** (`matching`) | 180 | 75.98% (72.5–79.4) | **18.72** | **10.30** | 70.93 | 4.92 | 32.47 | 0.0 | 0.0 | 54.8% | 79.9% | 0.079 |
| **Priority-First** (`lowest_id`) | 180 | 75.96% (72.5–79.4) | 19.39 | 10.99 | 71.17 | 4.74 | 32.63 | 0.0 | 0.0 | 54.7% | 80.1% | **0.068** |
| **MAPPO Original** (`lowest_id`) | 900 | 75.31% (73.8–76.9) | 19.49 | 14.40 | 67.68 | 4.78 | 33.48 | 0.0 | 24.86 | 53.8% | 78.7% | 0.247 |
| **Concurrent IPPO** (`lowest_id`) | 900 | **74.33%** (72.8–75.9) | 21.72 | 17.90 | 61.52 | **4.33** | 35.13 | 0.0 | 21.48 | 52.5% | 77.0% | 0.592 |
| **MAPPO Improved** (`lowest_id`)* | 900 | 67.58% (65.5–69.7) | 15.62 | 10.40 | 60.68 | 6.22 | 41.35 | 0.0 | 23.31 | 45.5% | 70.5% | 0.290 |
| **MAPPO Improved** (`coordinated`)* | 900 | 67.46% (65.4–69.5) | 15.54 | 10.32 | 60.34 | 6.32 | 41.38 | 0.0 | **0.0** | 45.3% | 70.4% | 0.320 |

*\*Seed-stability finding:* `mappo_improved` achieved **`75.76%`** (seed 11), **`75.69%`** (seed 22), **`73.44%`** (seed 33), and **`75.23%`** (seed 44) — mean **`75.03%`** — but **seed 55 suffered late-training collapse (`37.78%`)**, pulling the 5-seed mean down to `67.58%` (and lowering `avg_wait` via partial-service survivorship). We retain all 5 seeds per Rule 7.

---

## 3. Key Findings & Validated Improvements

### 1. Valid-Action Masking Is Essential
In the controlled ablation ([ablation_summary.csv](file:///e:/Documents/station_master_marl/experiments/ablation/ablation_summary.csv)):
- Removing action masking (`no_action_mask`) caused service completion to collapse from **`73.01%` → `9.45%`**, invalid actions to spike from **`0.0` → `490.45`**, and conflicts to explode from **`26.34` → `1,434.41`**.

### 2. Concurrent Masked IPPO Rescues Independent PPO
Fixing the Phase 2 single-agent training vacuum and adding action masking (`concurrent_ippo`) raised Independent PPO from **`4.75%`** service completion (Phase 1) to **`74.33%`** (`0.0` invalid actions, `100.0%` service on `low_traffic` and `moderate_traffic`, `80.4%` on `platform_disruption`).

### 3. Ablation of Individual MAPPO Components (50k Steps, 3 Seeds)
| Ablation Variant | Service % | Avg Wait | Invalid | Conflicts | Finding |
|---|---:|---:|---:|---:|---|
| `no_extra_feats` (`lowest_id`) | **75.21%** | **18.87** | 0.0 | 26.13 | Simpler local obs generalized best across unseen profiles |
| `no_reward_shaping` (`lowest_id`) | 74.31% | 20.05 | 0.0 | 28.84 | Baseline reward had more conflicts (+2.50 vs `full_improved`) |
| `no_obs_norm` (`lowest_id`) | 74.10% | 20.86 | 0.0 | 30.08 | Unnormalized obs had highest conflicts among masked variants |
| `full_improved_coordinated` | 73.02% | 20.65 | 0.0 | **0.0** | Deterministic coordination eliminated all 26.34 conflicts |
| `full_improved` (`lowest_id`) | 73.01% | 20.66 | 0.0 | 26.34 | `RunningMeanStd` frozen on `moderate_traffic` slightly hurt OOD transfer |
| `no_action_mask` (`lowest_id`) | 9.45% | 11.69* | 490.45 | 1,434.41 | Masking is critical for feasibility |

### 4. Can MAPPO Compete with Matching?
- **Strengths:** Masked `mappo_original` (`75.31%` service, `19.49` wait) and seeds `11/22/44` of `mappo_improved` (`75.2%–75.8%`) operate **within ~0.7% service completion and ~0.8 ticks wait** of centralized `matching` (`75.98%`, `18.72`), while executing **decentralized** per-platform policies with `0.0` invalid actions.
- **Remaining Gap:** Under `extreme_stress` (`34.2%` vs `35.1%–35.6%`) and `platform_disruption` (`82.4%` vs `83.9%`), centralized OR matching still holds a small, statistically significant edge (`p < 1e-4`), and freezing `RunningMeanStd` normalization stats from `moderate_traffic` hurt out-of-distribution generalization to `extreme_stress`.

---

## 4. Follow-Up Experiment: Mixed-Profile `MAPPO v3` (Best-Validation Checkpointing, No OOD Norm)

Testing the Phase 7 hypothesis (`mixed_factory` over `moderate_traffic`, `high_traffic`, `peak_hour`, `platform_disruption` + best-validation checkpointing + `normalize_obs=False` + `use_extra_features=False` + `shaped_v2` + `use_action_mask=True`, 5 seeds × 100k steps, evaluated on the same 30 held-out seeds × 6 profiles = `900` episodes in [results_30seed_v3.csv](file:///e:/Documents/station_master_marl/experiments/mappo_v3/results_30seed_v3.csv)):

| Method | Service % (5 Seeds) | Avg Wait (ticks) | Invalid Actions | Conflicts | Seed Range (Service %) |
|---|---:|---:|---:|---:|---|
| **MAPPO v3** (`lowest_id`) | **75.36%** | 13.87 | **0.0** | 32.04 | — |
| **MAPPO v3** (`coordinated`) | **75.36%** | **13.71** | **0.0** | **0.00** | **74.80%–75.93%** (0 collapses) |
| **MAPPO Original** (`lowest_id`) | 75.31% | 19.49 | 0.0 | 24.86 | — |
| **Matching** (`matching`) | 75.98% | 18.72 | 0.0 | 0.00 | — |
| **Best-Fit** (`lowest_id`) | 76.13% | 19.13 | 0.0 | 0.00 | — |

### Paired Statistical Tests (`n = 180` Matched Blocks, [v3_stats.json](file:///e:/Documents/station_master_marl/experiments/reports/v3_stats.json))
- **`mappo_v3 (coordinated)` vs `mappo_original (lowest_id)`:**
  - **Avg Wait:** **`-5.78` ticks** (`13.71` vs `19.49`, Cohen's $d_z = -0.956$, Wilcoxon $p = 4.51 \times 10^{-20}$).
  - **Service %:** **`+0.04%`** (`75.36%` vs `75.31%`, $p = 0.43$, statistically equivalent) with **zero conflicts** (`0.0` vs `24.86`) and **zero seed collapses**.
- **`mappo_v3 (coordinated)` vs `matching (matching)`:**
  - **Avg Wait:** **`-5.01` ticks** (`13.71` vs `18.72`, $d_z = -0.723$, $p = 9.54 \times 10^{-15}$).
  - **Service %:** **`-0.63%`** (`75.36%` vs `75.98%`, $d_z = -0.388$, $p = 6.07 \times 10^{-8}$).
- **`mappo_v3 (coordinated)` vs `best_fit (lowest_id)`:**
  - **Avg Wait:** **`-5.42` ticks** (`13.71` vs `19.13`, $d_z = -0.829$, $p = 3.03 \times 10^{-17}$).
  - **Service %:** **`-0.78%`** (`75.36%` vs `76.13%`, $d_z = -0.555$, $p = 4.62 \times 10^{-12}$).

---

## 5. Multi-Seed MGR Chennai Central (MAS) Real-Timetable Benchmark (`10` Seeds × `288` Trains)

Evaluated across `10` seeds (`42`–`51`) on both the nominal real MAS timetable (`mgr_chennai_central_real`) and the disrupted MAS scenario (`mgr_chennai_central_disrupted`: 3 OHE closures + stochastic Express delays) in [mas_multiseed_summary.csv](file:///e:/Documents/station_master_marl/experiments/evaluation/mas_multiseed_summary.csv):

| Scenario | Method | Served | Avg Wait (min) | Max Wait (min) | Throat Conflicts | Rule Comp. |
|---|---|---:|---:|---:|---:|---:|
| **MAS Nominal** | **Bipartite Matching (2-A)** | 100.0% | **4.80 ± 0.00** | **52.0** | 27.0 ± 0.00 | 100.0% |
| **MAS Nominal** | **Greedy Best-Fit** | 100.0% | 6.80 ± 0.00 | 54.0 | 24.0 ± 0.00 | 100.0% |
| **MAS Nominal** | **FCFS / Priority-First** | 100.0% | 6.90 ± 0.00 | 54.0 | 24.0 ± 0.00 | 100.0% |
| **MAS Nominal** | **Coordinated PPO (2-B)** | 100.0% | 6.90 ± 0.00 | 56.0 | 26.0 ± 0.00 | 100.0% |
| **MAS Nominal** | **MAPPO v3 (Zero-Shot Coord.)** | 100.0% | 6.90 ± 0.00 | 136.0 | **23.0 ± 0.00** | 100.0% |
| **MAS Disrupted** | **Bipartite Matching (2-A)** | 100.0% | **6.41 ± 0.52** | **61.0** | 26.8 ± 5.98 | 100.0% |
| **MAS Disrupted** | **Greedy Best-Fit** | 100.0% | 8.35 ± 0.48 | 67.4 | 25.5 ± 5.60 | 100.0% |
| **MAS Disrupted** | **FCFS / Priority-First** | 100.0% | 8.41 ± 0.56 | 62.8 | 25.7 ± 5.56 | 100.0% |
| **MAS Disrupted** | **MAPPO v3 (Zero-Shot Coord.)** | 100.0% | 8.47 ± 0.71 | 172.4 | 22.4 ± 4.50 | 100.0% |
| **MAS Disrupted** | **Coordinated PPO (2-B)** | 100.0% | 8.54 ± 0.68 | 73.4 | **22.0 ± 2.79** | 100.0% |

---

## 6. Visualizations
All 10 plots are saved in [experiments/reports/plots/](file:///e:/Documents/station_master_marl/experiments/reports/plots/):
1. `01_algorithm_performance_comparison.png`
2. `02_service_completion_by_scenario.png`
3. `03_waiting_time_by_scenario.png`
4. `04_conflict_comparison.png`
5. `05_invalid_action_comparison.png`
6. `06_platform_utilization_comparison.png`
7. `07_training_reward_curves.png`
8. `08_training_convergence_curves.png`
9. `09_mappo_ablation_comparison.png`
10. `10_extreme_stress_comparison.png`
