# Railway Terminal MARL — Autonomous Dispatch & Control Room

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![PettingZoo MARL](https://img.shields.io/badge/marl-PettingZoo%20ParallelEnv-green.svg)](https://pettingzoo.farama.org/)
[![Stable-Baselines3](https://img.shields.io/badge/rl-PPO%20%7C%20MAPPO%20%7C%20IPPO-orange.svg)](https://stable-baselines3.readthedocs.io/)
[![FastAPI & WebSockets](https://img.shields.io/badge/backend-FastAPI%20%7C%20WebSockets-teal.svg)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An end-to-end multi-agent reinforcement learning (MARL) platform allocation, interlocking routing, and live operations framework for complex railway termini, modeled on **Puratchi Thalaivar Dr. M.G. Ramachandran Central Railway Station (MGR Chennai Central / MAS)**.

The project pairs **action-masked MAPPO (`MAPPO v3`)**, **Concurrent Masked IPPO**, **Centralized PPO**, and **Maximum-Weight Bipartite Matching (Kuhn–Munkres)** with a live **FastAPI WebSocket control room**, **Indian Railways NTES delay telemetry**, an automated **Station Master Operating Rules (G&SR) audit engine**, and a reproducible multi-seed research evaluation suite.

---

## Table of Contents

- [1. System Overview](#1-system-overview)
- [2. Key Capabilities & Features](#2-key-capabilities--features)
- [3. Station Architecture: MGR Chennai Central (MAS)](#3-station-architecture-mgr-chennai-central-mas)
- [4. MARL & Optimization Formulation](#4-marl--optimization-formulation)
- [5. Indian Railways Operating Rules & Telemetry](#5-indian-railways-operating-rules--telemetry)
- [6. Experimental Results (30-Seed Synthetic & 10-Seed Real MAS)](#6-experimental-results-30-seed-synthetic--10-seed-real-mas)
- [7. Web Surfaces & Interactive Control Room](#7-web-surfaces--interactive-control-room)
- [8. Project Structure](#8-project-structure)
- [9. Quickstart & Execution Guide](#9-quickstart--execution-guide)
- [10. Research Reports & Reproducibility](#10-research-reports--reproducibility)

---

## 1. System Overview

```
                      +---------------------------------------+
                      | Real Timetable / Live NTES Telemetry  |
                      |  (RapidAPI IRCTC + data/*.xlsx)       |
                      +-------------------+-------------------+
                                          |
                                          v
+---------------------------------------------------------------------------------+
|                    RailwayTerminusEnv (PettingZoo ParallelEnv)                  |
|                                                                                 |
|   Platforms 1-12 (Main) + 13-17 (Suburban) = Platform Agents + Action Masking   |
|                                                                                 |
|   +-----------------------+  +-----------------------+  +-------------------+   |
|   | Throat Interlocking   |  | Station Master Rules  |  | Basin Bridge Yard |   |
|   | & Turnaround Buffers  |  | Engine (G&SR Audit)   |  | Pit Line Shunting |   |
|   +-----------------------+  +-----------------------+  +-------------------+   |
+-------------------------^---------------------------------------------+---------+
                          | Observations + Valid-Action Masks   Actions |
                          |                                             |
+-------------------------+---------------------------------------------v---------+
|                    Dispatch & Coordination Intelligence Layer                   |
|                                                                                 |
|   +-------------------------------+   +-------------------------------------+   |
|   | MAPPO v3 / Concurrent IPPO /  |   | Maximum-Weight Bipartite Matching   |   |
|   | Centralized PPO (PyTorch/SB3) |   | (Kuhn-Munkres Conflict Resolution)  |   |
|   +-------------------------------+   +-------------------------------------+   |
+-----------------------------------------------------------------------+---------+
                                                                        |
                                         WebSocket State Stream (300ms) |
                                                                        v
+---------------------------------------------------------------------------------+
|                 Live Web Control Room (FastAPI @ http://localhost:8000)          |
|                                                                                 |
|   [/station] Station Bay Board  |  [/signals] Interlocking Schematic View       |
|   [/dashboard] Live Operations  |  [/benchmark] Comparative Algorithm Analytics |
+---------------------------------------------------------------------------------+
```

---

## 2. Key Capabilities & Features

1. **Platform-as-Agent MARL with Valid-Action Masking**:
   Fixed-size PettingZoo `ParallelEnv` where each platform is an agent. `valid_action_mask()` enforces physical length compatibility, OHE electrification, main/suburban section segregation, turnaround readiness (`platform_ready_at`), platform closures, and approach-group headway locks.
2. **Multiple RL & OR Paradigms**:
   - **MAPPO (`mappo.py`, `mappo_improved.py`)**: Decentralized parameter-shared actor (with normalized platform ID) + centralized global-state critic, `shaped_v2` reward, and best-validation checkpointing (`MAPPO v3`).
   - **Concurrent Masked IPPO (`independent_concurrent.py`)**: Fixes single-agent training vacuum by training all platform actors concurrently with action masking.
   - **Centralized PPO (`train.py`)**: Joint-observation `MultiDiscrete` Stable-Baselines3 PPO baseline.
   - **OR & Graph Baselines (`bipartite_matcher.py`, `allocation.py`, `policies.py`)**: FCFS, Priority-First, Greedy Best-Fit, Shortest-Dwell, Kuhn–Munkres Maximum-Weight Bipartite Matching, Lookahead Matching, and MILP Assignment (`scipy.optimize.milp`).
3. **Real-World MAS Timetable & Disrupted Stress Scenarios**:
   Ingests 288 real trains from [`mgr_train_timetable.xlsx`](file:///e:/Documents/station_master_marl/railway_terminal_marl/data/mgr_train_timetable.xlsx) (`mgr_chennai_central_real` and `mgr_chennai_central_disrupted`), alongside 6 synthetic traffic stress profiles (`low_traffic` through `extreme_stress`).
4. **Live NTES Telemetry & G&SR Rules Audit**:
   [`LiveNTESAdapter`](file:///e:/Documents/station_master_marl/railway_terminal_marl/env/live_ntes_adapter.py) queries RapidAPI IRCTC live running status (15-min TTL cache) with empirical fallback from [`train_delays.xlsx`](file:///e:/Documents/station_master_marl/railway_terminal_marl/data/train_delays.xlsx). [`StationRuleEngine`](file:///e:/Documents/station_master_marl/railway_terminal_marl/env/rule_engine.py) audits every allocation against Indian Railways G&SR rules.
5. **Interactive Operator Control Room**:
   Live FastAPI + WebSocket UI supporting emergency OHE maintenance blocks, VIP train injection, and simulation speed control.

---

## 3. Station Architecture: MGR Chennai Central (MAS)

| Section | Platforms | Length Capacity | Electrified | Primary Traffic | Interlocking Corridor |
|---|---|---|---|---|---|
| **Main Terminal** | 1 | Long (24+ Coaches) | Yes | Long-distance Express / Mail | North Throat (PF 1–6) |
| **Main Terminal** | **2A** (Bay) | Short (8–12 Coaches) | Yes | Premium short-rake (Shatabdi / Vande Bharat) | North Throat (PF 1–6) |
| **Main Terminal** | 3 – 6 | Long (24+ Coaches) | Yes | Long-distance Express / Mail | North Throat (PF 1–6) |
| **Main Terminal** | 7 – 12 | Long (24+ Coaches) | Yes | Long-distance Express / Mail | South Throat (PF 7–12) |
| **Suburban Terminal** | 13 – 17 | Medium (12 Coaches) | Yes | Moore Market Complex (MMC) Suburban EMU | Suburban Throat (PF 13–17) |

---

## 4. MARL & Optimization Formulation

- **Observation Space ($d = 5 + 6Q + 2$):** Platform state (3 length-class one-hot, platform category/electrification, busy fraction), $Q$ visible queue slots (wait time, length one-hot, electrification required, train category/priority), and global state (normalized time, queue saturation). MAPPO appends a normalized platform ID ($+1$).
- **Action Space:** Each platform chooses $a_i \in \{0, \dots, Q\}$ (claim queue slot $a_i$, or $Q$ for wait/no-op).
- **Reward Modes (`terminal_env.py`):**
  - `baseline`: $b \cdot m - 0.05\,w - 0.02\,n$ (with $-0.5 / -1.0 / -0.3$ penalties).
  - `shaped_v2`: $r_{\text{serve}} + b \cdot m - \min(0.8,\, 0.03\,w)$ with normalized queue pressure $-0.05\,(n/Q_{\max})$ and team penalties for queue diversions ($-2.0/N$) and horizon strandings ($-2.5/N$), ensuring serving delayed trains remains strictly positive.
- **Conflict Resolution:** Supports `lowest_id`, `random`, `coordinated` (bipartite resolution of agent proposals), and `matching` (global Kuhn–Munkres assignment).

---

## 5. Indian Railways Operating Rules & Telemetry

[`StationRuleEngine`](file:///e:/Documents/station_master_marl/railway_terminal_marl/env/rule_engine.py) audits allocations tick-by-tick for Line Clear & Bell Authorization (**Point 1**), Platform Berthing & Fouling Clearance (**Point 2**), Crossing Procedures (**Point 3**), and Single-Line Passenger Priority (**S.R. 5.01(v)**).

To enable live RapidAPI NTES delay queries, add your key to `.env` (kept untracked via `.gitignore`):
```env
RAPIDAPI_KEY=your_rapidapi_irctc_key_here
```
Without an API key, `LiveNTESAdapter` falls back automatically to historical delay distributions in `railway_terminal_marl/data/`.

---

## 6. Experimental Results (30-Seed Synthetic & 10-Seed Real MAS)

### 6.1 Multi-Seed Synthetic Suite (`30` Held-Out Seeds × `6` Traffic Profiles = `180` Blocks)
Full tables, ablations, and statistical tests are in [`performance_report.md`](file:///e:/Documents/station_master_marl/experiments/reports/performance_report.md):

| Algorithm (Coordination) | Service % | Avg Wait (ticks) | Invalid Actions | Conflicts |
|---|---:|---:|---:|---:|
| **MAPPO v3** (`coordinated`) | **75.36%** | **13.71** | **0.0** | **0.00** |
| **MAPPO v3** (`lowest_id`) | **75.36%** | 13.87 | **0.0** | 32.04 |
| **MAPPO Original** (`lowest_id`) | 75.31% | 19.49 | 0.0 | 24.86 |
| **Concurrent IPPO** (`lowest_id`) | 74.33% | 21.72 | **0.0** | 21.48 |
| **Matching** (`matching`) | 75.98% | 18.72 | 0.0 | 0.00 |
| **Best-Fit** (`lowest_id`) | **76.13%** | 19.13 | 0.0 | 0.00 |
| **FCFS** (`lowest_id`) | 76.00% | 19.32 | 0.0 | 0.00 |
| **Priority-First** (`lowest_id`) | 75.96% | 19.39 | 0.0 | 0.00 |

- `MAPPO v3 (coordinated)` reduces average wait by **-29.6%** vs. `MAPPO Original` ($p = 4.51 \times 10^{-20}$) and **-26.7%** vs. `Matching` ($p = 9.54 \times 10^{-15}$) with zero conflicts and zero seed collapses across all 5 training seeds (`74.80%–75.93%`).

### 6.2 Real MGR Chennai Central Benchmark (`10` Seeds × `288` Real Trains)
From [`mas_multiseed_summary.csv`](file:///e:/Documents/station_master_marl/experiments/evaluation/mas_multiseed_summary.csv):

| Scenario | Method | Served | Avg Wait (min) | Max Wait (min) | Throat Conflicts | Rule Comp. |
|---|---|---:|---:|---:|---:|---:|
| **MAS Nominal** | **Bipartite Matching (2-A)** | 100.0% | **4.80 ± 0.00** | **52.0** | 27.0 ± 0.00 | 100.0% |
| **MAS Nominal** | **Greedy Best-Fit** | 100.0% | 6.80 ± 0.00 | 54.0 | 24.0 ± 0.00 | 100.0% |
| **MAS Nominal** | **Coordinated PPO (2-B)** | 100.0% | 6.90 ± 0.00 | 56.0 | 26.0 ± 0.00 | 100.0% |
| **MAS Nominal** | **MAPPO v3 (Zero-Shot Coord.)** | 100.0% | 6.90 ± 0.00 | 136.0 | **23.0 ± 0.00** | 100.0% |
| **MAS Disrupted** | **Bipartite Matching (2-A)** | 100.0% | **6.41 ± 0.52** | **61.0** | 26.8 ± 5.98 | 100.0% |
| **MAS Disrupted** | **Greedy Best-Fit** | 100.0% | 8.35 ± 0.48 | 67.4 | 25.5 ± 5.60 | 100.0% |
| **MAS Disrupted** | **MAPPO v3 (Zero-Shot Coord.)** | 100.0% | 8.47 ± 0.71 | 172.4 | 22.4 ± 4.50 | 100.0% |
| **MAS Disrupted** | **Coordinated PPO (2-B)** | 100.0% | 8.54 ± 0.68 | 73.4 | **22.0 ± 2.79** | 100.0% |

---

## 7. Web Surfaces & Interactive Control Room

When running `python main.py --serve`, FastAPI serves:
- **`/`** — Control Room Hub
- **`/station`** — Live Station Bay Board (PF 1–17, dwell bars, queue, yard, OHE maintenance & VIP train controls)
- **`/signals`** — Live Interlocking & Throat Corridor Schematic
- **`/dashboard`** — Operations KPIs & G&SR Compliance Gauge
- **`/benchmark`** — Comparative Algorithm Benchmark Visualizer
- **`/research`** — Research Framing, Hypotheses & Safeguards
- **`/api/state`** — Live JSON State Snapshot

---

## 8. Project Structure

```
station_master_marl/
├── main.py                                   # Root CLI entry point
├── Procfile                                  # Deployment worker config
├── pyproject.toml / uv.lock / requirements.txt
├── README.md
├── docs/                                     # Project review presentation
├── railway_terminal_marl/                    # Core MARL package
│   ├── main.py                               # Unified CLI (--serve, --benchmark, train)
│   ├── env/                                  # terminal_env, config, bipartite_matcher, allocation, rule_engine, live_ntes_adapter
│   ├── training/                             # train, mappo, mappo_improved, independent, independent_concurrent, benchmark, evaluation, experiments
│   ├── server/                               # FastAPI app & LiveRunner
│   ├── viz/                                  # Live & static HTML control room views
│   ├── data/                                 # MAS timetable & empirical delay datasets (.xlsx)
│   ├── logs/                                 # Saved PPO checkpoint, events, benchmark_results.json
│   └── tests/                                # Unit tests (test_environment.py)
└── experiments/                              # Reproducible research outputs
    ├── ppo_multiseed/                        # Historical 15-seed baseline experiment
    ├── mappo_improved/ & mappo_v3/           # Improved & mixed-profile MAPPO checkpoints
    ├── independent_ppo/                      # Concurrent masked IPPO checkpoints
    ├── ablation/                             # Controlled ablation study outputs
    ├── evaluation/                           # 30-seed & 10-seed MAS evaluation scripts & CSVs
    └── reports/                              # Audit, RCA, reward design, performance report & 10 PNG plots
```

---

## 9. Quickstart & Execution Guide

### Installation
```powershell
git clone https://github.com/naijilnj/marl-railway-terminal-management.git
cd station_master_marl
python -m venv .venv
.venv\Scripts\activate      # On Linux/macOS: source .venv/bin/activate
pip install -e .
```

### Run Unit Tests
```powershell
python -m unittest discover -s railway_terminal_marl/tests -v
```

### Start Live Control Room
```powershell
python main.py --serve --scenario mgr_chennai_central_real --port 8000
```

### Run MAS Benchmark (Nominal or Disrupted)
```powershell
python main.py --benchmark --scenario mgr_chennai_central_real --seed 42
python main.py --benchmark --scenario mgr_chennai_central_disrupted --seed 42
```

---

## 10. Research Reports & Reproducibility

- [`RESEARCH.md`](file:///e:/Documents/station_master_marl/RESEARCH.md) — Research hypotheses (`H1`–`H4`), methodology, data boundaries & safeguards
- [`researchpaper.tex`](file:///e:/Documents/station_master_marl/researchpaper.tex) — IEEEtran LaTeX manuscript source
- [`experimental_audit.md`](file:///e:/Documents/station_master_marl/experiments/reports/experimental_audit.md) — Phase 1 dataset validation & paired statistical tests
- [`ppo_root_cause_analysis.md`](file:///e:/Documents/station_master_marl/experiments/reports/ppo_root_cause_analysis.md) — Diagnosis of Centralized PPO, IPPO, and MAPPO failure modes
- [`reward_function_design.md`](file:///e:/Documents/station_master_marl/experiments/reports/reward_function_design.md) — `shaped_v2` multi-objective reward specification
- [`experiment_plan.md`](file:///e:/Documents/station_master_marl/experiments/reports/experiment_plan.md) — Controlled 30-seed & ablation protocol
- [`performance_report.md`](file:///e:/Documents/station_master_marl/experiments/reports/performance_report.md) — Full 30-seed, ablation, `MAPPO v3`, and 10-seed MAS results
- [`plots/`](file:///e:/Documents/station_master_marl/experiments/reports/plots/) — 10 publication-quality PNG figures

---

## License

This project is licensed under the MIT License — see the LICENSE file for details.
