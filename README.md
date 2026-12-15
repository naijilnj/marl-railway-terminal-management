# Railway Terminal MARL — Autonomous Dispatch & Control Room

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![PettingZoo MARL](https://img.shields.io/badge/marl-PettingZoo%20ParallelEnv-green.svg)](https://pettingzoo.farama.org/)
[![Stable-Baselines3](https://img.shields.io/badge/rl-PPO%20MlpPolicy-orange.svg)](https://stable-baselines3.readthedocs.io/)
[![FastAPI & WebSockets](https://img.shields.io/badge/backend-FastAPI%20%7C%20WebSockets-teal.svg)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An end-to-end multi-agent reinforcement learning (MARL) platform allocation, interlocking routing, and live operations system designed for complex railway termini. Modeled around the full physical layout and timetable of **Puratchi Thalaivar Dr. M.G. Ramachandran Central Railway Station (MGR Chennai Central / MAS)**.

The project pairs a trained **PPO policy** and **Maximum-Weight Bipartite Matcher** with a live **FastAPI WebSocket telemetry server**, NTES-style telemetry ingestion, a simplified research **G&SR audit engine**, and an interactive operator control room. Live delays and rule predicates are research inputs and are not safety-certified.

---

## Table of Contents

- [Research Statement](RESEARCH.md)
- [1. System Overview](#1-system-overview)
- [2. Key Capabilities & Features](#2-key-capabilities--features)
- [3. Station Architecture: MGR Chennai Central (MAS)](#3-station-architecture-mgr-chennai-central-mas)
- [4. MARL & Optimization Formulation](#4-marl--optimization-formulation)
  - [4.1 Platform-as-Agent Design](#41-platform-as-agent-design)
  - [4.2 Observation Space](#42-observation-space)
  - [4.3 Action Space & Conflict Resolution](#43-action-space--conflict-resolution)
  - [4.4 Reward Function](#44-reward-function)
  - [4.5 Multi-Agent Coordination & Bipartite Matching](#45-multi-agent-coordination--bipartite-matching)
- [5. Indian Railways Operating Rules Engine](#5-indian-railways-operating-rules-engine)
- [6. Live NTES Telemetry & Delay Ingestion](#6-live-ntes-telemetry--delay-ingestion)
- [7. Benchmark Suite (OR Heuristics vs. MARL)](#7-benchmark-suite-or-heuristics-vs-marl)
- [8. Web Surfaces & Interactive Control Room](#8-web-surfaces--interactive-control-room)
- [9. Project Structure & File Map](#9-project-structure--file-map)
- [10. Quickstart & Execution Guide](#10-quickstart--execution-guide)
  - [10.1 Installation](#101-installation)
  - [10.2 Live Server & Control Room](#102-live-server--control-room)
  - [10.3 Model Training](#103-model-training)
  - [10.4 Benchmark Execution](#104-benchmark-execution)
- [11. Deployment (Railway & Docker)](#11-deployment-railway--docker)

---

## 1. System Overview

Platform allocation at high-density terminus stations is a combinatorial scheduling problem under uncertainty:
- Trains arrive with dynamic delays and strict physical constraints (train length vs. platform berthing length, overhead electrification / OHE requirement, suburban vs. main-line segregation).
- Approaching trains share bottleneck approach throat corridors leading to route interlocking contentions.
- Station operations must strictly adhere to Indian Railways General Rules & Subsidiary Rules (G&SR) and Station Working Rules (SWR).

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
|   Platforms 1-12 (Main) + 13-17 (Suburban) = Decentralized Platform Agents      |
|                                                                                 |
|   +-----------------------+  +-----------------------+  +-------------------+   |
|   | Throat Interlocking   |  | Station Master Rules  |  | Basin Bridge Yard |   |
|   | (North/South/Suburban)|  | Engine (G&SR Audit)   |  | Pit Line Shunting |   |
|   +-----------------------+  +-----------------------+  +-------------------+   |
+-------------------------^---------------------------------------------+---------+
                          | Observations                        Actions |
                          |                                             |
+-------------------------+---------------------------------------------v---------+
|                    Dispatch & Coordination Intelligence Layer                   |
|                                                                                 |
|   +------------------------------------+   +--------------------------------+   |
|   |  Decentralized PPO Policy (SB3)    |   | Maximum-Weight Bipartite Match |   |
|   |  Tied-weight multiagent inference  |   | Hungarian Assignment Layer     |   |
|   +------------------------------------+   +--------------------------------+   |
+-----------------------------------------------------------------------+---------+
                                                                        |
                                         WebSocket State Stream (300ms) |
                                                                        v
+---------------------------------------------------------------------------------+
|                 Live Web Control Room (FastAPI @ http://localhost:8000)          |
|                                                                                 |
|   [/station] Station Bay Board  |  [/signals] Interlocking Schematic View       |
|   [/dashboard] Live Operations  |  [/benchmark] Comparative Algorithm Analytics |
|                                                                                 |
|   Operator Injections: Emergency OHE Blocks | VIP Trains | Simulation Speed     |
+---------------------------------------------------------------------------------+
```

---

## 2. Key Capabilities & Features

1. **Decentralized Multi-Agent Reinforcement Learning**:
   Platforms act as independent agents observing terminal state and making discrete train claim bids. Coordinated via tied-weight PPO policy parameters and a centralized conflict resolution layer.
2. **Real-World Timetable Grounding (`mgr_chennai_central_real`)**:
   Direct ingestion of actual MGR Chennai Central timetables from [`data/mgr_train_timetable.xlsx`](file:///e:/Documents/station_master_marl/railway_terminal_marl/data/mgr_train_timetable.xlsx). Ingests originating mail/express rakes (60–90 min boarding preparation), terminating rakes (35–50 min turnaround clearance), premium expresses, and frequent Moore Market Complex suburban EMU schedules.
3. **Live NTES / Indian Railways Telemetry**:
   Real-time train status queries to RapidAPI IRCTC live running status (`/api/trains/v1/train/status`) with in-memory 15-minute TTL caching. Seamless offline fallback using empirical distributions from [`data/train_delays.xlsx`](file:///e:/Documents/station_master_marl/railway_terminal_marl/data/train_delays.xlsx).
4. **Safety & Regulatory Compliance Audit**:
   Built-in [`StationRuleEngine`](file:///e:/Documents/station_master_marl/railway_terminal_marl/env/rule_engine.py) codifying Indian Railways General Rules & Subsidiary Rules (G&SR) for Line Clear, berthing adequacy, fouling clearance, passenger announcements, and crossing restrictions.
5. **Throat Corridor Interlocking & Depot Shunting**:
   Models approach interlocking bottlenecks across three physical throats (North, South, and Suburban). Simulates rake shunting to Basin Bridge Yard and pit lines for primary maintenance and cleaning.
6. **Maximum-Weight Bipartite Graph Matching**:
   Polynomial-time optimal bipartite matching using Kuhn-Munkres (`scipy.optimize.linear_sum_assignment`), weighting priority, wait urgency, length fit snugness, and throat contention.
7. **Comprehensive OR vs. MARL Benchmark Suite**:
   Evaluates 5 dispatch strategies (FCFS, Priority Hierarchy, Greedy Best-Fit, Bipartite Graph Matching, Coordinated MARL) on identical timetable seeds.
8. **Interactive Human-in-the-Loop Control Room**:
   Operators can inject emergency OHE maintenance blocks, inject high-priority VIP specials (e.g. Vande Bharat), throttle simulation speed, and trigger telemetry refreshes.

---

## 3. Station Architecture: MGR Chennai Central (MAS)

The simulation accurately models the physical platform layout, rake capacities, and throat geography of Chennai Central:

| Section | Platforms | Length Capacity | Electrified | Primary Traffic | Interlocking Corridor |
|---|---|---|---|---|---|
| **Main Terminal** | 1 | Long (24+ Coaches) | Yes | Long-distance Express / Mail | North Throat (PF 1–6) |
| **Main Terminal** | **2A** (Bay) | Short (8–12 Coaches) | Yes | Premium short-rake (Shatabdi / Vande Bharat) | North Throat (PF 1–6) |
| **Main Terminal** | 3 – 6 | Long (24+ Coaches) | Yes | Long-distance Express / Mail | North Throat (PF 1–6) |
| **Main Terminal** | 7 – 12 | Long (24+ Coaches) | Yes | Long-distance Express / Mail | South Throat (PF 7–12) |
| **Suburban Terminal** | 13 – 17 | Medium (12 Coaches) | Yes | Moore Market Complex (MMC) Suburban EMU | Suburban Throat (PF 13–17) |

> [!NOTE]
> Platform **2A** is modeled as a dedicated short bay platform, mirroring real-life MAS operations where short premium rakes do not occupy scarce 24-coach berths.

---

## 4. MARL & Optimization Formulation

### 4.1 Platform-as-Agent Design
Instead of assigning a dynamic agent to every transient train, **platforms are the permanent agents** ($N = 17$). This formulation:
- Maintains a fixed observation and action space dimensionality throughout the episode.
- Enables efficient parameter sharing with a single policy network ($\text{MlpPolicy}$) evaluated across all active agents.
- Removes external C++ build dependencies on Windows by using [`multiagent_adapter.py`](file:///e:/Documents/station_master_marl/railway_terminal_marl/env/multiagent_adapter.py) to wrap PettingZoo's `ParallelEnv`.

### 4.2 Observation Space
For each platform agent, the observation vector $d$ comprises:
1. **Platform State (5 dims)**:
   - Length class one-hot: $[\text{short}, \text{medium}, \text{long}]$ (3)
   - Overhead Electrification (OHE) flag: $[0 \text{ or } 1]$ (1)
   - Remaining occupancy fraction: $\min(1.0, \Delta t_{\text{busy}} / 15.0)$ (1)
2. **Queue State ($6 \times Q$ dims)**:
   For each of the $Q = \text{max\_queue}$ visible slots:
   - Normalized wait time: $\min(1.0, t_{\text{wait}} / 20.0)$ (1)
   - Train length class one-hot: (3)
   - Electrification requirement flag: (1)
   - Priority index ($0 = \text{Premium/Express}, 1 = \text{Local/Suburban}$): (1)
3. **Global State (2 dims)**:
   - Normalized simulation progress: $t / \text{horizon}$ (1)
   - Queue saturation: $|\text{queue}| / Q$ (1)

Total observation dimension per agent:
$$d = 5 + 6Q + 2$$
When concatenated across all $N$ platforms for centralized policy training, total dimension $D = N \times d$.

### 4.3 Action Space & Conflict Resolution
Each free platform chooses an action:
$$a \in \{0, 1, \dots, Q\}$$
- $a \in [0, Q-1]$: Claim queue slot $a$.
- $a = Q$: Explicit **wait / no-op**.

**Per-step resolution logic in [`terminal_env.py`](file:///e:/Documents/station_master_marl/railway_terminal_marl/env/terminal_env.py):**
1. **Empty Slot Penalty**: Attempting to claim an empty queue slot incurs a $-0.5$ penalty.
2. **Compatibility Validation**: Verified against physical constraints:
   - Platform length class $\ge$ train length class ($\text{short} < \text{medium} < \text{long}$).
   - Platform electrification $\ge$ train electrification requirement.
   - Section segregation (Suburban EMU rakes restricted to Platforms 13–17; Express rakes restricted to Platforms 1–12).
   - Incompatible claims incur a $-1.0$ penalty and are rejected.
3. **Contention Ties**: If multiple compatible platforms bid for the same train, lowest platform ID wins; losing claimants receive a $-0.3$ conflict penalty.

### 4.4 Reward Function

$$
R_i =
\begin{cases}
-0.5 & \text{Empty-slot claim} \\
-1.0 & \text{Incompatible platform-train allocation} \\
-0.3 & \text{Contention tie loser} \\
b \cdot m - 0.05\,w - 0.02\,n & \text{Successful allocation}
\end{cases}
$$

Where:
- $b$: Priority weighting ($b = 1.5$ for Priority 0 Premium/Express; $b = 1.0$ for Priority 1 Suburban).
- $m$: Length-fit factor: $m = 1.0 - 0.2(\ell_{\text{platform}} - \ell_{\text{train}})$, incentivizing snug berthing over wasting 24-coach berths on short rakes.
- $w$: Individual train waiting time in ticks.
- $n$: Shared team term representing current total queue size across the terminal.

### 4.5 Multi-Agent Coordination & Bipartite Matching
To eliminate multi-agent bidding conflicts, [`bipartite_matcher.py`](file:///e:/Documents/station_master_marl/railway_terminal_marl/env/bipartite_matcher.py) models allocation as a **Maximum Weight Bipartite Matching** problem:
- Node set $U$: Free platforms.
- Node set $V$: Waiting train queue.
- Edge weights:
  $$W(u, v) = W_{\text{prio}}(v) + 0.8\,t_{\text{wait}}(v) + W_{\text{fit}}(u, v) - 2.0 \cdot \mathbb{I}(\text{throat locked})$$
- Solved in $\mathcal{O}(V^3)$ using Kuhn-Munkres (`scipy.optimize.linear_sum_assignment`).
- Integrates with the MARL policy via `coordinate_marl_actions` to resolve joint proposals into a conflict-free global assignment.

---

## 5. Indian Railways Operating Rules Engine

> [!CAUTION]
> The implemented rule predicates are a **simplified research proxy**, not an
> authoritative G&SR/SWR implementation or a safety-certified interlocking
> system. The repository's compliance percentage measures scenario predicates
> only. It must not be presented as operational regulatory compliance.

Station allocations and berthing movements are audited tick-by-tick against codified Indian Railways **General Rules & Subsidiary Rules (G&SR)** via [`StationRuleEngine`](file:///e:/Documents/station_master_marl/railway_terminal_marl/env/rule_engine.py):

| Rule Code | Rule Description | Compliance Criteria | Penalty on Violation |
|---|---|---|---|
| **Point 1** | Line Clear & Bell Authorization | Bell rung & prescribed beats exchanged; passenger announcement broadcast; unauthorized access locked. | $-10$ to $-20$ |
| **Point 2** | Platform Berthing & Fouling Clearance | Stopping passenger train berthed on platform line; fouling points cleared; rake within platform length limits. | $-15$ |
| **Point 3** | Crossing Procedures & Speed Limits | First arriving train berthed on platform line; crossing speed $\le 15\text{ km/h}$; backing maneuvers guided by hand signals. | $-20$ |
| **S.R. 5.01(v)** | Single Line Station Passenger Crossing | High-level passenger platform priority; loop line availability clearance. | $-10$ to $-25$ |

The environment tracks `rule_compliance_rate` (%) continuously, streaming live compliance telemetry directly to the operations dashboard.

---

## 6. Live NTES Telemetry & Delay Ingestion

> [!CAUTION]
> RapidAPI and historical Excel data are research telemetry sources, not
> independently validated operational feeds. The adapter reports live,
> historical, and fallback provenance through `/api/telemetry/status`.
> Failed or missing live lookups must not be interpreted as confirmed on-time
> or low-delay arrivals.

Real-world operations deviate from static timetables due to en-route delays. The [`LiveNTESAdapter`](file:///e:/Documents/station_master_marl/railway_terminal_marl/env/live_ntes_adapter.py) bridges this gap:

```
[ RapidAPI IRCTC Endpoint ] <--- (Every 15 min / on-demand)
            |
            v
[ In-Memory Cache (TTL) ]   <--- Fallback: [ train_delays.xlsx / delays_daterange.xlsx ]
            |
            +--> Dynamic delay offset applied to train queue arrivals
            +--> Live train badges: e.g. "12621 Tamil Nadu Exp (+45m delay)"
            +--> Dynamic rescheduling triggers in LiveRunner
```

To enable live RapidAPI queries, add your key to `.env`:
```env
RAPIDAPI_KEY=your_rapidapi_irctc_key_here
```
If no key is present or the rate limit is exceeded, the adapter automatically switches to empirical delay distribution profiles from the historical data files.

---

## 7. Benchmark Suite (OR Heuristics vs. MARL)

### Reproducible research evaluation

The multiseed runner produces convergence curves, uncertainty summaries,
statistical tests, and coordination ablations with each experiment:

```bash
python -m railway_terminal_marl.training.experiments \
  --scenario moderate_traffic \
  --test-episodes 10 \
  --validation-episodes 10 \
  --timesteps 50000 \
  --include-other-architectures
```

Outputs include:

- `convergence_summary.csv`: reward and waiting-time convergence by training seed.
- `statistical_tests.csv`: paired candidate-versus-matching comparisons using
  Wilcoxon signed-rank tests with paired-t fallback, Holm correction, and
  Cohen's dz effect sizes.
- `ablation_summary.csv`: centralized-PPO coordination ablations and matching
  baselines with bootstrap 95% confidence intervals.
- `regret_summary.csv`: candidate waiting-time regret relative to matching.
- `uncertainty_wait.png`, `uncertainty_completion.png`,
  `uncertainty_infeasible.png`, `uncertainty_fairness.png`, and
  `uncertainty_delay.png`: bootstrap uncertainty plots for held-out test runs.
- `external_validation.json/csv`: bundled MAS timetable/delay file integrity and
  parseability checks. This is format/source validation, not operational
  environment validation.
- `algorithm_summary.csv`: FCFS, priority-first, best-fit, shortest-dwell,
  matching, centralized PPO, independent PPO, and MAPPO summaries.

All paired comparisons use the same held-out profile and evaluation seed.
Reported differences are not standalone claims of superiority; results should
be interpreted with the confidence interval, effect size, and corrected
p-value together.

The default protocol uses 40 training seeds, 10 validation seeds, and 10 test
seeds with disjoint ranges. Its ablations cover action masking, matching
coordination, disruption handling, full/reduced/platform-only observations,
and throughput versus waiting-time reward components. Strong optimization
baselines include maximum-weight matching, a lookahead matching controller,
and a MILP-style exact assignment baseline.

### Reproducibility manifest

Every multiseed run writes `reproducibility.json` with:

- Git revision and dirty-worktree state
- Exact installed Python/package versions
- Requested device, CUDA/Python platform, CPU count, processor, and architecture
- Training and test seeds
- Centralized-PPO, independent-PPO, and MAPPO budgets
- Held-out profile/evaluation-seed separation
- Coordination methods and deterministic evaluation policy
- Baselines and explicit research-only limitations

Each seed folder also records `config.json`, `scenario.json`, `metadata.json`,
training JSONL, evaluation JSON/JSONL, and the model checkpoint. Runtime
durations are recorded per seed. Install from the committed `uv.lock`/project
metadata and preserve both the Git revision and generated manifest when citing
the experiment.

The benchmark engine ([`training/benchmark.py`](file:///e:/Documents/station_master_marl/railway_terminal_marl/training/benchmark.py)) runs 5 dispatch methods against the full real-world MGR Chennai Central scenario (288 trains across a full 24-hour equivalent horizon):

```bash
python main.py --benchmark --scenario mgr_chennai_central_real
```

### Empirical Results (Seed 42)

| Algorithm | Trains Served | Service Ratio | Avg Wait (Ticks) | Avg Wait (Mins) | Max Wait (Mins) | Throat Conflicts | Rule Compliance | Platform Utilization |
|---|---|---|---|---|---|---|---|---|
| **FCFS (First-Come First-Served)** | 288 / 288 | 100.0% | 1.03 | 2.1 m | 42.0 m | 27 | 50.0% | 46.8% |
| **Priority Dispatcher (IR Hierarchy)** | 288 / 288 | 100.0% | 1.03 | 2.1 m | 42.0 m | 27 | 50.0% | 46.8% |
| **Greedy Best-Fit Matcher** | 288 / 288 | 100.0% | 1.02 | 2.0 m | 42.0 m | 27 | 50.0% | 46.8% |
| **Bipartite Graph Matching (2-A)** | **288 / 288** | **100.0%** | **0.95** | **1.9 m** | **34.0 m** | 28 | 50.0% | 46.8% |
| **Coordinated MARL Policy (2-B)** | 288 / 288 | 100.0% | 1.01 | 2.0 m | 42.0 m | 29 | 50.0% | 46.8% |

> [!TIP]
> **Key Finding:** Bipartite Graph Matching achieves the lowest average waiting time (1.9 minutes) and reduces the worst-case maximum waiting time from 42 minutes to 34 minutes by globally optimizing train-to-platform fit and wait urgency.

---

## 8. Web Surfaces & Interactive Control Room

When launching `python main.py --serve`, FastAPI serves four dedicated control interfaces backed by live WebSocket telemetry:

| Endpoint | Interface | Capabilities & Views |
|---|---|---|
| **`/station`** | **Live Station Board** | Real-time platform bay visualizer (PF 1–17); dwell countdown progress bars; waiting train queue; Basin Bridge yard status; **Operator controls**: emergency OHE maintenance block toggles, VIP train injection, simulation speed control. |
| **`/signals`** | **Live Signaling Schematic** | Interlocking route schematic fanning into buffer stops; North/South/Suburban approach throat occupancy locks; 2-aspect / 3-aspect signal heads; contention event log. |
| **`/dashboard`** | **Operations Dashboard** | Real-time terminal KPIs (throughput, average wait, platform utilization split by Main vs. Suburban); G&SR rules compliance gauge; incident feeds. |
| **`/benchmark`** | **Benchmark Analytics** | Interactive comparative performance matrix comparing FCFS, Priority, Greedy, Bipartite, and Coordinated MARL with radar charts and metric comparisons. |
| **`/api/state`** | **REST State Snapshot** | Direct JSON snapshot of current platforms, queue, pending arrivals, and KPIs. |

---

## 9. Project Structure & File Map

```
station_master_marl/
│
├── .env                                # Environment secrets (RAPIDAPI_KEY, PORT)
├── Procfile                            # Cloud / Railway deployment worker definition
├── requirements.txt                    # Root dependency pointer
├── README.md                           # Master system documentation
│
└── railway_terminal_marl/              # Core MARL package
    ├── main.py                         # Unified CLI entry point
    ├── requirements.txt                # Python package dependencies
    │
    ├── env/                            # Simulation Environment
    │   ├── terminal_env.py             # PettingZoo ParallelEnv with MARL logic & rewards
    │   ├── config.py                   # Platform specs & scenario timetable loaders
    │   ├── multiagent_adapter.py       # SuperSuit replacement for Windows SB3 vectorization
    │   ├── bipartite_matcher.py        # Maximum-Weight Bipartite Matcher (Hungarian assignment)
    │   ├── rule_engine.py              # Indian Railways Station Master G&SR rules audit
    │   └── live_ntes_adapter.py        # RapidAPI NTES real-time tracking & delay adapter
    │
    ├── training/                       # Policy Training & Benchmarking
    │   ├── train.py                    # Stable-Baselines3 PPO training pipeline
    │   ├── callbacks.py                # Episode metrics logger to JSONL
    │   └── benchmark.py                # Comparative OR vs MARL evaluation engine
    │
    ├── server/                         # Live Telemetry Backend
    │   ├── app.py                      # FastAPI application with REST & WebSocket endpoints
    │   └── live_runner.py              # Continuous background thread driving PPO inference
    │
    ├── viz/                            # Control Room Web Surfaces
    │   ├── live_station.html           # Live station board & operator control panel
    │   ├── live_signals.html           # Interlocking schematic & throat conflict monitor
    │   ├── live_dashboard.html         # Operations telemetry & compliance dashboard
    │   ├── benchmark.html              # Algorithm benchmark visualizer
    │   ├── build.py                    # Static HTML report generator
    │   └── dashboard_template.html     # Offline training telemetry template
    │
    ├── data/                           # Real Station Datasets
    │   ├── mgr_train_timetable.xlsx    # Full MGR Chennai Central real-world timetable
    │   ├── train_delays.xlsx           # Historical delay distributions by train
    │   └── delays_daterange.xlsx       # Multi-day aggregate delay telemetry
    │
    └── logs/                           # Artifacts & Checkpoints
        ├── ppo_terminus.zip            # Trained PPO model weights
        ├── metrics.jsonl               # Episode training history
        ├── events.json                 # Deterministic rollout event stream
        └── benchmark_results.json      # Output metrics from benchmark engine
```

---

## 10. Quickstart & Execution Guide

### 10.1 Installation

Clone the repository and install dependencies in a virtual environment:

```bash
# Clone the repository
git clone https://github.com/naijilnj/marl-railway-terminal-management.git
cd station_master_marl

# Create and activate virtual environment
python -m venv .venv
# On Windows:
.venv\Scripts\activate
# On Linux / macOS:
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 10.2 Live Server & Control Room

Start the live FastAPI control room running the trained model:

```bash
# Start live control room with real MAS timetable scenario
cd railway_terminal_marl
python main.py --serve --scenario mgr_chennai_central_real --port 8000
```

Open your browser at:
- **`http://localhost:8000/`** — Master Control Room Hub
- **`http://localhost:8000/station`** — Live Station Bay Board & Operator Controls
- **`http://localhost:8000/signals`** — Interlocking Route Schematic
- **`http://localhost:8000/dashboard`** — Real-Time Operations Telemetry
- **`http://localhost:8000/benchmark`** — Comparative Benchmark Visualizer

### 10.3 Model Training

To retrain the PPO policy on a scenario:

```bash
cd railway_terminal_marl

# Train on real MGR Chennai Central timetable (40,000 timesteps default)
python main.py --timesteps 50000 --scenario mgr_chennai_central_real --seed 42

# Train on the smaller 6-platform default toy scenario for fast debugging
python main.py --timesteps 20000 --scenario default --seed 0
```

### 10.4 Benchmark Execution

Run the automated comparative benchmark across all 5 dispatch heuristics:

```bash
cd railway_terminal_marl
python main.py --benchmark --scenario mgr_chennai_central_real --seed 42
```

Results are saved to [`logs/benchmark_results.json`](file:///e:/Documents/station_master_marl/railway_terminal_marl/logs/benchmark_results.json) and immediately viewable at `http://localhost:8000/benchmark`.

---

## 11. Deployment (Railway & Docker)

The repository is configured for one-click deployment to **Railway** or any containerized platform.

### Railway Deployment
The workspace root includes a [`Procfile`](file:///e:/Documents/station_master_marl/Procfile) and forwarded [`requirements.txt`](file:///e:/Documents/station_master_marl/requirements.txt):
1. Connect your GitHub repository to Railway.
2. Railway detects the `Procfile` command:
   ```procfile
   web: cd railway_terminal_marl && python main.py --serve
   ```
3. Set optional environment variables in Railway's dashboard:
   - `PORT`: (Automatically assigned by Railway; `main.py` respects `$PORT`)
   - `SCENARIO`: `mgr_chennai_central_real` (default)
   - `RAPIDAPI_KEY`: Your RapidAPI IRCTC API key (optional)
4. Access your live deployment at `https://<your-railway-app>.up.railway.app/`.

---

## License

This project is licensed under the MIT License — see the LICENSE file for details.
