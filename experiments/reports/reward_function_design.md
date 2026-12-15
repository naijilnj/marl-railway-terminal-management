# Phase 3: Multi-Objective Reward Function Design (`shaped_v2`)

## 1. Motivation & Baseline Weaknesses
In Phase 2, we proved that the `baseline` reward in [terminal_env.py](file:///e:/Documents/station_master_marl/railway_terminal_marl/env/terminal_env.py):
$$r^{\text{ind}}_i = b \cdot m - 0.05\,w, \qquad r^{\text{sh}} = -0.02\,n$$
suffers from three structural flaws:
1. **Negative net reward for delayed trains:** For $w > 20$ (priority 1) or $w > 30$ (priority 0), $r^{\text{ind}}_i < 0$, making `wait` ($0.0$) more attractive than serving a delayed train.
2. **Zero penalty for operational failures:** Diverting a train on queue overflow (`diverted`) or stranding a train at horizon (`stranded`) incurs `0.0` penalty, allowing agents to let the queue overflow and cap $-0.02\,n$.
3. **Scale sensitivity:** $-0.02\,n$ scales with raw queue size rather than normalized queue saturation $n / Q_{\max}$.

---

## 2. Proposed Normalized Reward Formulation (`shaped_v2`)

We retain `reward_mode="baseline"` as the default for full backward compatibility and introduce `reward_mode="shaped_v2"`:

### A. Valid Allocation Reward (Per-Agent)
$$r^{\text{alloc}}_i = r_{\text{serve}} + b \cdot m - \min\left(w_{\max},\; \alpha_w \cdot w\right)$$
where:
- $r_{\text{serve}} = 1.0$: Base throughput incentive ensuring every valid allocation is strictly positive.
- $b \in \{1.5, 1.0\}$: Priority multiplier ($1.5$ for Priority-0 Express/Premium, $1.0$ for Priority-1 Suburban/Passenger).
- $m = 1.0 - 0.2(\rho(\ell_p) - \rho(\ell_t)) \in \{0.6, 0.8, 1.0\}$: Length-fit snugness factor.
- $\alpha_w = 0.03$, $w_{\max} = 0.8$: Bounded waiting-time penalty. Even at extreme wait ($w \ge 27$), $r^{\text{alloc}}_i \ge 1.0 + 0.6 - 0.8 = +0.8 > 0$.

### B. Conflict & Feasibility Handling
- **Invalid empty/incompatible/locked claims:** Enforced at the policy level via **valid-action masking** (`valid_action_mask`), yielding `0.0` invalid actions during both training and evaluation. If an unmasked caller triggers them, the existing $-0.5$ / $-1.0$ penalties remain active.
- **Claim conflict (losing a contested slot):** $-0.3$ to the losing claimant, discouraging redundant simultaneous claims when decentralized (`lowest_id`).

### C. Normalized Queue Pressure & Operational Failure Penalties (Team-Shared)
At each step $t$:
$$r^{\text{sh}}_t = -0.05 \cdot \frac{n_t}{Q_{\max}} - \frac{2.0 \cdot d_t + 2.5 \cdot s_t}{N}$$
where:
- $n_t = |Q_t|$ is the remaining queue length, normalized by $Q_{\max}$.
- $d_t$ is the number of trains diverted due to queue overflow at step $t$ (total team penalty $-2.0$ per diverted train).
- $s_t$ is the number of trains stranded at horizon truncation (total team penalty $-2.5$ per stranded train).
- $N$ is the number of platform agents, ensuring the total team penalty is invariant to terminal size $N$.

---

## 3. Coefficient Justification
| Term | Coefficient | Role & Design Rationale |
|---|---:|---|
| $r_{\text{serve}}$ | $+1.0$ | Guarantees $r^{\text{alloc}}_i \ge +0.8 > 0$ even under maximum wait, eliminating wait-avoidance. |
| $b$ | $1.5 / 1.0$ | Prioritizes Express/Premium rakes over Suburban/Local without starving low-priority trains. |
| $w_{\max}$ | $0.8$ | Bounds wait penalty so delayed trains are still served rather than abandoned. |
| Queue term | $-0.05 / Q_{\max}$ | Bounded in $[-0.05, 0]$ per agent regardless of $Q_{\max}$, preventing value explosion. |
| Diversion | $-2.0 / N$ | Strictly worse than serving any train ($+0.8$ to $+2.5$), incentivizing queue clearance before overflow. |
| Stranding | $-2.5 / N$ | Strongest terminal penalty so agents do not leave trains unserved near horizon. |

All coefficients are validated via controlled ablation in Phase 6 (`baseline` vs. `shaped_v2` with/without action masking and coordination).
