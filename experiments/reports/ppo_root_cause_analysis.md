# Phase 2: PPO, Independent PPO, and MAPPO Root Cause Analysis

## Executive Summary

The poor performance of `centralized_ppo` (`22.5%–35.7%` service, `428–555` invalid actions) and `independent_ppo` (`4.75%` service, `115.7` invalid actions) is **not** caused by RL being fundamentally unable to schedule trains. It is caused by specific, verifiable implementation and formulation flaws:

1. **Unmasked `MultiDiscrete` action space** in `centralized_ppo` (`17^8` joint actions) and `independent_ppo`.
2. **Reward asymmetry / wait-avoidance** (unpenalized diversions & strandings, negative net reward for delayed allocations).
3. **Single-agent training vacuum** in `independent_ppo` (`SinglePlatformGymEnv` holds all other platforms idle).
4. **Severe undertraining** at `50,000` steps for unmasked `centralized_ppo` (`explained_variance ≈ 0.0`).
5. **Missing approach-group observability & decentralized claim contention** (`26.06` conflicts/episode) in `mappo`.

---

## Detailed Root Causes (Confirmed Bugs vs. Hypotheses)

### 1. Reward Function Exploits & Unpenalized Failures (**Confirmed**)
- **Evidence:** `independent_ppo` achieves `4.09` avg wait and `-681.76` total reward (higher than `centralized_ppo`'s `-915` to `-1095`) while serving only **`4.75%`** of trains and diverting `85.41` + stranding `15.89` trains/episode.
- **Location:** [terminal_env.py](file:///e:/Documents/station_master_marl/railway_terminal_marl/env/terminal_env.py#L354-L393) and [terminal_env.py](file:///e:/Documents/station_master_marl/railway_terminal_marl/env/terminal_env.py#L645-L678).
- **Root Cause:**
  1. Valid allocation reward is $b \cdot m - 0.05\,w$. When $w > 20$ (for priority-1) or $w > 30$ (for priority-0), **allocating a waiting train yields a negative individual reward**, whereas choosing `wait` gives `0.0`.
  2. **Queue overflow (`diverted`), horizon stranding (`stranded`), and cancellations carry `0.0` penalty.** In fact, once `self.queue` overflows, trains are diverted (`_admit_arrivals`), which prevents `n_waiting` from growing and caps the `-0.02 * n_waiting` queue penalty!
- **Operational Consequence:** Agents learn a "do-nothing / cherry-pick easy trains" policy that looks good on `avg_wait` (survivorship bias) while collapsing service completion.
- **Recommended Correction:** Add explicit throughput/service completion reward (`+r_serve`), explicit penalties for `diverted` (`-p_divert`) and `stranded` (`-p_strand`) events, and a positive floor (or bounded wait penalty) so serving a delayed train is always strictly better than letting it strand/divert.

---

### 2. Unmasked Combinatorial Action Space in Centralized & Independent PPO (**Confirmed**)
- **Evidence:** `centralized_ppo` averages `427.8–554.7` invalid actions/episode; `independent_ppo` averages `115.7` invalid actions/episode; `mappo` (with our logit mask) achieves **`0.0`** invalid actions.
- **Location:** [multiagent_adapter.py](file:///e:/Documents/station_master_marl/railway_terminal_marl/env/multiagent_adapter.py#L47), [train.py](file:///e:/Documents/station_master_marl/railway_terminal_marl/training/train.py#L206), and [independent.py](file:///e:/Documents/station_master_marl/railway_terminal_marl/training/independent.py#L74).
- **Root Cause:** Standard SB3 `PPO("MlpPolicy", ...)` on `MultiDiscrete([Q+1]^N)` samples from all $Q+1 = 17$ logits per platform regardless of whether the platform is busy, closed, approach-locked, or incompatible, or whether the queue slot is empty.
- **Operational Consequence:** In `low_traffic` (mean queue $< 1$), ~15 of 17 actions per platform are invalid, wasting gradient updates and causing `centralized_ppo` to miss valid allocations (`55.0%` service).
- **Recommended Correction:** Enforce valid-action masking (via `valid_action_mask()` in `mappo.py` and masked evaluation/inference, or `MaskablePPO` / logit masking).

---

### 3. Single-Agent Training Vacuum in Independent PPO (**Confirmed**)
- **Evidence:** `independent_ppo` achieves `4.75%` service completion across all profiles and `16.1%` even in `low_traffic`.
- **Location:** [independent.py](file:///e:/Documents/station_master_marl/railway_terminal_marl/training/independent.py#L38-L41).
- **Root Cause:** `SinglePlatformGymEnv.step()` hardcodes `actions[other_agent] = self.env.max_queue` (wait) for all `N - 1` other platforms during training. Each platform learns assuming it is the **only** active platform in the terminal, with no contention and no teammates clearing the queue.
- **Operational Consequence:** When all `N` independent policies are deployed simultaneously at test time, the distribution shifts completely (non-stationarity + unlearned contention), collapsing performance.
- **Recommended Correction:** Train independent policies concurrently in a shared multi-agent rollout loop (each agent stepping its own policy simultaneously), rather than holding teammates idle.

---

### 4. Undertraining & Value-Function Collapse in Centralized PPO (**Confirmed**)
- **Evidence:** From the `seed_11` and `seed_55` SB3 logs at `50,176` timesteps:
  - `explained_variance` remained `~0.0` (`-2.2e-5` to `6.9e-5`),
  - `value_loss` remained high (`165–373`),
  - `entropy_loss` only moved from `-22.7` to `-17.2`,
  - `ep_rew_mean` was still rising (`-722 → -648` for `seed_11`, `-591` for `seed_55`).
- **Location:** [experiments.py](file:///e:/Documents/station_master_marl/railway_terminal_marl/training/experiments.py#L515) (`--timesteps 50000`) and [train.py](file:///e:/Documents/station_master_marl/railway_terminal_marl/training/train.py#L206-L217) (`n_steps=256`, `batch_size=256`).
- **Root Cause:** With `N=8` platforms and `17` actions each, `50,000` timesteps (`~160` episodes) is far too short for unmasked `MultiDiscrete` PPO to learn both feasibility and scheduling. Additionally, `n_steps=256` with `batch_size=256` performs only 1 minibatch per epoch without observation normalization (`VecNormalize`).
- **Recommended Correction:** Increase training budget (`150k–300k` steps for unmasked baselines if retained, or `50k–150k` for masked MAPPO), use larger rollout buffers (`n_steps=1024` or `2048`), and normalize observations/returns.

---

### 5. MAPPO Architecture Verification & Remaining Contention Gap (**Confirmed**)
- **Architecture Audit ([mappo.py](file:///e:/Documents/station_master_marl/railway_terminal_marl/training/mappo.py)):**
  - **Centralized Critic:** Verified genuine — `policy.critic` takes concatenated global state (`global_observation_dim = local_dim * N`) and computes team GAE advantages.
  - **Decentralized Actor:** Verified genuine — `policy.actor` takes each agent's local observation (`+1` normalized platform ID) and applies `valid_action_mask()`.
- **Why MAPPO still trails `matching` by `-0.83%` service / `+0.80` wait:**
  1. **Simultaneous Claim Contention (`26.06` conflicts/episode):** Under `lowest_id` resolution, multiple free platforms independently claim the highest-priority train in `Qt[0]`. Only the lowest-ID claimant wins; losing claimants receive `-0.3` and **waste their turn for that timestep** instead of being reassigned to `Qt[1..k]`.
  2. **Missing Approach-Group State in `_observe()`:** `terminal_env.py` blocks allocations when `approach_busy_until[approach_group] > t`, and `valid_action_mask()` masks those platforms out—but the actor's observation vector does not encode `approach_busy_until` or `closure_intervals` directly, and the centralized critic does not see other agents' intended claims.
  3. **Fixed Hyperparameters (`mappo.py`):** `mappo.py` uses `rollout_steps=256`, `update_epochs=4`, fixed `lr=3e-4`, and `entropy_coef=0.01` without observation normalization or advantage-based deterministic tie-breaking.

---

### 6. Hypotheses to Test in Phase 4 & 6
- **H1 (Reward Shaping):** Adding explicit diversion/stranding penalties and ensuring positive net reward for delayed allocations will increase MAPPO's `service_completion_percentage` under `high_traffic`, `peak_hour`, and `extreme_stress`.
- **H2 (Deterministic Conflict Resolution / Coordinated MAPPO):** Resolving simultaneous MAPPO claims via deterministic priority/bipartite tie-breaking (`coordination="coordinated"`) or sequential/masked claim resolution will eliminate the `26.06` wasted-turn conflicts/episode and close the remaining `-0.83%` gap to `matching`.
- **H3 (Observation & Training Stability):** Adding `approach_busy_frac` to `_observe()` and increasing MAPPO training steps (`100k–150k`) with `rollout_steps=512` will further reduce wait times in congested regimes.
