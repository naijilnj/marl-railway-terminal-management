# Phase 6: Controlled Experiment Plan

## 1. Objectives
Evaluate whether fixing the root causes identified in Phase 2 (action masking, normalized shaped reward `shaped_v2`, running observation normalization, approach-state features, concurrent multi-agent IPPO training, and deterministic conflict resolution) measurably improves MARL performance against strong OR baselines under identical held-out evaluation conditions.

## 2. Algorithms Evaluated
1. **OR Baselines (unchanged):** `fcfs`, `priority_first`, `best_fit`, `matching` (Kuhn-Munkres).
2. **Original Masked MAPPO (`mappo_orig`):** Existing `experiments/ppo_multiseed/seed_{11..55}/mappo.pt` checkpoints (50k steps, `baseline` reward, no obs norm, `lowest_id`).
3. **Improved MAPPO (`mappo_improved`):** `100,000` timesteps/seed (`moderate_traffic`), `shaped_v2` reward, `RunningMeanStd` obs norm, approach-lock & closure features, action masking, linear LR decay. Evaluated under both:
   - `lowest_id` (fully decentralized execution)
   - `coordinated` (decentralized actor proposals + conflict-free bipartite tie-breaking)
4. **Concurrent Masked Independent PPO (`concurrent_ippo`):** Phase 5 fix for `independent_ppo` (`50,000` steps/seed, concurrent stepping + action masking + `shaped_v2`), validating whether fixing the single-agent training vacuum and unmasked actions rescues IPPO.

## 3. Evaluation Protocol
- **Training seeds:** `11, 22, 33, 44, 55` (`5` independent runs per RL method).
- **Held-out evaluation seeds:** `2000001`–`2000030` (**30 episodes** per traffic profile, strictly disjoint from training seeds and from the earlier `1000001`–`1000015` set).
- **Traffic scenarios (all 6):** `low_traffic`, `moderate_traffic`, `high_traffic`, `peak_hour`, `platform_disruption`, `extreme_stress`.
- **Statistical rigor:** Paired comparisons across the `180` matched `(profile, evaluation_seed)` blocks (`30 × 6`), collapsing training seeds per block to avoid pseudoreplication. Report means, SDs, 95% CIs, Wilcoxon signed-rank $p$-values, and Cohen's $d_z$.

## 4. Controlled Ablation Study (`experiments/ablation/`)
Isolate each modification on seeds `11, 22, 33` (`50,000` steps) and evaluate on all `30` held-out seeds × `6` profiles:
1. `full_improved` (baseline reference of improved MAPPO at 50k steps)
2. `no_reward_shaping` (`reward_mode="baseline"`)
3. `no_obs_norm` (`normalize_obs=False`)
4. `no_extra_feats` (`use_extra_features=False`)
5. `no_action_mask` (`use_action_mask=False`)
6. `coordinated_eval` (`full_improved` with `coordination="coordinated"`)

## 5. Isolation & Reproducibility
All new checkpoints, CSVs, and plots are written exclusively to `experiments/mappo_improved/`, `experiments/independent_ppo/`, `experiments/ablation/`, `experiments/evaluation/`, and `experiments/reports/`. Historical files in `experiments/ppo_multiseed/` are never modified.
