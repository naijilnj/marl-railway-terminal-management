"""Phase 6-7 Reproducible Controlled Experiment, Ablation & 30-Seed Evaluation Suite."""
from __future__ import annotations

import csv
import json
import math
import os
import statistics
import sys
import time
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PKG_DIR = os.path.join(ROOT, "railway_terminal_marl")
if PKG_DIR not in sys.path:
    sys.path.insert(0, PKG_DIR)

from env import RailwayTerminusEnv, TRAFFIC_PROFILES, traffic_scenario
from training.evaluation import evaluate_episode
from training.mappo import load_mappo, mappo_actions
from training.mappo_improved import (
    improved_mappo_actions,
    load_improved_mappo,
    train_improved_mappo,
)
from training.independent_concurrent import (
    concurrent_ippo_actions,
    train_concurrent_independent_ppo,
)

TRAIN_SEEDS = (11, 22, 33, 44, 55)
ABLATION_SEEDS = (11, 22, 33)
EVAL_SEEDS = tuple(2_000_001 + i for i in range(30))
PROFILES = tuple(TRAFFIC_PROFILES.keys())

EXP_ROOT = os.path.join(ROOT, "experiments")
IMP_DIR = os.path.join(EXP_ROOT, "mappo_improved")
CIPPO_DIR = os.path.join(EXP_ROOT, "independent_ppo")
ABL_DIR = os.path.join(EXP_ROOT, "ablation")
EVAL_DIR = os.path.join(EXP_ROOT, "evaluation")
REP_DIR = os.path.join(EXP_ROOT, "reports")
OLD_DIR = os.path.join(EXP_ROOT, "ppo_multiseed")


def eval_custom_policy(scenario, alg_name: str, action_fn, coordination: str, eval_seed: int) -> dict:
    env = RailwayTerminusEnv(scenario=scenario, seed=eval_seed, coordination=coordination)
    env.reset(seed=eval_seed)
    t0 = time.perf_counter()
    while env.agents:
        acts = action_fn(env)
        env.step(acts)
    elapsed = time.perf_counter() - t0
    res = dict(env.episode_metrics)
    res.update({
        "algorithm": alg_name,
        "coordination": coordination,
        "evaluation_seed": eval_seed,
        "computation_seconds": elapsed,
    })
    return res


def summarize_rows(rows, group_keys):
    grouped = defaultdict(list)
    for r in rows:
        grouped[tuple(r[k] for k in group_keys)].append(r)
    metrics = [
        "avg_wait", "median_wait", "max_wait", "std_wait",
        "trains_served", "service_completion_percentage",
        "stranded_trains", "diverted_trains", "invalid_actions",
        "conflicts", "platform_utilization", "priority_compliance",
        "computation_seconds",
    ]
    out = []
    for gkey, grows in sorted(grouped.items()):
        rec = dict(zip(group_keys, gkey))
        rec["n"] = len(grows)
        for m in metrics:
            vals = [float(r[m]) for r in grows if r.get(m) is not None]
            if vals:
                mean = statistics.mean(vals)
                sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
                ci = 1.96 * sd / math.sqrt(len(vals)) if len(vals) > 1 else 0.0
                rec[f"{m}_mean"] = mean
                rec[f"{m}_sd"] = sd
                rec[f"{m}_ci95_low"] = mean - ci
                rec[f"{m}_ci95_high"] = mean + ci
            else:
                rec[f"{m}_mean"] = rec[f"{m}_sd"] = None
        out.append(rec)
    return out


def write_csv(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    for d in (IMP_DIR, CIPPO_DIR, ABL_DIR, EVAL_DIR, REP_DIR):
        os.makedirs(d, exist_ok=True)

    train_factory = lambda s: traffic_scenario("moderate_traffic", seed=s)
    platform_ids = [p.id for p in train_factory(0).platforms]

    t_start = time.perf_counter()
    print("=== 1. Training Improved MAPPO (5 seeds x 100k steps) ===")
    imp_ckpts = {}
    for s in TRAIN_SEEDS:
        sdir = os.path.join(IMP_DIR, f"seed_{s}")
        os.makedirs(sdir, exist_ok=True)
        ckpt_path = os.path.join(sdir, "mappo_improved.pt")
        log_path = os.path.join(sdir, "training.jsonl")
        train_improved_mappo(
            train_factory, platform_ids, seed=s, total_timesteps=100_000,
            output_path=ckpt_path, reward_mode="shaped_v2",
            use_action_mask=True, normalize_obs=True, use_extra_features=True,
            log_path=log_path,
        )
        imp_ckpts[s] = load_improved_mappo(ckpt_path)
        print(f"  Improved MAPPO seed {s} done ({time.perf_counter()-t_start:.1f}s)")

    print("=== 2. Training Concurrent Masked IPPO (5 seeds x 50k steps) ===")
    cippo_models = {}
    for s in TRAIN_SEEDS:
        sdir = os.path.join(CIPPO_DIR, f"seed_{s}")
        cippo_models[s] = train_concurrent_independent_ppo(
            train_factory, platform_ids, seed=s, total_timesteps=50_000, output_dir=sdir,
        )
        print(f"  Concurrent IPPO seed {s} done ({time.perf_counter()-t_start:.1f}s)")

    print("=== 3. Running 30-seed Held-Out Evaluation across 6 Profiles ===")
    all_rows = []
    # Baselines
    for prof in PROFILES:
        for es in EVAL_SEEDS:
            scen = traffic_scenario(prof, seed=es)
            for alg in ("fcfs", "priority_first", "best_fit", "matching"):
                r = evaluate_episode(scen, alg, evaluation_seed=es)
                r["training_seed"] = ""
                r["test_profile"] = prof
                all_rows.append(r)

    # Original MAPPO (loaded from historical checkpoints)
    orig_mappo = {s: load_mappo(os.path.join(OLD_DIR, f"seed_{s}", "mappo.pt")) for s in TRAIN_SEEDS}
    for s in TRAIN_SEEDS:
        for prof in PROFILES:
            for es in EVAL_SEEDS:
                scen = traffic_scenario(prof, seed=es)
                r1 = eval_custom_policy(scen, "mappo_original", lambda e, m=orig_mappo[s]: mappo_actions(m, e), "lowest_id", es)
                r1["training_seed"] = s
                r1["test_profile"] = prof
                all_rows.append(r1)

                r2 = eval_custom_policy(scen, "mappo_improved", lambda e, c=imp_ckpts[s]: improved_mappo_actions(c, e), "lowest_id", es)
                r2["training_seed"] = s
                r2["test_profile"] = prof
                all_rows.append(r2)

                r3 = eval_custom_policy(scen, "mappo_improved", lambda e, c=imp_ckpts[s]: improved_mappo_actions(c, e), "coordinated", es)
                r3["training_seed"] = s
                r3["test_profile"] = prof
                all_rows.append(r3)

                r4 = eval_custom_policy(scen, "concurrent_ippo", lambda e, p=cippo_models[s]: concurrent_ippo_actions(p, e), "lowest_id", es)
                r4["training_seed"] = s
                r4["test_profile"] = prof
                all_rows.append(r4)

    write_csv(os.path.join(EVAL_DIR, "results_30seed.csv"), all_rows)
    summary_by_prof = summarize_rows(all_rows, ("algorithm", "coordination", "test_profile"))
    summary_overall = summarize_rows(all_rows, ("algorithm", "coordination"))
    write_csv(os.path.join(EVAL_DIR, "summary_by_profile.csv"), summary_by_prof)
    write_csv(os.path.join(EVAL_DIR, "summary_overall.csv"), summary_overall)
    print(f"  30-seed eval complete: {len(all_rows)} rows ({time.perf_counter()-t_start:.1f}s)")

    print("=== 4. Running Controlled Ablation Study (3 seeds x 50k steps) ===")
    ablation_configs = [
        ("full_improved", dict(reward_mode="shaped_v2", use_action_mask=True, normalize_obs=True, use_extra_features=True), "lowest_id"),
        ("no_reward_shaping", dict(reward_mode="baseline", use_action_mask=True, normalize_obs=True, use_extra_features=True), "lowest_id"),
        ("no_obs_norm", dict(reward_mode="shaped_v2", use_action_mask=True, normalize_obs=False, use_extra_features=True), "lowest_id"),
        ("no_extra_feats", dict(reward_mode="shaped_v2", use_action_mask=True, normalize_obs=True, use_extra_features=False), "lowest_id"),
        ("no_action_mask", dict(reward_mode="shaped_v2", use_action_mask=False, normalize_obs=True, use_extra_features=True), "lowest_id"),
    ]
    abl_rows = []
    for name, kw, coord in ablation_configs:
        for s in ABLATION_SEEDS:
            cpath = os.path.join(ABL_DIR, name, f"seed_{s}.pt")
            train_improved_mappo(train_factory, platform_ids, seed=s, total_timesteps=50_000, output_path=cpath, **kw)
            ckpt = load_improved_mappo(cpath)
            for prof in PROFILES:
                for es in EVAL_SEEDS:
                    scen = traffic_scenario(prof, seed=es)
                    r = eval_custom_policy(scen, name, lambda e, c=ckpt: improved_mappo_actions(c, e), coord, es)
                    r["training_seed"] = s
                    r["test_profile"] = prof
                    abl_rows.append(r)
                    if name == "full_improved":
                        rc = eval_custom_policy(scen, "full_improved_coordinated", lambda e, c=ckpt: improved_mappo_actions(c, e), "coordinated", es)
                        rc["training_seed"] = s
                        rc["test_profile"] = prof
                        abl_rows.append(rc)
        print(f"  Ablation {name} done ({time.perf_counter()-t_start:.1f}s)")

    write_csv(os.path.join(ABL_DIR, "ablation_results.csv"), abl_rows)
    abl_summary = summarize_rows(abl_rows, ("algorithm", "coordination"))
    abl_by_prof = summarize_rows(abl_rows, ("algorithm", "coordination", "test_profile"))
    write_csv(os.path.join(ABL_DIR, "ablation_summary.csv"), abl_summary)
    write_csv(os.path.join(ABL_DIR, "ablation_by_profile.csv"), abl_by_prof)

    # Paired stats on n=180 matched blocks (6 profiles * 30 eval seeds)
    per_block = defaultdict(list)
    for r in all_rows:
        per_block[(r["algorithm"], r["coordination"], r["test_profile"], int(r["evaluation_seed"]))].append(r)
    collapsed = {
        k: {m: statistics.mean(float(x[m]) for x in v) for m in ("avg_wait", "service_completion_percentage", "conflicts", "stranded_trains", "diverted_trains")}
        for k, v in per_block.items()
    }
    pairs = [
        (("mappo_improved", "lowest_id"), ("mappo_original", "lowest_id")),
        (("mappo_improved", "coordinated"), ("mappo_original", "lowest_id")),
        (("mappo_improved", "lowest_id"), ("matching", "matching")),
        (("mappo_improved", "coordinated"), ("matching", "matching")),
        (("mappo_improved", "coordinated"), ("best_fit", "lowest_id")),
        (("concurrent_ippo", "lowest_id"), ("mappo_original", "lowest_id")),
    ]
    stat_tests = []
    for (a1, c1), (a2, c2) in pairs:
        for m in ("avg_wait", "service_completion_percentage"):
            x = np.array([collapsed[(a1, c1, p, s)][m] for p in PROFILES for s in EVAL_SEEDS])
            y = np.array([collapsed[(a2, c2, p, s)][m] for p in PROFILES for s in EVAL_SEEDS])
            d = x - y
            dz = float(np.mean(d) / np.std(d, ddof=1)) if np.std(d, ddof=1) > 0 else 0.0
            try:
                _, wp = stats.wilcoxon(x, y, zero_method="wilcox")
            except Exception:
                wp = None
            stat_tests.append({
                "comparison": f"{a1}({c1}) vs {a2}({c2})",
                "metric": m,
                "mean_1": float(np.mean(x)),
                "mean_2": float(np.mean(y)),
                "diff": float(np.mean(d)),
                "cohens_dz": dz,
                "wilcoxon_p": float(wp) if wp is not None else None,
            })
    with open(os.path.join(REP_DIR, "controlled_stats.json"), "w", encoding="utf-8") as f:
        json.dump({"overall": summary_overall, "paired_tests_n180": stat_tests, "ablation": abl_summary}, f, indent=2)
    print(f"All controlled experiments complete in {time.perf_counter()-t_start:.1f}s!")


if __name__ == "__main__":
    main()
