"""Mixed-profile MAPPO v3 training (no_obs_norm + no_extra_feats + shaped_v2 + best-val checkpointing) & 30-seed eval."""
from __future__ import annotations

import csv
import json
import os
import statistics
import sys
import time
from collections import defaultdict

import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PKG_DIR = os.path.join(ROOT, "railway_terminal_marl")
if PKG_DIR not in sys.path:
    sys.path.insert(0, PKG_DIR)

from env import RailwayTerminusEnv, TRAFFIC_PROFILES, traffic_scenario
from training.mappo_improved import (
    improved_mappo_actions,
    load_improved_mappo,
    train_improved_mappo,
)

TRAIN_SEEDS = (11, 22, 33, 44, 55)
EVAL_SEEDS = tuple(2_000_001 + i for i in range(30))
PROFILES = tuple(TRAFFIC_PROFILES.keys())
MIXED_PROFILES = ("moderate_traffic", "high_traffic", "peak_hour", "platform_disruption")

V3_DIR = os.path.join(ROOT, "experiments", "mappo_v3")
EVAL_DIR = os.path.join(ROOT, "experiments", "evaluation")
REP_DIR = os.path.join(ROOT, "experiments", "reports")


def mixed_factory(seed: int):
    prof = MIXED_PROFILES[seed % len(MIXED_PROFILES)]
    return traffic_scenario(prof, seed=seed)


def val_factory(seed: int):
    return traffic_scenario("platform_disruption", seed=seed)


def main():
    os.makedirs(V3_DIR, exist_ok=True)
    platform_ids = [p.id for p in traffic_scenario("moderate_traffic", seed=0).platforms]
    t0 = time.perf_counter()

    print("=== 1. Training MAPPO v3 (mixed profiles, best-val ckpt, 5 seeds x 100k steps) ===")
    ckpts = {}
    for s in TRAIN_SEEDS:
        sdir = os.path.join(V3_DIR, f"seed_{s}")
        os.makedirs(sdir, exist_ok=True)
        cpath = os.path.join(sdir, "mappo_v3.pt")
        lpath = os.path.join(sdir, "training.jsonl")
        train_improved_mappo(
            mixed_factory, platform_ids, seed=s, total_timesteps=100_000,
            output_path=cpath, reward_mode="shaped_v2",
            use_action_mask=True, normalize_obs=False, use_extra_features=False,
            log_path=lpath, val_scenario_factory=val_factory, val_interval_updates=10,
        )
        ckpts[s] = load_improved_mappo(cpath)
        print(f"  Seed {s} done (best_val={ckpts[s].get('best_val_score'):.2f}, {time.perf_counter()-t0:.1f}s)")

    print("=== 2. Evaluating MAPPO v3 on 30 Held-Out Seeds x 6 Profiles ===")
    rows = []
    for s in TRAIN_SEEDS:
        for prof in PROFILES:
            for es in EVAL_SEEDS:
                for coord in ("lowest_id", "coordinated"):
                    scen = traffic_scenario(prof, seed=es)
                    env = RailwayTerminusEnv(scenario=scen, seed=es, coordination=coord)
                    env.reset(seed=es)
                    ts = time.perf_counter()
                    while env.agents:
                        acts = improved_mappo_actions(ckpts[s], env)
                        env.step(acts)
                    elapsed = time.perf_counter() - ts
                    r = dict(env.episode_metrics)
                    r.update({
                        "algorithm": "mappo_v3",
                        "coordination": coord,
                        "evaluation_seed": es,
                        "computation_seconds": elapsed,
                        "training_seed": s,
                        "test_profile": prof,
                    })
                    rows.append(r)

    with open(os.path.join(V3_DIR, "results_30seed_v3.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # Summarize overall & per-profile + paired tests vs existing results_30seed.csv
    old_rows = list(csv.DictReader(open(os.path.join(EVAL_DIR, "results_30seed.csv"), newline="", encoding="utf-8")))
    all_rows = old_rows + rows

    per_block = defaultdict(list)
    for r in all_rows:
        per_block[(r["algorithm"], r["coordination"], r["test_profile"], int(r["evaluation_seed"]))].append(r)
    collapsed = {
        k: {m: statistics.mean(float(x[m]) for x in v) for m in ("avg_wait", "service_completion_percentage", "conflicts", "invalid_actions")}
        for k, v in per_block.items()
    }

    for coord in ("lowest_id", "coordinated"):
        srv_all = [float(r["service_completion_percentage"]) for r in rows if r["coordination"] == coord]
        wait_all = [float(r["avg_wait"]) for r in rows if r["coordination"] == coord]
        conf_all = [float(r["conflicts"]) for r in rows if r["coordination"] == coord]
        print(f"MAPPO v3 ({coord}): srv={statistics.mean(srv_all):.2f}%, wait={statistics.mean(wait_all):.2f}, conf={statistics.mean(conf_all):.2f}")

    # Per-seed check
    for s in TRAIN_SEEDS:
        srv_s = [float(r["service_completion_percentage"]) for r in rows if r["training_seed"] == s and r["coordination"] == "coordinated"]
        print(f"  v3 seed {s} (coord): srv={statistics.mean(srv_s):.2f}%")

    # Paired tests vs matching & mappo_original
    tests = []
    for base_alg, base_coord in (("matching", "matching"), ("best_fit", "lowest_id"), ("mappo_original", "lowest_id")):
        for coord in ("lowest_id", "coordinated"):
            for m in ("avg_wait", "service_completion_percentage"):
                x = np.array([collapsed[("mappo_v3", coord, p, es)][m] for p in PROFILES for es in EVAL_SEEDS])
                y = np.array([collapsed[(base_alg, base_coord, p, es)][m] for p in PROFILES for es in EVAL_SEEDS])
                d = x - y
                dz = float(np.mean(d) / np.std(d, ddof=1)) if np.std(d, ddof=1) > 0 else 0.0
                _, wp = stats.wilcoxon(x, y, zero_method="wilcox")
                tests.append({
                    "comparison": f"mappo_v3({coord}) vs {base_alg}({base_coord})",
                    "metric": m,
                    "mean_v3": float(np.mean(x)),
                    "mean_base": float(np.mean(y)),
                    "diff": float(np.mean(d)),
                    "cohens_dz": dz,
                    "wilcoxon_p": float(wp),
                })

    with open(os.path.join(REP_DIR, "v3_stats.json"), "w", encoding="utf-8") as f:
        json.dump(tests, f, indent=2)
    print(f"Done in {time.perf_counter()-t0:.1f}s!")


if __name__ == "__main__":
    main()
