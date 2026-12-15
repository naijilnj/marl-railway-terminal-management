"""Multi-seed benchmark on real MGR Chennai Central (nominal & disrupted) across OR + RL methods."""
from __future__ import annotations

import csv
import json
import os
import statistics
import sys
import time
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PKG_DIR = os.path.join(ROOT, "railway_terminal_marl")
if PKG_DIR not in sys.path:
    sys.path.insert(0, PKG_DIR)

from stable_baselines3 import PPO

from env import (
    BipartiteMatchingCoordinator,
    RailwayTerminusEnv,
    coordinate_marl_actions,
    mgr_chennai_central_real_scenario,
)
from training.benchmark import (
    fcfs_policy,
    greedy_best_fit_policy,
    mgr_chennai_central_disrupted_scenario,
    priority_policy,
    run_benchmark_episode,
)
from training.mappo_improved import improved_mappo_actions, load_improved_mappo

SEEDS = tuple(range(42, 52))  # 10 seeds
OUT_DIR = os.path.join(ROOT, "experiments", "evaluation")
REP_DIR = os.path.join(ROOT, "experiments", "reports")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    bipartite = BipartiteMatchingCoordinator()
    ppo_path = os.path.join(PKG_DIR, "logs", "ppo_terminus.zip")
    ppo_model = PPO.load(ppo_path) if os.path.exists(ppo_path) else None
    v3_ckpt = load_improved_mappo(os.path.join(ROOT, "experiments", "mappo_v3", "seed_11", "mappo_v3.pt"))

    scenarios = [
        ("mgr_chennai_central_real", mgr_chennai_central_real_scenario),
        ("mgr_chennai_central_disrupted", mgr_chennai_central_disrupted_scenario),
    ]

    raw_rows = []
    for sname, sfn in scenarios:
        for seed in SEEDS:
            methods = [
                ("FCFS", lambda env: fcfs_policy(env), None, "lowest_id"),
                ("Priority-First", lambda env: priority_policy(env), None, "lowest_id"),
                ("Greedy Best-Fit", lambda env: greedy_best_fit_policy(env), None, "lowest_id"),
                ("Bipartite Matching (2-A)", lambda env: bipartite.solve(env), None, "matching"),
                ("MAPPO v3 (Zero-Shot Coord.)", lambda env: coordinate_marl_actions(env, improved_mappo_actions(v3_ckpt, env)), None, "lowest_id"),
            ]
            if ppo_model is not None:
                methods.append(("Coordinated PPO (2-B)", None, ppo_model, "lowest_id"))

            for mname, pfn, mdl, coord in methods:
                env = RailwayTerminusEnv(scenario=sfn(seed=seed), seed=seed, coordination=coord)
                res = run_benchmark_episode(env, pfn, model=mdl)
                res["scenario"] = sname
                res["seed"] = seed
                res["method"] = mname
                raw_rows.append(res)
        print(f"Finished 10 seeds for {sname}")

    with open(os.path.join(OUT_DIR, "mas_multiseed_results.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(raw_rows[0].keys()))
        w.writeheader()
        w.writerows(raw_rows)

    grouped = defaultdict(list)
    for r in raw_rows:
        grouped[(r["scenario"], r["method"])].append(r)

    summary = []
    for (sname, mname), grows in sorted(grouped.items()):
        srv = [100.0 * float(x["trains_served"]) / float(x["total_trains"]) for x in grows]
        wmin = [float(x["avg_wait_mins"]) for x in grows]
        mwait = [float(x["max_wait_mins"]) for x in grows]
        tconf = [float(x["throat_conflicts"]) for x in grows]
        rc = [float(x["rule_compliance_pct"]) for x in grows]
        util = [float(x["platform_utilization_pct"]) for x in grows]
        rec = {
            "scenario": sname,
            "method": mname,
            "n": len(grows),
            "service_pct_mean": round(statistics.mean(srv), 2),
            "service_pct_sd": round(statistics.stdev(srv), 2),
            "avg_wait_mins_mean": round(statistics.mean(wmin), 2),
            "avg_wait_mins_sd": round(statistics.stdev(wmin), 2),
            "max_wait_mins_mean": round(statistics.mean(mwait), 2),
            "max_wait_mins_sd": round(statistics.stdev(mwait), 2),
            "throat_conflicts_mean": round(statistics.mean(tconf), 2),
            "throat_conflicts_sd": round(statistics.stdev(tconf), 2),
            "rule_compliance_pct_mean": round(statistics.mean(rc), 2),
            "utilization_pct_mean": round(statistics.mean(util), 2),
        }
        summary.append(rec)
        print(f"{sname:30s} | {mname:28s} | srv={rec['service_pct_mean']:5.1f}% | wait={rec['avg_wait_mins_mean']:4.2f}±{rec['avg_wait_mins_sd']:4.2f}m | max={rec['max_wait_mins_mean']:4.1f}m | throat={rec['throat_conflicts_mean']:5.1f}±{rec['throat_conflicts_sd']:4.2f} | rule={rec['rule_compliance_pct_mean']:5.1f}%")

    with open(os.path.join(OUT_DIR, "mas_multiseed_summary.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)
    with open(os.path.join(REP_DIR, "mas_multiseed_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
