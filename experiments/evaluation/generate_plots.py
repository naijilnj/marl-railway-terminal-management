"""Phase 7 Publication-Quality Visualization Generator."""
from __future__ import annotations

import csv
import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EVAL_DIR = os.path.join(ROOT, "experiments", "evaluation")
ABL_DIR = os.path.join(ROOT, "experiments", "ablation")
IMP_DIR = os.path.join(ROOT, "experiments", "mappo_improved")
OLD_DIR = os.path.join(ROOT, "experiments", "ppo_multiseed")
V3_DIR = os.path.join(ROOT, "experiments", "mappo_v3")
PLOT_DIR = os.path.join(ROOT, "experiments", "reports", "plots")

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "figure.dpi": 150,
})


def load_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def savefig(fig, name):
    os.makedirs(PLOT_DIR, exist_ok=True)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, name), bbox_inches="tight", dpi=180)
    plt.close(fig)


def main():
    overall = load_csv(os.path.join(EVAL_DIR, "summary_overall.csv"))
    by_prof = load_csv(os.path.join(EVAL_DIR, "summary_by_profile.csv"))
    v3_rows = load_csv(os.path.join(V3_DIR, "results_30seed_v3.csv"))
    abl = load_csv(os.path.join(ABL_DIR, "ablation_summary.csv"))
    old_sum = load_csv(os.path.join(OLD_DIR, "algorithm_summary.csv"))

    # Aggregate MAPPO v3 rows into overall & per-profile maps
    def agg(rows, keys):
        g = defaultdict(list)
        for r in rows:
            g[tuple(r[k] for k in keys)].append(r)
        res = {}
        for k, grows in g.items():
            rec = {}
            for m in ("service_completion_percentage", "avg_wait", "conflicts", "invalid_actions", "platform_utilization"):
                vals = [float(x[m]) for x in grows]
                mean = float(np.mean(vals))
                sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
                ci = 1.96 * sd / np.sqrt(len(vals)) if len(vals) > 1 else 0.0
                rec[f"{m}_mean"] = mean
                rec[f"{m}_ci95_high"] = mean + ci
            res[k] = rec
        return res

    v3_overall = agg(v3_rows, ("algorithm", "coordination"))
    v3_by_prof = agg(v3_rows, ("algorithm", "coordination", "test_profile"))

    order = [
        ("matching", "matching", "Matching"),
        ("best_fit", "lowest_id", "Best-Fit"),
        ("fcfs", "lowest_id", "FCFS"),
        ("priority_first", "lowest_id", "Priority-First"),
        ("mappo_original", "lowest_id", "MAPPO (Orig)"),
        ("concurrent_ippo", "lowest_id", "Concurrent IPPO"),
        ("mappo_v3", "lowest_id", "MAPPO v3 (Dec.)"),
        ("mappo_v3", "coordinated", "MAPPO v3 (Coord.)"),
    ]
    omap = {(r["algorithm"], r["coordination"]): r for r in overall}
    omap.update(v3_overall)

    # 1. Overall performance comparison (Service % & Avg Wait)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    labels = [lbl for _, _, lbl in order]
    srv = [float(omap[(a, c)]["service_completion_percentage_mean"]) for a, c, _ in order]
    srv_ci = [float(omap[(a, c)]["service_completion_percentage_ci95_high"]) - float(omap[(a, c)]["service_completion_percentage_mean"]) for a, c, _ in order]
    wait = [float(omap[(a, c)]["avg_wait_mean"]) for a, c, _ in order]
    wait_ci = [float(omap[(a, c)]["avg_wait_ci95_high"]) - float(omap[(a, c)]["avg_wait_mean"]) for a, c, _ in order]
    x = np.arange(len(labels))
    colors = ["#2b7bba", "#4b9cd3", "#6baed6", "#9ecae1", "#e6550d", "#fd8d3c", "#31a354", "#006d2c"]
    ax1.bar(x, srv, yerr=srv_ci, capsize=3, color=colors)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=25, ha="right")
    ax1.set_ylabel("Service Completion (%)")
    ax1.set_title("Overall Service Completion (30 Seeds x 6 Profiles)")
    ax1.set_ylim(0, 100)
    ax1.grid(axis="y", alpha=0.3)

    ax2.bar(x, wait, yerr=wait_ci, capsize=3, color=colors)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=25, ha="right")
    ax2.set_ylabel("Average Waiting Time (ticks)")
    ax2.set_title("Overall Average Wait (Lower is Better)")
    ax2.grid(axis="y", alpha=0.3)
    savefig(fig, "01_algorithm_performance_comparison.png")

    # 2 & 3. Service completion & Waiting time by scenario
    profiles = ["low_traffic", "moderate_traffic", "high_traffic", "peak_hour", "platform_disruption", "extreme_stress"]
    pmap = {(r["algorithm"], r["coordination"], r["test_profile"]): r for r in by_prof}
    pmap.update(v3_by_prof)
    sel = [
        ("matching", "matching", "Matching"),
        ("best_fit", "lowest_id", "Best-Fit"),
        ("mappo_original", "lowest_id", "MAPPO (Orig)"),
        ("concurrent_ippo", "lowest_id", "Concurrent IPPO"),
        ("mappo_v3", "coordinated", "MAPPO v3 (Coord.)"),
    ]
    px = np.arange(len(profiles))
    width = 0.16
    fig2, ax = plt.subplots(figsize=(11, 4.5))
    for i, (a, c, lbl) in enumerate(sel):
        vals = [float(pmap[(a, c, p)]["service_completion_percentage_mean"]) for p in profiles]
        ax.bar(px + (i - 2) * width, vals, width, label=lbl)
    ax.set_xticks(px)
    ax.set_xticklabels([p.replace("_", "\n") for p in profiles])
    ax.set_ylabel("Service Completion (%)")
    ax.set_title("Service Completion by Traffic Scenario (30 Held-Out Seeds)")
    ax.set_ylim(0, 110)
    ax.legend(ncol=3)
    ax.grid(axis="y", alpha=0.3)
    savefig(fig2, "02_service_completion_by_scenario.png")

    fig3, ax = plt.subplots(figsize=(11, 4.5))
    for i, (a, c, lbl) in enumerate(sel):
        vals = [float(pmap[(a, c, p)]["avg_wait_mean"]) for p in profiles]
        ax.bar(px + (i - 2) * width, vals, width, label=lbl)
    ax.set_xticks(px)
    ax.set_xticklabels([p.replace("_", "\n") for p in profiles])
    ax.set_ylabel("Average Waiting Time (ticks)")
    ax.set_title("Average Waiting Time by Traffic Scenario (30 Held-Out Seeds)")
    ax.legend(ncol=3)
    ax.grid(axis="y", alpha=0.3)
    savefig(fig3, "03_waiting_time_by_scenario.png")

    # 4. Conflict comparison
    fig4, ax = plt.subplots(figsize=(9.5, 4.2))
    confs = [float(omap[(a, c)]["conflicts_mean"]) for a, c, _ in order]
    conf_ci = [float(omap[(a, c)]["conflicts_ci95_high"]) - float(omap[(a, c)]["conflicts_mean"]) for a, c, _ in order]
    ax.bar(x, confs, yerr=conf_ci, capsize=3, color=colors)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_ylabel("Platform Claim Conflicts / Episode")
    ax.set_title("Simultaneous Claim Conflicts Across Algorithms")
    ax.grid(axis="y", alpha=0.3)
    savefig(fig4, "04_conflict_comparison.png")

    # 5. Invalid action comparison (Unmasked Phase 1 vs Masked Phase 6-7)
    old_by_alg = defaultdict(list)
    for r in old_sum:
        old_by_alg[(r["algorithm"], r["coordination"])].append(float(r["invalid_actions_mean"]))
    inv_labels = ["Cent. PPO\n(lowest_id)", "Cent. PPO\n(coord.)", "Naive IPPO\n(unmasked)", "Concurrent IPPO\n(masked)", "MAPPO Orig\n(masked)", "MAPPO v3\n(masked)"]
    inv_vals = [
        np.mean(old_by_alg[("centralized_ppo", "lowest_id")]),
        np.mean(old_by_alg[("centralized_ppo", "coordinated")]),
        np.mean(old_by_alg[("independent_ppo", "lowest_id")]),
        float(omap[("concurrent_ippo", "lowest_id")]["invalid_actions_mean"]),
        float(omap[("mappo_original", "lowest_id")]["invalid_actions_mean"]),
        float(omap[("mappo_v3", "lowest_id")]["invalid_actions_mean"]),
    ]
    fig5, ax = plt.subplots(figsize=(9, 4.2))
    ax.bar(np.arange(len(inv_labels)), inv_vals, color=["#cb181d", "#fb6a4a", "#fcae91", "#31a354", "#31a354", "#006d2c"])
    ax.set_xticks(np.arange(len(inv_labels)))
    ax.set_xticklabels(inv_labels)
    ax.set_ylabel("Invalid Actions / Episode")
    ax.set_title("Impact of Valid-Action Masking on Invalid Allocations")
    ax.grid(axis="y", alpha=0.3)
    savefig(fig5, "05_invalid_action_comparison.png")

    # 6. Platform utilization comparison
    fig6, ax = plt.subplots(figsize=(9.5, 4.2))
    utils = [100.0 * float(omap[(a, c)]["platform_utilization_mean"]) for a, c, _ in order]
    ax.bar(x, utils, color=colors)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_ylabel("Platform Utilization (%)")
    ax.set_title("Mean Platform Utilization Across 6 Traffic Profiles")
    ax.set_ylim(0, 70)
    ax.grid(axis="y", alpha=0.3)
    savefig(fig6, "06_platform_utilization_comparison.png")

    # 7 & 8. Training reward & convergence curves from MAPPO v3
    seed_logs = []
    for s in (11, 22, 33, 44, 55):
        p = os.path.join(V3_DIR, f"seed_{s}", "training.jsonl")
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                seed_logs.append((s, [json.loads(line) for line in f if line.strip()]))

    fig7, ax = plt.subplots(figsize=(9, 4.2))
    for s, rows in seed_logs:
        steps = [r["global_step"] for r in rows]
        rew = np.convolve([r["total_reward"] for r in rows], np.ones(10) / 10, mode="same")
        ax.plot(steps, rew, label=f"Seed {s}", alpha=0.85)
    ax.set_xlabel("Training Timesteps")
    ax.set_ylabel("Episode Total Reward (10-ep MA)")
    ax.set_title("MAPPO v3 Training Reward Curves (Mixed Traffic Profiles)")
    ax.legend()
    ax.grid(alpha=0.3)
    savefig(fig7, "07_training_reward_curves.png")

    fig8, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    for s, rows in seed_logs:
        steps = [r["global_step"] for r in rows]
        srv_ma = np.convolve([r["service_completion_percentage"] for r in rows], np.ones(10) / 10, mode="same")
        wait_ma = np.convolve([r["avg_wait"] for r in rows], np.ones(10) / 10, mode="same")
        ax1.plot(steps, srv_ma, label=f"Seed {s}", alpha=0.85)
        ax2.plot(steps, wait_ma, label=f"Seed {s}", alpha=0.85)
    ax1.set_xlabel("Training Timesteps")
    ax1.set_ylabel("Service Completion % (10-ep MA)")
    ax1.set_title("Training Convergence: Service Completion")
    ax1.legend()
    ax1.grid(alpha=0.3)
    ax2.set_xlabel("Training Timesteps")
    ax2.set_ylabel("Avg Wait ticks (10-ep MA)")
    ax2.set_title("Training Convergence: Average Wait")
    ax2.legend()
    ax2.grid(alpha=0.3)
    savefig(fig8, "08_training_convergence_curves.png")

    # 9. MAPPO ablation comparison
    abl_order = [
        ("full_improved_coordinated", "Full + Coord."),
        ("full_improved", "Full (Dec.)"),
        ("no_extra_feats", "No Extra Feats"),
        ("no_obs_norm", "No Obs Norm"),
        ("no_reward_shaping", "Baseline Reward"),
        ("no_action_mask", "No Action Mask"),
    ]
    amap = {r["algorithm"]: r for r in abl}
    ax_x = np.arange(len(abl_order))
    fig9, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    asrv = [float(amap[k]["service_completion_percentage_mean"]) for k, _ in abl_order]
    await_ = [float(amap[k]["avg_wait_mean"]) for k, _ in abl_order]
    albls = [lbl for _, lbl in abl_order]
    ax1.bar(ax_x, asrv, color=["#006d2c", "#31a354", "#74c476", "#a1d99b", "#fd8d3c", "#cb181d"])
    ax1.set_xticks(ax_x)
    ax1.set_xticklabels(albls, rotation=25, ha="right")
    ax1.set_ylabel("Service Completion (%)")
    ax1.set_title("MAPPO Ablation: Service Completion (3 Seeds x 30 Eval)")
    ax1.set_ylim(0, 90)
    ax1.grid(axis="y", alpha=0.3)

    ax2.bar(ax_x, await_, color=["#006d2c", "#31a354", "#74c476", "#a1d99b", "#fd8d3c", "#cb181d"])
    ax2.set_xticks(ax_x)
    ax2.set_xticklabels(albls, rotation=25, ha="right")
    ax2.set_ylabel("Average Wait (ticks)")
    ax2.set_title("MAPPO Ablation: Average Wait")
    ax2.grid(axis="y", alpha=0.3)
    savefig(fig9, "09_mappo_ablation_comparison.png")

    # 10. Extreme-stress performance comparison
    fig10, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    es_srv = [float(pmap[(a, c, "extreme_stress")]["service_completion_percentage_mean"]) for a, c, _ in order]
    es_wait = [float(pmap[(a, c, "extreme_stress")]["avg_wait_mean"]) for a, c, _ in order]
    ax1.bar(x, es_srv, color=colors)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=25, ha="right")
    ax1.set_ylabel("Service Completion (%)")
    ax1.set_title("Extreme Stress: Service Completion")
    ax1.set_ylim(0, 50)
    ax1.grid(axis="y", alpha=0.3)

    ax2.bar(x, es_wait, color=colors)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=25, ha="right")
    ax2.set_ylabel("Average Wait (ticks)")
    ax2.set_title("Extreme Stress: Average Wait")
    ax2.grid(axis="y", alpha=0.3)
    savefig(fig10, "10_extreme_stress_comparison.png")
    print("Generated all 10 plots in", PLOT_DIR)


if __name__ == "__main__":
    main()
