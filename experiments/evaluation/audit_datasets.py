"""Phase 1 Independent Data Audit and Statistical Validation Script."""
import os
import json
import math
import statistics
from collections import Counter, defaultdict
import csv
import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(ROOT, "experiments", "ppo_multiseed")
RESULTS_CSV = os.path.join(DATA_DIR, "results.csv")
SUMMARY_CSV = os.path.join(DATA_DIR, "algorithm_summary.csv")
OUT_JSON = os.path.join(ROOT, "experiments", "reports", "audit_stats.json")


def load_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def try_float(v):
    if v is None or v == "":
        return None
    try:
        return float(v)
    except ValueError:
        return v


def main():
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    raw = load_csv(RESULTS_CSV)
    summary = load_csv(SUMMARY_CSV)

    # 1. Dataset validation
    raw_cols = list(raw[0].keys()) if raw else []
    sum_cols = list(summary[0].keys()) if summary else []

    missing_raw = {c: sum(1 for r in raw if r[c] == "" or r[c] is None) for c in raw_cols}
    missing_raw = {k: v for k, v in missing_raw.items() if v > 0}

    # Check duplicates on (algorithm, coordination, training_seed, test_profile, evaluation_seed)
    key_cols = ("algorithm", "coordination", "training_seed", "test_profile", "evaluation_seed")
    seen_keys = Counter(tuple(r.get(k, "") for k in key_cols) for r in raw)
    dup_keys = {str(k): v for k, v in seen_keys.items() if v > 1}

    alg_counts = Counter(r["algorithm"] for r in raw)
    coord_counts = Counter((r["algorithm"], r["coordination"]) for r in raw)
    prof_counts = Counter(r["test_profile"] for r in raw)
    eval_seeds = sorted({int(r["evaluation_seed"]) for r in raw})
    train_seeds = sorted({int(r["training_seed"]) for r in raw if r["training_seed"] != ""})

    # Group counts per (algorithm, coordination, test_profile)
    group_counts = Counter((r["algorithm"], r["coordination"], r["test_profile"]) for r in raw)

    # 2. Recalculate all metrics per (algorithm, coordination, test_profile) and compare to summary
    metrics_to_check = [
        "avg_wait", "std_wait", "median_wait", "max_wait",
        "trains_served", "service_completion_percentage",
        "cancelled_trains", "diverted_trains", "stranded_trains",
        "invalid_actions", "invalid_empty_actions", "invalid_incompatible_actions",
        "conflicts", "repeated_claims", "approach_conflicts",
        "platform_utilization", "priority_compliance", "computation_seconds", "total_reward",
    ]

    grouped = defaultdict(list)
    for r in raw:
        grouped[(r["algorithm"], r["coordination"], r["test_profile"])].append(r)

    recalc = []
    max_summary_diff = 0.0
    for (alg, coord, prof), rows in sorted(grouped.items()):
        entry = {"algorithm": alg, "coordination": coord, "test_profile": prof, "n": len(rows)}
        for m in metrics_to_check:
            vals = [float(r[m]) for r in rows if r.get(m, "") != ""]
            if vals:
                mean = statistics.mean(vals)
                sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
                entry[f"{m}_mean"] = mean
                entry[f"{m}_sd"] = sd
            else:
                entry[f"{m}_mean"] = None
                entry[f"{m}_sd"] = None
        recalc.append(entry)

    # Validate against algorithm_summary.csv
    sum_map = {(r["algorithm"], r["coordination"], r["test_profile"]): r for r in summary}
    discrepancies = []
    for e in recalc:
        sr = sum_map.get((e["algorithm"], e["coordination"], e["test_profile"]))
        if not sr:
            discrepancies.append(f"Missing in summary: {e['algorithm']} {e['coordination']} {e['test_profile']}")
            continue
        for m in ["avg_wait", "service_completion_percentage", "invalid_actions", "conflicts"]:
            diff = abs(e[f"{m}_mean"] - float(sr[f"{m}_mean"]))
            if diff > max_summary_diff:
                max_summary_diff = diff
            if diff > 1e-9:
                discrepancies.append(f"Diff in {e['algorithm']}/{e['test_profile']}/{m}: {diff}")

    # 3. Overall descriptive summary across profiles (explicitly noting equal-profile weight vs raw record count)
    by_alg_coord = defaultdict(list)
    for r in raw:
        by_alg_coord[(r["algorithm"], r["coordination"])].append(r)

    overall_by_alg_coord = {}
    for (alg, coord), rows in sorted(by_alg_coord.items()):
        overall_by_alg_coord[f"{alg}|{coord}"] = {
            "n_records": len(rows),
            "avg_wait_mean": statistics.mean(float(r["avg_wait"]) for r in rows),
            "service_pct_mean": statistics.mean(float(r["service_completion_percentage"]) for r in rows),
            "invalid_actions_mean": statistics.mean(float(r["invalid_actions"]) for r in rows),
            "conflicts_mean": statistics.mean(float(r["conflicts"]) for r in rows),
            "stranded_mean": statistics.mean(float(r["stranded_trains"]) for r in rows),
            "diverted_mean": statistics.mean(float(r["diverted_trains"]) for r in rows),
            "utilization_mean": statistics.mean(float(r["platform_utilization"]) for r in rows),
            "priority_compliance_mean": statistics.mean(float(r["priority_compliance"]) for r in rows),
            "total_reward_mean": statistics.mean(float(r["total_reward"]) for r in rows),
        }

    # 4. Paired statistical comparisons on matched evaluation seeds (averaged over training seeds first for RL so each eval_seed is 1 independent unit n=15 per profile, or n=90 overall!)
    # This avoids pseudoreplication of 5 training seeds!
    per_eval = defaultdict(list)
    for r in raw:
        per_eval[(r["algorithm"], r["coordination"], r["test_profile"], int(r["evaluation_seed"]))].append(r)

    # Collapse training seeds per (alg, coord, profile, eval_seed)
    collapsed = {}
    for k, rows in per_eval.items():
        collapsed[k] = {
            m: statistics.mean(float(r[m]) for r in rows)
            for m in ["avg_wait", "service_completion_percentage", "invalid_actions", "conflicts", "platform_utilization", "priority_compliance"]
        }

    paired_tests = []
    comparisons = [
        (("mappo", "lowest_id"), ("matching", "matching")),
        (("mappo", "lowest_id"), ("fcfs", "lowest_id")),
        (("mappo", "lowest_id"), ("best_fit", "lowest_id")),
        (("mappo", "lowest_id"), ("priority_first", "lowest_id")),
        (("mappo", "lowest_id"), ("centralized_ppo", "lowest_id")),
        (("mappo", "lowest_id"), ("centralized_ppo", "coordinated")),
        (("mappo", "lowest_id"), ("independent_ppo", "lowest_id")),
    ]

    profiles = sorted(prof_counts.keys())
    for (a1, c1), (a2, c2) in comparisons:
        # Overall paired across all 6*15 = 90 (profile, eval_seed) blocks
        for metric in ["avg_wait", "service_completion_percentage"]:
            x = [collapsed[(a1, c1, p, s)][metric] for p in profiles for s in eval_seeds]
            y = [collapsed[(a2, c2, p, s)][metric] for p in profiles for s in eval_seeds]
            diffs = np.array(x) - np.array(y)
            mean_diff = float(np.mean(diffs))
            sd_diff = float(np.std(diffs, ddof=1))
            cohens_d = mean_diff / sd_diff if sd_diff > 0 else 0.0
            try:
                w_stat, w_p = stats.wilcoxon(x, y, zero_method="wilcox")
            except Exception:
                w_stat, w_p = None, None
            t_stat, t_p = stats.ttest_rel(x, y)
            paired_tests.append({
                "pair": f"{a1}({c1}) vs {a2}({c2})",
                "scope": "all_profiles_matched_n90",
                "metric": metric,
                "mean_1": float(np.mean(x)),
                "mean_2": float(np.mean(y)),
                "mean_diff": mean_diff,
                "cohens_dz": cohens_d,
                "t_p": float(t_p) if not math.isnan(t_p) else None,
                "wilcoxon_p": float(w_p) if w_p is not None and not math.isnan(w_p) else None,
            })

    out = {
        "n_raw_rows": len(raw),
        "n_summary_rows": len(summary),
        "raw_columns": raw_cols,
        "missing_raw": missing_raw,
        "duplicate_keys": dup_keys,
        "alg_counts": dict(alg_counts),
        "coord_counts": {f"{k[0]}|{k[1]}": v for k, v in coord_counts.items()},
        "prof_counts": dict(prof_counts),
        "eval_seeds": eval_seeds,
        "train_seeds": train_seeds,
        "group_observation_counts": {f"{k[0]}|{k[1]}|{k[2]}": v for k, v in sorted(group_counts.items())},
        "max_summary_discrepancy": max_summary_diff,
        "discrepancies": discrepancies,
        "overall_by_alg_coord": overall_by_alg_coord,
        "paired_tests": paired_tests,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Audit complete: {len(raw)} raw rows, {len(summary)} summary rows, max_diff={max_summary_diff:.2e}")
    print("Paired tests (n=90 matched blocks):")
    for pt in paired_tests:
        print(f"  {pt['pair']:45s} | {pt['metric']:27s} | diff={pt['mean_diff']:+7.3f} | dz={pt['cohens_dz']:+6.3f} | wilcoxon_p={pt['wilcoxon_p']}")


if __name__ == "__main__":
    main()
