from __future__ import annotations

import csv
import json
import math
import os
import statistics
from collections import defaultdict
from typing import Iterable

import numpy as np


def bootstrap_ci(values: Iterable[float], confidence: float = 0.95, resamples: int = 10000, seed: int = 2026) -> tuple[float, float]:
    data = np.asarray([float(value) for value in values if value is not None], dtype=np.float64)
    if data.size == 0:
        return (math.nan, math.nan)
    if data.size == 1:
        return (float(data[0]), float(data[0]))
    rng = np.random.default_rng(seed)
    means = rng.choice(data, size=(resamples, data.size), replace=True).mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    return tuple(float(value) for value in np.quantile(means, [alpha, 1.0 - alpha]))


def cohens_d_paired(baseline: Iterable[float], candidate: Iterable[float]) -> float:
    baseline_values = np.asarray([float(value) for value in baseline], dtype=np.float64)
    candidate_values = np.asarray([float(value) for value in candidate], dtype=np.float64)
    if baseline_values.size != candidate_values.size or baseline_values.size < 2:
        return 0.0
    differences = candidate_values - baseline_values
    sd = float(differences.std(ddof=1))
    return float(differences.mean() / sd) if sd > 0 else 0.0


def holm_adjust(p_values: list[tuple[str, float]]) -> list[tuple[str, float, float]]:
    ordered = sorted(enumerate(p_values), key=lambda item: item[1][1])
    adjusted = {}
    running_max = 0.0
    for rank, (original_index, (name, p_value)) in enumerate(ordered, start=1):
        adjusted_p = min(1.0, (len(p_values) - rank + 1) * p_value)
        running_max = max(running_max, adjusted_p)
        adjusted[original_index] = (name, p_value, running_max)
    return [adjusted[index] for index in range(len(p_values))]


def paired_statistical_tests(raw_results: list[dict], metric: str = "avg_wait") -> list[dict]:
    """Compare every algorithm against matching on the same seed/profile cells."""
    try:
        from scipy.stats import ttest_rel, wilcoxon
    except ImportError:
        ttest_rel = wilcoxon = None

    training_seeds = {
        row.get("training_seed")
        for row in raw_results
        if row.get("training_seed") is not None
    }
    if not training_seeds:
        training_seeds = {None}
    grouped = defaultdict(dict)
    for row in raw_results:
        if row["algorithm"] == "matching":
            for training_seed in training_seeds:
                key = (row.get("test_profile"), row.get("evaluation_seed"), training_seed)
                grouped[key][row["algorithm"], row["coordination"]] = row.get(metric)
        else:
            key = (row.get("test_profile"), row.get("evaluation_seed"), row.get("training_seed"))
            grouped[key][row["algorithm"], row["coordination"]] = row.get(metric)

    comparisons = []
    reference = ("matching", "matching")
    for candidate in sorted({
        key
        for row in grouped.values()
        for key in row
        if key != reference
    }):
        paired_reference = []
        paired_candidate = []
        for cell in grouped.values():
            if reference in cell and candidate in cell:
                reference_value = cell[reference]
                candidate_value = cell[candidate]
                if reference_value is not None and candidate_value is not None:
                    paired_reference.append(float(reference_value))
                    paired_candidate.append(float(candidate_value))
        if len(paired_reference) < 2:
            continue

        p_value = math.nan
        test_name = "not_available"
        if wilcoxon is not None:
            try:
                difference = np.asarray(paired_candidate) - np.asarray(paired_reference)
                if np.all(difference == 0):
                    p_value = 1.0
                else:
                    p_value = float(wilcoxon(paired_reference, paired_candidate).pvalue)
                test_name = "Wilcoxon signed-rank"
            except Exception:
                p_value = math.nan
        if ttest_rel is not None and not math.isfinite(p_value):
            p_value = float(ttest_rel(paired_reference, paired_candidate).pvalue)
            test_name = "paired t-test"

        mean_difference = statistics.mean(
            candidate_value - reference_value
            for candidate_value, reference_value in zip(paired_candidate, paired_reference)
        )
        ci_low, ci_high = bootstrap_ci(
            [
                candidate_value - reference_value
                for candidate_value, reference_value in zip(paired_candidate, paired_reference)
            ],
            seed=sum(ord(character) for character in candidate[0] + candidate[1]),
        )
        comparisons.append({
            "metric": metric,
            "reference_algorithm": "matching",
            "candidate_algorithm": candidate[0],
            "candidate_coordination": candidate[1],
            "paired_n": len(paired_reference),
            "mean_difference_candidate_minus_reference": mean_difference,
            "bootstrap_ci95_low": ci_low,
            "bootstrap_ci95_high": ci_high,
            "cohens_dz": cohens_d_paired(paired_reference, paired_candidate),
            "test": test_name,
            "p_value": p_value,
        })

    adjusted = holm_adjust([(row["candidate_algorithm"] + "/" + row["candidate_coordination"], row["p_value"]) for row in comparisons])
    for row, (_, p_value, adjusted_p) in zip(comparisons, adjusted):
        row["holm_adjusted_p_value"] = adjusted_p if math.isfinite(p_value) else math.nan
    return comparisons


def convergence_summary(seed_dirs: list[str]) -> list[dict]:
    rows = []
    for seed_dir in seed_dirs:
        training_path = os.path.join(seed_dir, "training.jsonl")
        metadata_path = os.path.join(seed_dir, "metadata.json")
        if not os.path.exists(training_path) or not os.path.exists(metadata_path):
            continue
        with open(metadata_path, encoding="utf-8") as file:
            metadata = json.load(file)
        episodes = []
        with open(training_path, encoding="utf-8") as file:
            episodes = [json.loads(line) for line in file if line.strip()]
        rewards = [float(row["episode_reward"]) for row in episodes if row.get("episode_reward") is not None]
        waits = [float(row["avg_wait"]) for row in episodes if row.get("avg_wait") is not None]
        if not rewards:
            continue
        final_window = rewards[-min(10, len(rewards)):]
        initial_window = rewards[:min(10, len(rewards))]
        first_update = rewards.index(max(rewards))
        final_target = statistics.mean(initial_window) + 0.8 * (
            statistics.mean(final_window) - statistics.mean(initial_window)
        )
        episode_to_convergence = next(
            (
                episode_index + 1
                for episode_index, reward in enumerate(rewards)
                if statistics.mean(rewards[max(0, episode_index - 9):episode_index + 1])
                >= final_target
            ),
            len(rewards),
        )
        rows.append({
            "training_seed": metadata.get("seed"),
            "completed_episodes": len(rewards),
            "initial_reward_mean": statistics.mean(initial_window),
            "final_reward_mean": statistics.mean(final_window),
            "reward_improvement": statistics.mean(final_window) - statistics.mean(initial_window),
            "best_episode_reward": max(rewards),
            "episode_at_best_reward": first_update + 1,
            "final_avg_wait": statistics.mean(waits[-min(10, len(waits)):]) if waits else math.nan,
            "time_to_convergence_episodes": episode_to_convergence,
        })
    return rows


def ablation_summary(raw_results: list[dict]) -> list[dict]:
    """Summarize central-PPO coordination and matching-controller ablations."""
    grouped = defaultdict(list)
    for row in raw_results:
        if row["algorithm"] == "centralized_ppo" or row["algorithm"] == "matching":
            grouped[(row["algorithm"], row["coordination"], row["test_profile"])].append(float(row["avg_wait"]))
    rows = []
    for (algorithm, coordination, profile), values in sorted(grouped.items()):
        mean = statistics.mean(values)
        ci_low, ci_high = bootstrap_ci(values)
        rows.append({
            "ablation": f"{algorithm}/{coordination}",
            "algorithm": algorithm,
            "coordination": coordination,
            "test_profile": profile,
            "avg_wait_mean": mean,
            "avg_wait_bootstrap_ci95_low": ci_low,
            "avg_wait_bootstrap_ci95_high": ci_high,
            "n": len(values),
        })
    return rows


def regret_and_coverage(raw_results: list[dict]) -> list[dict]:
    """Compute candidate regret against matching for each test/profile cell."""
    reference = {}
    for row in raw_results:
        if row["algorithm"] != "matching":
            continue
        key = (row.get("evaluation_split"), row.get("test_profile"), row.get("evaluation_seed"))
        reference[key] = float(row.get("avg_wait", 0.0))

    grouped = defaultdict(list)
    for row in raw_results:
        if row["algorithm"] == "matching":
            continue
        key = (row["algorithm"], row["coordination"], row.get("evaluation_split"), row.get("test_profile"))
        cell = (row.get("evaluation_split"), row.get("test_profile"), row.get("evaluation_seed"))
        if cell in reference:
            grouped[key].append(float(row.get("avg_wait", 0.0)) - reference[cell])

    rows = []
    for (algorithm, coordination, split, profile), values in sorted(grouped.items()):
        mean = statistics.mean(values)
        ci_low, ci_high = bootstrap_ci(values)
        rows.append({
            "algorithm": algorithm,
            "coordination": coordination,
            "evaluation_split": split,
            "test_profile": profile,
            "regret_avg_wait_mean": mean,
            "regret_avg_wait_ci95_low": ci_low,
            "regret_avg_wait_ci95_high": ci_high,
            "n": len(values),
        })
    return rows


def write_csv(path: str, rows: list[dict]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
