"""
Terminal Rescheduling Benchmark Engine (Feature 2-C).

Compares operations research dispatch heuristics vs. Bipartite Graph Matching vs. MARL:
  1. FCFS (First-Come, First-Served) Dispatcher
  2. Priority Dispatcher (Strict IR Train Hierarchy: VIP > Premium > Express > Suburban)
  3. Greedy Best-Fit Matcher (Length-class matching to avoid berth capacity waste)
  4. Bipartite Maximum Weight Matching (Feature 2-A)
  5. Coordinated MARL (Feature 2-B: PPO Policy + Centralized Coordination)

Runs across identical timetable scenario seeds and evaluates:
  - Throughput (Trains Served)
  - Average & Max Wait Times
  - Route Interlocking Throat Conflicts
  - Indian Railways Operating Rules Compliance Rate (%)
  - Yard Shunting Moves Completed
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from typing import Callable, Dict, List, Optional

# Backwards compatibility for NumPy 2.x serialized models
try:
    import numpy
    if not hasattr(numpy, "_core"):
        import importlib
        import importlib.util

        class _NumPy2CompatFinder:
            def find_spec(self, fullname, path, target=None):
                if fullname.startswith("numpy._core"):
                    alias = "numpy.core" + fullname[len("numpy._core"):]
                    try:
                        mod = importlib.import_module(alias)
                        sys.modules[fullname] = mod
                        return importlib.util.find_spec(alias)
                    except Exception:
                        return None
                return None

        sys.meta_path.insert(0, _NumPy2CompatFinder())
        sys.modules["numpy._core"] = numpy.core
        if hasattr(numpy.core, "numeric"):
            sys.modules["numpy._core.numeric"] = numpy.core.numeric
except Exception:
    pass

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from env import (
    RailwayTerminusEnv,
    default_scenario,
    mgr_chennai_central_scenario,
    mgr_chennai_central_real_scenario,
    BipartiteMatchingCoordinator,
    coordinate_marl_actions,
)
from env.config import LENGTH_CLASSES
from env.multiagent_adapter import flatten_observations, split_actions

LEN_ORDER = {c: i for i, c in enumerate(LENGTH_CLASSES)}


# --- Baseline 1: First-Come, First-Served (FCFS) ---
def fcfs_policy(env: RailwayTerminusEnv) -> Dict[str, int]:
    actions = {a: env.max_queue for a in env.agents}
    assigned_trains = set()
    free_agents = [a for a in env.agents if env._is_free(a)]

    for q_idx in range(len(env.queue)):
        tr = env.queue[q_idx]["spec"]
        for agent in free_agents:
            if actions[agent] == env.max_queue:
                p = env._platform_by_agent[agent]
                if env.is_compatible(p, tr):
                    actions[agent] = q_idx
                    assigned_trains.add(q_idx)
                    break
    return actions


# --- Baseline 2: Priority-First Dispatcher ---
def priority_policy(env: RailwayTerminusEnv) -> Dict[str, int]:
    actions = {a: env.max_queue for a in env.agents}
    if not env.queue:
        return actions

    free_agents = [a for a in env.agents if env._is_free(a)]
    # Sort queue indices by train priority (ascending: 0=VIP highest), then by wait (descending)
    indexed_queue = list(enumerate(env.queue))
    indexed_queue.sort(key=lambda item: (item[1]["spec"].priority, -item[1]["wait"]))

    assigned_trains = set()
    for q_idx, item in indexed_queue:
        tr = item["spec"]
        for agent in free_agents:
            if actions[agent] == env.max_queue:
                p = env._platform_by_agent[agent]
                if env.is_compatible(p, tr):
                    actions[agent] = q_idx
                    assigned_trains.add(q_idx)
                    break
    return actions


# --- Baseline 3: Greedy Best-Fit Capacity Matcher ---
def greedy_best_fit_policy(env: RailwayTerminusEnv) -> Dict[str, int]:
    actions = {a: env.max_queue for a in env.agents}
    if not env.queue:
        return actions

    free_agents = [a for a in env.agents if env._is_free(a)]
    assigned_trains = set()

    for agent in free_agents:
        p = env._platform_by_agent[agent]
        best_q_idx = None
        best_waste = 999
        p_len = LEN_ORDER.get(p.length_class, 1)

        for q_idx, item in enumerate(env.queue):
            if q_idx in assigned_trains:
                continue
            tr = item["spec"]
            if env.is_compatible(p, tr):
                tr_len = LEN_ORDER.get(tr.length_class, 1)
                waste = p_len - tr_len  # 0 is exact match, >= 0 is valid
                if waste < best_waste:
                    best_waste = waste
                    best_q_idx = q_idx
                    if waste == 0:
                        break

        if best_q_idx is not None:
            actions[agent] = best_q_idx
            assigned_trains.add(best_q_idx)

    return actions


def run_benchmark_episode(env: RailwayTerminusEnv, policy_fn: Callable[[RailwayTerminusEnv, Optional[dict]], Dict[str, int]], model=None) -> dict:
    """Simulates an entire episode with the specified policy and gathers telemetry."""
    obs, infos = env.reset()
    start_time = time.time()
    max_wait = 0
    utilization_samples = []

    while env.agents:
        if model is not None:
            flat_obs = flatten_observations(obs, env.agents)
            action_vec, _ = model.predict(flat_obs, deterministic=True)
            raw_actions = split_actions(action_vec, env.agents)
            actions = coordinate_marl_actions(env, raw_actions)
        else:
            actions = policy_fn(env)

        # Track max wait in queue
        for item in env.queue:
            if item["wait"] > max_wait:
                max_wait = item["wait"]

        # Track instant platform utilization
        occ = sum(1 for a in env.possible_agents if env.platform_busy_until.get(a, -1) >= env.t)
        utilization_samples.append(occ / len(env.possible_agents))

        obs, rewards, terms, truncs, infos = env.step(actions)

    elapsed_wall = time.time() - start_time
    total_trains = len(env.scenario.trains)
    total_rules = env.rule_compliance_count + env.rule_violation_count
    rule_rate = round(100.0 * env.rule_compliance_count / max(1, total_rules), 1)
    avg_wait = round(env.total_wait / max(1, env.trains_served), 2)
    fallback_util = sum(utilization_samples) / max(1, len(utilization_samples))
    avg_util = round(100.0 * env.episode_metrics.get("platform_utilization", fallback_util), 1)

    return {
        "trains_served": env.trains_served,
        "total_trains": total_trains,
        "service_ratio": f"{round(100.0 * env.trains_served / max(1, total_trains), 1)}%",
        "avg_wait_ticks": avg_wait,
        "avg_wait_mins": round(avg_wait * 2.0, 1),  # 1 tick = 2 minutes
        "max_wait_mins": round(max_wait * 2.0, 1),
        "throat_conflicts": env.throat_conflicts,
        "invalid_actions": env.invalid_actions,
        "rule_compliance_pct": rule_rate,
        "yard_shunts": env.yard_shunts_completed,
        "platform_utilization_pct": avg_util,
        "sim_time_sec": round(elapsed_wall, 3),
    }


def mgr_chennai_central_disrupted_scenario(seed: int = 42):
    """Real MAS timetable under OHE platform closures and stochastic arrival delays."""
    import random
    rng = random.Random(seed)
    cfg = mgr_chennai_central_real_scenario(seed=seed)
    cfg.name = "mgr_chennai_central_disrupted"
    # Close 3 platforms during peak windows (2 main, 1 suburban)
    for pid, window in [(3, (150, 360)), (7, (240, 480)), (14, (200, 420))]:
        if pid < len(cfg.platforms):
            cfg.platforms[pid].closure_intervals.append(window)
    # Apply stochastic arrival delays (5-25 ticks = 10-50 mins) to 35% of Express trains
    for tr in cfg.trains:
        if tr.priority == 0 and rng.random() < 0.35:
            delay_ticks = rng.randint(5, 25)
            tr.scheduled_arrival += delay_ticks
            tr.arrival_delay = delay_ticks
            tr.delay_mins = delay_ticks * 2
            tr.unexpected = True
    cfg.trains.sort(key=lambda tr: (tr.scheduled_arrival, tr.id))
    cfg.horizon = max(tr.scheduled_arrival + tr.dwell_time for tr in cfg.trains) + 40
    return cfg


def run_benchmark(scenario_name: str = "mgr_chennai_central_real", seed: int = 42, model_path: Optional[str] = None):
    scenario_map = {
        "mgr_chennai_central_real": mgr_chennai_central_real_scenario,
        "mgr_chennai_central_disrupted": mgr_chennai_central_disrupted_scenario,
        "mgr_chennai_central": mgr_chennai_central_scenario,
        "default": default_scenario,
    }
    scen_fn = scenario_map.get(scenario_name, mgr_chennai_central_real_scenario)

    print(f"\n{'='*80}")
    print(f" RAILWAY TERMINAL MARL — BENCHMARK EVALUATION (Feature 2-C)")
    print(f" Scenario: {scenario_name} | Random Seed: {seed}")
    print(f"{'='*80}\n")

    bipartite_coordinator = BipartiteMatchingCoordinator()

    # Load MARL model if available
    marl_model = None
    if model_path and os.path.exists(model_path):
        from stable_baselines3 import PPO
        try:
            marl_model = PPO.load(model_path)
            print(f" Loaded trained MARL model from {model_path}")
        except Exception as e:
            print(f" Warning: Could not load MARL model: {e}")
    else:
        default_model = os.path.join(ROOT, "logs", "ppo_terminus.zip")
        if os.path.exists(default_model):
            from stable_baselines3 import PPO
            try:
                marl_model = PPO.load(default_model)
                print(f" Loaded default MARL model from {default_model}")
            except Exception as e:
                print(f" Warning: Could not load default model: {e}")

    methods = [
        ("FCFS (First-Come First-Served)", lambda env: fcfs_policy(env), None),
        ("Priority Dispatcher (IR Hierarchy)", lambda env: priority_policy(env), None),
        ("Greedy Best-Fit Matcher", lambda env: greedy_best_fit_policy(env), None),
        ("Bipartite Graph Matching (2-A)", lambda env: bipartite_coordinator.solve(env), None),
    ]

    if marl_model is not None:
        methods.append(("Coordinated MARL Policy (2-B)", None, marl_model))

    results = {}

    for name, policy_fn, model in methods:
        print(f"Evaluating {name}...", end=" ", flush=True)
        env = RailwayTerminusEnv(scenario=scen_fn(seed=seed))
        metrics = run_benchmark_episode(env, policy_fn, model=model)
        results[name] = metrics
        print("Done.")

    # Print Table
    header = f"{'Method':<36} | {'Served':<8} | {'Avg Wait':<10} | {'Max Wait':<9} | {'Throat Conf':<11} | {'Rule Comp':<9} | {'Util%':<6}"
    sep = "-" * len(header)
    print("\n" + sep)
    print(header)
    print(sep)

    for name, res in results.items():
        served_str = f"{res['trains_served']}/{res['total_trains']}"
        wait_str = f"{res['avg_wait_mins']}m"
        max_str = f"{res['max_wait_mins']}m"
        throat_str = f"{res['throat_conflicts']}"
        rule_str = f"{res['rule_compliance_pct']}%"
        util_str = f"{res['platform_utilization_pct']}%"
        print(f"{name:<36} | {served_str:<8} | {wait_str:<10} | {max_str:<9} | {throat_str:<11} | {rule_str:<9} | {util_str:<6}")
    print(sep + "\n")

    # Save to logs
    logs_dir = os.path.join(ROOT, "logs")
    os.makedirs(logs_dir, exist_ok=True)
    out_file = os.path.join(logs_dir, "benchmark_results.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump({
            "scenario": scenario_name,
            "seed": seed,
            "results": results
        }, f, indent=2)
    print(f"Benchmark results written to {out_file}\n")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Railway Terminal Rescheduling Benchmark")
    parser.add_argument("--scenario", default="mgr_chennai_central_real", choices=["mgr_chennai_central_real", "mgr_chennai_central_disrupted", "mgr_chennai_central", "default"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", type=str, default=None)
    args = parser.parse_args()

    run_benchmark(scenario_name=args.scenario, seed=args.seed, model_path=args.model)
