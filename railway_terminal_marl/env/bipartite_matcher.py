"""
Bipartite Matching & Multi-Agent Coordination Module (Features 2-A & 2-B).

Models platform allocation as a Maximum Weight Bipartite Matching graph problem:
  - Node set U: Free platform agents (length, electrified, section, throat corridor).
  - Node set V: Waiting train queue (wait time, priority, length, section, required electrification).
  - Edges: Feasible compatibility links weighted by priority, wait urgency, length-fit efficiency,
           and throat corridor de-confliction.

Provides:
  1. `BipartiteMatchingCoordinator`: Solves maximum-weight bipartite matching between
     available platforms and queued trains to eliminate multi-agent bidding conflicts.
  2. `coordinate_marl_actions`: A centralized coordination layer that takes independent
     agent action proposals/Q-values and resolves joint conflicts cooperatively.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import numpy as np

try:
    from scipy.optimize import linear_sum_assignment
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

from .config import Platform, TrainSpec, length_ok, section_ok, LENGTH_CLASSES

LEN_ORDER = {c: i for i, c in enumerate(LENGTH_CLASSES)}


def compute_edge_weight(platform: Platform, train: TrainSpec, wait: int, throat_locked: bool) -> float:
    """
    Computes bipartite edge affinity weight between platform u and train v.
    Higher weight = better match.
    """
    # Base priority incentive: VIP / Special preemption (priority 0) gets highest urgency
    priority_weights = {0: 15.0, 1: 10.0, 2: 7.0, 3: 5.0}
    weight = priority_weights.get(train.priority, 5.0)

    # Wait time urgency: longer waiting trains get progressively higher weight
    weight += 0.8 * float(wait)

    # Length fit efficiency: prefer snug fit over wasting 24-coach berths on 12-coach trains
    pf_len = LEN_ORDER.get(platform.length_class, 1)
    tr_len = LEN_ORDER.get(train.length_class, 1)
    diff = pf_len - tr_len
    if diff == 0:
        weight += 3.0  # Exact fit
    elif diff == 1:
        weight += 1.0  # Acceptable slack
    elif diff >= 2:
        weight -= 1.5  # Capacity wastage penalty

    # Throat corridor interlocking penalty if currently locked
    if throat_locked:
        weight -= 2.0

    return weight


class BipartiteMatchingCoordinator:
    """
    Maximum-Weight Bipartite Graph Matcher for terminal platform allocation.
    """

    def __init__(self):
        pass

    def solve(self, env) -> Dict[str, int]:
        """
        Solves maximum weight bipartite matching for free platforms against waiting trains.
        Returns a dictionary mapping {agent_name: queue_index} (or max_queue for wait).
        """
        actions = {agent: env.max_queue for agent in env.agents}

        # Identify free platforms
        free_agents = [agent for agent in env.agents if env._is_free(agent)]
        if not free_agents or not env.queue:
            return actions

        n_pfs = len(free_agents)
        n_trains = len(env.queue)

        # Build cost / weight matrix (size n_pfs x n_trains)
        # Using negative weights for linear_sum_assignment (min-cost matching)
        cost_matrix = np.full((n_pfs, n_trains), 1e6, dtype=np.float64)

        has_suburban = any(getattr(p, "section", "") == "suburban" for p in env.scenario.platforms)

        for i, agent in enumerate(free_agents):
            platform = env._platform_by_agent[agent]
            corridor = env.get_throat_corridor(platform.id)
            throat_locked = env.throat_locked_until.get(corridor, -1) >= env.t

            for j, item in enumerate(env.queue):
                train: TrainSpec = item["spec"]
                wait = item["wait"]

                # Hard constraints
                if not length_ok(platform.length_class, train.length_class):
                    continue
                if train.electrified_required and not platform.electrified:
                    continue
                if not section_ok(platform.section, train.section, has_suburban):
                    continue

                # Feasible edge
                w = compute_edge_weight(platform, train, wait, throat_locked)
                cost_matrix[i, j] = -w

        if HAS_SCIPY:
            row_ind, col_ind = linear_sum_assignment(cost_matrix)
            for r, c in zip(row_ind, col_ind):
                if cost_matrix[r, c] < 5e5:  # Valid matched edge
                    agent = free_agents[r]
                    actions[agent] = int(c)
        else:
            # Fallback greedy maximum-weight bipartite matching
            matched_trains = set()
            edges = []
            for i in range(n_pfs):
                for j in range(n_trains):
                    if cost_matrix[i, j] < 5e5:
                        edges.append(( -cost_matrix[i, j], i, j ))
            edges.sort(key=lambda x: x[0], reverse=True)

            matched_agents = set()
            for w, r, c in edges:
                if r not in matched_agents and c not in matched_trains:
                    matched_agents.add(r)
                    matched_trains.add(c)
                    actions[free_agents[r]] = int(c)

        return actions


def coordinate_marl_actions(env, raw_actions: Dict[str, int]) -> Dict[str, int]:
    """
    Feature 2-B: Multi-Agent Coordination Layer (Decentralized Actors + Centralized Coordinator).
    Takes decentralized action bids from each platform agent and resolves conflicting claims
    using bipartite compatibility and priority arbitration.
    """
    coordinated = {a: env.max_queue for a in env.agents}
    has_suburban = any(getattr(p, "section", "") == "suburban" for p in env.scenario.platforms)

    # 1. Group claims by requested train index
    claims: Dict[int, List[str]] = {}
    for agent, act in raw_actions.items():
        if not env._is_free(agent):
            continue
        if act == env.max_queue or act >= len(env.queue):
            continue
        p = env._platform_by_agent[agent]
        tr = env.queue[act]["spec"]
        if env.is_compatible(p, tr):
            claims.setdefault(act, []).append(agent)

    assigned_trains = set()
    assigned_agents = set()

    # 2. Resolve claims with multi-agent coordination
    # For uncontested claims, allocate directly
    for q_idx, claimants in claims.items():
        if len(claimants) == 1:
            agent = claimants[0]
            coordinated[agent] = q_idx
            assigned_trains.add(q_idx)
            assigned_agents.add(agent)

    # For contested claims, pick the agent with optimal length match and throat clearance
    for q_idx, claimants in claims.items():
        if len(claimants) > 1:
            tr = env.queue[q_idx]["spec"]
            def score_agent(ag):
                p = env._platform_by_agent[ag]
                corridor = env.get_throat_corridor(p.id)
                throat_free = 1.0 if env.throat_locked_until.get(corridor, -1) < env.t else 0.0
                fit = 1.0 if p.length_class == tr.length_class else 0.5
                return (throat_free, fit, -p.id)

            winner = max(claimants, key=score_agent)
            coordinated[winner] = q_idx
            assigned_trains.add(q_idx)
            assigned_agents.add(winner)

    # 3. For any remaining free agents whose bids were preempted or no-ops,
    # find earliest compatible unassigned train
    unassigned_free = [a for a in env.agents if env._is_free(a) and a not in assigned_agents]
    for agent in unassigned_free:
        p = env._platform_by_agent[agent]
        for q_idx, row in enumerate(env.queue):
            if q_idx not in assigned_trains and env.is_compatible(p, row["spec"]):
                coordinated[agent] = q_idx
                assigned_trains.add(q_idx)
                assigned_agents.add(agent)
                break

    return coordinated
