from __future__ import annotations

from typing import Dict

from env.terminal_env import RailwayTerminusEnv
from env.config import LENGTH_CLASSES
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from env.allocation import maximum_weight_matching


HEURISTIC_ALGORITHMS = (
    "fcfs",
    "priority_first",
    "best_fit",
    "shortest_dwell",
    "lookahead_matching",
    "milp_assignment",
)


def _optimization_weights(env: RailwayTerminusEnv, lookahead: bool = False):
    free_agents = [
        agent for agent in env.agents
        if env._is_free(agent)
        and env.approach_busy_until.get(
            env._platform_by_agent[agent].approach_group, 0
        ) <= env.t
    ]
    weights = []
    for agent in free_agents:
        platform = env._platform_by_agent[agent]
        row = []
        for q_idx, item in enumerate(env.queue):
            train = item["spec"]
            if not env._is_compatible(platform, train):
                row.append(None)
                continue
            fit = 1.0 - 0.25 * (
                LENGTH_CLASSES.index(platform.length_class)
                - LENGTH_CLASSES.index(train.length_class)
            )
            weight = (
                (1.5 if train.priority == 0 else 1.0)
                + 0.8 * min(1.0, item["wait"] / 20.0)
                + fit
                - 0.05 * train.dwell_time
            )
            if lookahead:
                future = [
                    pending for pending in env.trains_pending[:8]
                    if env._is_compatible(platform, pending)
                ]
                weight += 0.15 * len(future) / max(1, len(env.trains_pending))
            row.append(weight)
        weights.append(row)
    return free_agents, weights


def _lookahead_actions(env: RailwayTerminusEnv) -> Dict[str, int]:
    actions = {agent: env.max_queue for agent in env.agents}
    free_agents, weights = _optimization_weights(env, lookahead=True)
    if not free_agents:
        return actions
    matched = maximum_weight_matching(weights)
    for free_index, queue_index in matched:
        actions[free_agents[free_index]] = queue_index
    return actions


def _milp_actions(env: RailwayTerminusEnv) -> Dict[str, int]:
    actions = {agent: env.max_queue for agent in env.agents}
    free_agents, weights = _optimization_weights(env, lookahead=False)
    platform_count = len(free_agents)
    queue_count = len(env.queue)
    if not platform_count or not queue_count:
        return actions
    variables = platform_count * queue_count
    objective = np.zeros(variables, dtype=np.float64)
    rows = []
    lower = []
    upper = []
    for platform_index in range(platform_count):
        row = np.zeros(variables)
        for queue_index in range(queue_count):
            variable = platform_index * queue_count + queue_index
            weight = weights[platform_index][queue_index]
            objective[variable] = -(weight if weight is not None else -1e6)
            row[variable] = 1.0
        rows.append(row)
        lower.append(-np.inf)
        upper.append(1.0)
    for queue_index in range(queue_count):
        row = np.zeros(variables)
        for platform_index in range(platform_count):
            variable = platform_index * queue_count + queue_index
            row[variable] = 1.0
        rows.append(row)
        lower.append(-np.inf)
        upper.append(1.0)
    constraints = LinearConstraint(
        np.asarray(rows),
        np.asarray(lower),
        np.asarray(upper),
    )
    result = milp(
        objective,
        integrality=np.ones(variables),
        bounds=Bounds(np.zeros(variables), np.ones(variables)),
        constraints=constraints,
    )
    if not result.success:
        return actions
    for platform_index in range(platform_count):
        for queue_index in range(queue_count):
            variable = platform_index * queue_count + queue_index
            if result.x[variable] > 0.5:
                actions[free_agents[platform_index]] = queue_index
                break
    return actions


def heuristic_actions(env: RailwayTerminusEnv, algorithm: str) -> Dict[str, int]:
    """Create simultaneous platform claims for a documented global heuristic."""
    if algorithm not in HEURISTIC_ALGORITHMS:
        raise ValueError(f"Unknown heuristic: {algorithm}")
    if algorithm == "lookahead_matching":
        return _lookahead_actions(env)
    if algorithm == "milp_assignment":
        return _milp_actions(env)
    actions = {agent: env.max_queue for agent in env.agents}
    free_agents = [agent for agent in env.agents if env._is_free(agent)]
    free_agents = [
        agent for agent in free_agents
        if env.approach_busy_until.get(
            env._platform_by_agent[agent].approach_group, 0
        ) <= env.t
    ]
    queued = list(range(len(env.queue)))

    def feasible_platforms(q_idx):
        train = env.queue[q_idx]["spec"]
        return [
            agent for agent in free_agents
            if env._is_compatible(env._platform_by_agent[agent], train)
        ]

    if algorithm == "fcfs":
        queued.sort(key=lambda i: (
            env.queue[i]["spec"].scheduled_arrival,
            env.queue[i]["spec"].id,
        ))
    elif algorithm == "priority_first":
        queued.sort(key=lambda i: (
            env.queue[i]["spec"].priority,
            -env.queue[i]["wait"],
            env.queue[i]["spec"].scheduled_arrival,
        ))
    elif algorithm == "best_fit":
        queued.sort(key=lambda i: (
            len(feasible_platforms(i)),
            -LENGTH_CLASSES.index(env.queue[i]["spec"].length_class),
            env.queue[i]["spec"].priority,
            -env.queue[i]["wait"],
            env.queue[i]["spec"].id,
        ))
    else:
        queued.sort(key=lambda i: (
            env.queue[i]["spec"].dwell_time,
            env.queue[i]["spec"].priority,
            -env.queue[i]["wait"],
            env.queue[i]["spec"].id,
        ))

    assigned_groups = set()
    assigned_trains = set()
    for q_idx in queued:
        if q_idx in assigned_trains:
            continue
        feasible = [
            agent for agent in free_agents
            if agent in feasible_platforms(q_idx)
            and env._platform_by_agent[agent].approach_group not in assigned_groups
        ]
        if not feasible:
            continue
        train = env.queue[q_idx]["spec"]
        chosen = min(
            feasible,
            key=lambda agent: (
                LENGTH_CLASSES.index(env._platform_by_agent[agent].length_class)
                - LENGTH_CLASSES.index(train.length_class),
                env._platform_by_agent[agent].id,
            ),
        )
        actions[chosen] = q_idx
        assigned_groups.add(env._platform_by_agent[chosen].approach_group)
        assigned_trains.add(q_idx)
        free_agents.remove(chosen)
    return actions
