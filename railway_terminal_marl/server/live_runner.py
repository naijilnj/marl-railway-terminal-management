"""
LiveRunner: runs the actual trained PPO policy against the actual
RailwayTerminusEnv, forever, in a background thread. This is the "real
program" the UI connects to — not a canned replay. Episodes auto-reset
with a fresh random schedule (new seed) when they end, so the control
room keeps running indefinitely instead of stopping after one fixed run.
"""
from __future__ import annotations

import os
import sys
import threading
import time
from collections import deque

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# Backwards compatibility: models serialized with NumPy >= 2.0 reference 'numpy._core',
# which raises ModuleNotFoundError when loaded in NumPy 1.x environments.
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

from stable_baselines3 import PPO

from env import RailwayTerminusEnv, default_scenario, mgr_chennai_central_scenario, mgr_chennai_central_real_scenario, coordinate_marl_actions, TrainSpec
from env.live_ntes_adapter import LiveNTESAdapter
from env.multiagent_adapter import flatten_observations, split_actions


class LiveRunner:
    def __init__(self, model_path: str, steps_per_sec: float = 3.0, event_log_size: int = 40, scenario_name: str = "mgr_chennai_central_real"):
        self.model = PPO.load(model_path)
        self.steps_per_sec = steps_per_sec
        self.scenario_name = scenario_name
        self.ntes_adapter = LiveNTESAdapter()
        self.apply_live_delays = True
        self._lock = threading.Lock()

        self._events = deque(maxlen=event_log_size)
        self._seed = 0
        self._current_seed = 0
        self._episodes_completed = 0
        self._cumulative_served = 0
        self._cumulative_wait = 0.0
        self._cumulative_conflicts = 0
        self._cumulative_invalid = 0
        self._tick = 0
        self._running = False
        self._env = None
        self._obs = None
        self._episode_wait_total = 0.0
        self._episode_served = 0
        self._episode_conflicts = 0
        self._episode_invalid = 0
        self._episode_index = 0

    def start(self):
        if self._running:
            return
        self._running = True
        self._reset_episode()
        t = threading.Thread(target=self._loop, daemon=True)
        t.start()

    def stop(self):
        self._running = False

    def _reset_episode(self):
        self._current_seed = self._seed
        if self.scenario_name == "mgr_chennai_central_real":
            scenario = mgr_chennai_central_real_scenario(seed=self._current_seed)
            if self.apply_live_delays:
                self.ntes_adapter.fetch_live_station_arrivals()
                for tr in scenario.trains:
                    if tr.section == "main":
                        delay = self.ntes_adapter.get_delay_for_train(tr.label)
                        tr.delay_mins = delay
                        tr.scheduled_arrival += (delay // 2)
                scenario.trains.sort(key=lambda t: t.scheduled_arrival)
                scenario.horizon = max(tr.scheduled_arrival + tr.dwell_time for tr in scenario.trains) + 30
        elif self.scenario_name == "default":
            scenario = default_scenario(seed=self._current_seed)
        else:
            scenario = mgr_chennai_central_scenario(seed=self._current_seed)

        self._seed += 1
        self._episode_index = self._episodes_completed + 1
        self._env = RailwayTerminusEnv(scenario=scenario)
        self._obs, _ = self._env.reset()
        self._episode_wait_total = 0.0
        self._episode_served = 0
        self._episode_conflicts = 0
        self._episode_invalid = 0

    def _loop(self):
        while self._running:
            start = time.time()
            self._step()
            elapsed = time.time() - start
            time.sleep(max(0.0, (1.0 / self.steps_per_sec) - elapsed))

    def _filter_actions(self, env, actions: dict) -> dict:
        return coordinate_marl_actions(env, actions)

    def _step(self):
        env = self._env
        flat_obs = flatten_observations(self._obs, env.agents)
        action_vec, _ = self.model.predict(flat_obs, deterministic=True)
        actions = split_actions(action_vec, env.agents)
        actions = self._filter_actions(env, actions)
        prev_events_len = len(env.events)
        obs, rewards, terms, truncs, infos = env.step(actions)
        self._obs = obs
        self._tick += 1

        with self._lock:
            for ev in env.events[prev_events_len:]:
                ev = dict(ev)
                ev["tick"] = self._tick
                self._events.append(ev)
                if ev["type"] == "allocate":
                    self._episode_wait_total += ev["wait"]
                    self._episode_served += 1
                elif ev["type"] == "conflict":
                    self._episode_conflicts += 1

        done = not env.agents
        if done:
            with self._lock:
                self._episodes_completed += 1
                self._cumulative_served += self._episode_served
                self._cumulative_wait += self._episode_wait_total
                self._cumulative_conflicts += self._episode_conflicts
                self._cumulative_invalid += env.invalid_actions
            self._reset_episode()

    def snapshot(self) -> dict:
        with self._lock:
            env = self._env
            if env is None:
                return {
                    "tick": 0,
                    "episode": 0,
                    "t_in_episode": 0,
                    "horizon": 0,
                    "platforms": [],
                    "queue": [],
                    "train_lifecycle": [],
                    "approach_groups": {},
                    "events": [],
                    "recent_allocations": [],
                    "recent_conflicts": [],
                    "next_arrivals": [],
                    "kpis": {
                        "episode_avg_wait": 0.0,
                        "all_time_avg_wait": 0.0,
                        "episode_served": 0,
                        "all_time_served": 0,
                        "episode_conflicts": 0,
                        "all_time_conflicts": 0,
                        "episode_invalid": 0,
                        "all_time_invalid": 0,
                        "episodes_completed": 0,
                        "waiting_now": 0,
                    },
                    "utilization": {"overall": 0.0, "main": 0.0, "suburban": 0.0},
                    "system": {
                        "running": False,
                        "steps_per_sec": self.steps_per_sec,
                        "seed": self._current_seed,
                        "episodes_completed": 0,
                        "episode_index": 0,
                    },
                }

            latest_allocations = {}
            for ev in env.events:
                if ev["type"] == "allocate":
                    latest_allocations[ev["platform"]] = ev

            platforms = []
            occ_by_platform = {}
            for p in env.scenario.platforms:
                ev = latest_allocations.get(p.id)
                if ev is not None:
                    end_t = ev["t"] + ev["dwell"]
                    if env.t < end_t:
                        occ_by_platform[p.id] = {**ev, "end_t": end_t}

            for p in env.scenario.platforms:
                occ = occ_by_platform.get(p.id)
                platforms.append({
                    "id": p.id, "label": p.label, "section": p.section,
                    "length_class": p.length_class, "electrified": p.electrified,
                    "compatible_categories": p.compatible_categories,
                    "approach_group": p.approach_group,
                    "closure_intervals": p.closure_intervals,
                    "ready_at": self._env.platform_ready_at.get(f"platform_{p.id}", 0),
                    "maintenance": (f"platform_{p.id}" in env.maintenance_blocks),
                    "occupied": bool(occ),
                    "occupant": None if not occ else {
                        "train_label": occ["train_label"], "category": occ["category"],
                        "remaining": max(0, occ["end_t"] - env.t), "dwell": occ["dwell"],
                        "wait": occ["wait"],
                        "priority": occ["priority"],
                        "delay_mins": occ.get("delay_mins", 0),
                    },

                })

            queue = [{
                "train_id": row["spec"].id,
                "train_label": row["spec"].label,
                "category": row["spec"].category,
                "section": row["spec"].section,
                "wait": row["wait"],
                "length_class": row["spec"].length_class,
                "priority": row["spec"].priority,
                "electrified_required": row["spec"].electrified_required,
                "delay_mins": getattr(row["spec"], "delay_mins", 0),
            } for row in env.queue]

            next_arrivals = [{
                "train_id": spec.id,
                "train_label": spec.label,
                "category": spec.category,
                "section": spec.section,
                "arrival_in": max(0, spec.scheduled_arrival - env.t),
                "scheduled_arrival": spec.scheduled_arrival,
                "length_class": spec.length_class,
                "priority": spec.priority,
                "delay_mins": getattr(spec, "delay_mins", 0),
            } for spec in env.trains_pending[:8]]


            recent_allocations = [ev for ev in env.events if ev["type"] == "allocate"][-8:]
            recent_conflicts = [ev for ev in env.events if ev["type"] == "conflict"][-8:]

            main_platforms = [p for p in platforms if p["section"] == "main"]
            suburban_platforms = [p for p in platforms if p["section"] == "suburban"]
            main_util = (sum(1 for p in main_platforms if p["occupied"]) / len(main_platforms)) if main_platforms else 0.0
            suburban_util = (sum(1 for p in suburban_platforms if p["occupied"]) / len(suburban_platforms)) if suburban_platforms else 0.0
            overall_util = (sum(1 for p in platforms if p["occupied"]) / len(platforms)) if platforms else 0.0
            elapsed = max(1, env.t)
            occupied_so_far = sum(
                max(0, min(end, env.t) - start)
                for _, start, end in env.occupancy_intervals
            )
            time_average_util = (
                occupied_so_far / (len(platforms) * elapsed) if platforms else 0.0
            )

            ep_avg_wait = (self._episode_wait_total / self._episode_served) if self._episode_served else 0.0
            all_time_served = self._cumulative_served + self._episode_served
            all_time_wait = self._cumulative_wait + self._episode_wait_total
            all_time_avg_wait = (all_time_wait / all_time_served) if all_time_served else 0.0
            total_rules = env.rule_compliance_count + env.rule_violation_count
            rule_rate = round(100.0 * env.rule_compliance_count / max(1, total_rules), 1)

            return {
                "tick": self._tick,
                "episode": self._episode_index,
                "t_in_episode": env.t,
                "horizon": env.scenario.horizon,
                "platforms": platforms,
                "queue": queue,
                "events": list(self._events)[-20:],
                "recent_allocations": recent_allocations,
                "recent_conflicts": recent_conflicts,
                "next_arrivals": next_arrivals,
                "kpis": {
                    "episode_avg_wait": round(ep_avg_wait, 2),
                    "all_time_avg_wait": round(all_time_avg_wait, 2),
                    "episode_served": self._episode_served,
                    "all_time_served": all_time_served,
                    "episode_conflicts": self._episode_conflicts,
                    "all_time_conflicts": self._cumulative_conflicts + self._episode_conflicts,
                    "episode_invalid": env.invalid_actions,
                    "all_time_invalid": self._cumulative_invalid + env.invalid_actions,
                    "throat_conflicts": env.throat_conflicts,
                    "rule_compliance_rate": rule_rate,
                    "rule_violations": list(env.rule_violations)[-5:],
                    "yard_occupancy": len(env.yard_rakes),
                    "yard_shunts": env.yard_shunts_completed,
                    "episodes_completed": self._episodes_completed,
                    "waiting_now": len(env.queue),
                    "time_average_utilization": round(time_average_util, 3),
                },
                "yard": {
                    "capacity": 12,
                    "occupancy": len(env.yard_rakes),
                    "rakes": list(env.yard_rakes)[-8:],
                    "shunts_completed": env.yard_shunts_completed,
                },
                "interlocking": {
                    "corridors": {
                        "North (PF 1-6)": "LOCKED" if env.throat_locked_until.get("throat_north", -1) >= env.t else "CLEAR",
                        "South (PF 7-12)": "LOCKED" if env.throat_locked_until.get("throat_south", -1) >= env.t else "CLEAR",
                        "Suburban (PF 13-17)": "LOCKED" if env.throat_locked_until.get("throat_suburban", -1) >= env.t else "CLEAR",
                    },
                    "throat_conflicts": env.throat_conflicts,
                },
                "maintenance_blocks": [int(a.split("_")[1]) for a in env.maintenance_blocks],
                "utilization": {
                    "overall": round(overall_util, 3),
                    "main": round(main_util, 3),
                    "suburban": round(suburban_util, 3),
                    "time_average": round(time_average_util, 3),
                },
                "telemetry": self.ntes_adapter.get_telemetry_status(),
                "train_lifecycle": [
                    {
                        "train_id": train.id,
                        "label": train.label,
                        "status": env.train_states[train.id],
                    }
                    for train in env.scenario.trains
                ],
                "approach_groups": dict(env.approach_busy_until),
                "system": {
                    "running": self._running,
                    "steps_per_sec": self.steps_per_sec,
                    "seed": self._current_seed,
                    "episodes_completed": self._episodes_completed,
                    "episode_index": self._episode_index,
                },
            }

    def set_telemetry_api_key(self, api_key: str):
        with self._lock:
            self.ntes_adapter.set_api_key(api_key)
            self.ntes_adapter.fetch_live_station_arrivals(force_refresh=True)

    def refresh_telemetry(self):
        with self._lock:
            self.ntes_adapter.fetch_live_station_arrivals(force_refresh=True)

    def get_telemetry_status(self) -> dict:
        with self._lock:
            return self.ntes_adapter.get_telemetry_status()

    def set_maintenance_block(self, platform_id: int, enabled: bool):
        with self._lock:
            if self._env:
                self._env.set_maintenance_block(platform_id, enabled)

    def inject_train(self, label: str = "VIP Special", category: str = "Premium", priority: int = 0, length_class: str = "short", dwell: int = 25, section: str = "main"):
        with self._lock:
            if self._env:
                spec = TrainSpec(
                    id=9000 + len(self._env.events),
                    scheduled_arrival=self._env.t,
                    dwell_time=dwell,
                    length_class=length_class,
                    electrified_required=True,
                    priority=priority,
                    label=label,
                    category=category,
                    section=section
                )
                self._env.inject_train(spec)

    def set_speed(self, steps_per_sec: float):
        with self._lock:
            self.steps_per_sec = max(0.5, min(20.0, float(steps_per_sec)))

