"""Concurrent Masked Independent PPO (fixes single-agent vacuum & unmasked actions in independent.py)."""
from __future__ import annotations

import os
from typing import Dict, List

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from env import RailwayTerminusEnv


class IndependentActorCritic(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, action_dim),
        )
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )


def train_concurrent_independent_ppo(
    scenario_factory,
    platform_ids: List[int],
    seed: int,
    total_timesteps: int,
    output_dir: str,
    device: str = "cpu",
    reward_mode: str = "shaped_v2",
    rollout_steps: int = 512,
):
    """Train N independent actor-critic policies concurrently in the same environment with action masking."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device_obj = torch.device(device)

    env = RailwayTerminusEnv(scenario=scenario_factory(seed), seed=seed, reward_mode=reward_mode)
    obs, _ = env.reset(seed=seed)
    agents = [f"platform_{pid}" for pid in platform_ids]
    obs_dim = env.observation_space(agents[0]).shape[0]
    action_dim = env.action_space(agents[0]).n

    policies = {a: IndependentActorCritic(obs_dim, action_dim).to(device_obj) for a in agents}
    optimizers = {a: torch.optim.Adam(policies[a].parameters(), lr=3e-4) for a in agents}

    step_count = 0
    episode_count = 0
    while step_count < total_timesteps:
        buf = {a: {"obs": [], "mask": [], "act": [], "lp": [], "rew": [], "val": [], "done": [], "nval": []} for a in agents}
        for _ in range(min(rollout_steps, total_timesteps - step_count)):
            action_dict = {}
            step_cache = {}
            for a in agents:
                o = obs[a]
                m = env.valid_action_mask(a)
                o_t = torch.as_tensor(o, dtype=torch.float32, device=device_obj)
                m_t = torch.as_tensor(m, dtype=torch.bool, device=device_obj)
                with torch.no_grad():
                    logits = policies[a].actor(o_t).masked_fill(~m_t, -1e8)
                    dist = Categorical(logits=logits)
                    act = dist.sample()
                    lp = dist.log_prob(act)
                    val = policies[a].critic(o_t).squeeze(-1)
                action_dict[a] = int(act.item())
                step_cache[a] = (o, m, int(act.item()), float(lp.item()), float(val.item()))

            next_obs, rewards, _, _, _ = env.step(action_dict)
            done = not env.agents
            for a in agents:
                o, m, act, lp, val = step_cache[a]
                if done:
                    nval = 0.0
                else:
                    with torch.no_grad():
                        nval = float(policies[a].critic(torch.as_tensor(next_obs[a], dtype=torch.float32, device=device_obj)).item())
                buf[a]["obs"].append(o)
                buf[a]["mask"].append(m)
                buf[a]["act"].append(act)
                buf[a]["lp"].append(lp)
                buf[a]["rew"].append(float(rewards.get(a, 0.0)))
                buf[a]["val"].append(val)
                buf[a]["done"].append(float(done))
                buf[a]["nval"].append(nval)
            step_count += 1
            if done:
                episode_count += 1
                reset_seed = seed + episode_count
                env = RailwayTerminusEnv(scenario=scenario_factory(reset_seed), seed=reset_seed, reward_mode=reward_mode)
                obs, _ = env.reset(seed=reset_seed)
            else:
                obs = next_obs

        for a in agents:
            rews = np.asarray(buf[a]["rew"], dtype=np.float32)
            vals = np.asarray(buf[a]["val"], dtype=np.float32)
            dones = np.asarray(buf[a]["done"], dtype=np.float32)
            nvals = np.asarray(buf[a]["nval"], dtype=np.float32)
            adv = np.zeros_like(rews)
            gae = 0.0
            for i in reversed(range(len(rews))):
                delta = rews[i] + 0.99 * nvals[i] * (1.0 - dones[i]) - vals[i]
                gae = delta + 0.95 * 0.99 * (1.0 - dones[i]) * gae
                adv[i] = gae
            ret = adv + vals
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)

            o_t = torch.as_tensor(np.asarray(buf[a]["obs"]), dtype=torch.float32, device=device_obj)
            m_t = torch.as_tensor(np.asarray(buf[a]["mask"]), dtype=torch.bool, device=device_obj)
            a_t = torch.as_tensor(np.asarray(buf[a]["act"]), dtype=torch.long, device=device_obj)
            old_lp_t = torch.as_tensor(np.asarray(buf[a]["lp"]), dtype=torch.float32, device=device_obj)
            adv_t = torch.as_tensor(adv, dtype=torch.float32, device=device_obj)
            ret_t = torch.as_tensor(ret, dtype=torch.float32, device=device_obj)

            for _ in range(4):
                logits = policies[a].actor(o_t).masked_fill(~m_t, -1e8)
                dist = Categorical(logits=logits)
                new_lp = dist.log_prob(a_t)
                ratio = torch.exp(new_lp - old_lp_t)
                surr1 = ratio * adv_t
                surr2 = torch.clamp(ratio, 0.8, 1.2) * adv_t
                loss = -torch.minimum(surr1, surr2).mean() + 0.5 * torch.nn.functional.mse_loss(policies[a].critic(o_t).squeeze(-1), ret_t) - 0.01 * dist.entropy().mean()
                optimizers[a].zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policies[a].parameters(), 0.5)
                optimizers[a].step()

    os.makedirs(output_dir, exist_ok=True)
    torch.save({a: policies[a].state_dict() for a in agents}, os.path.join(output_dir, "concurrent_ippo.pt"))
    env.close()
    return policies


def concurrent_ippo_actions(policies: Dict[str, IndependentActorCritic], env: RailwayTerminusEnv) -> Dict[str, int]:
    actions = {}
    for a in env.agents:
        pol = policies[a]
        device = next(pol.parameters()).device
        o_t = torch.as_tensor(env._observe(a), dtype=torch.float32, device=device)
        m_t = torch.as_tensor(env.valid_action_mask(a), dtype=torch.bool, device=device)
        with torch.no_grad():
            logits = pol.actor(o_t).masked_fill(~m_t, -1e8)
            actions[a] = int(logits.argmax().item())
    return actions
