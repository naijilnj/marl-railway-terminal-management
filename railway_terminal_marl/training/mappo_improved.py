"""Improved MAPPO with running obs normalization, approach-state features, shaped reward, and ablation toggles."""
from __future__ import annotations

import json
import os
from typing import Dict, List, Optional

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from env import RailwayTerminusEnv


class RunningMeanStd:
    """Welford online mean/variance tracker for observation normalization."""

    def __init__(self, shape: tuple[int, ...], epsilon: float = 1e-4):
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = epsilon

    def update(self, x: np.ndarray):
        x = np.asarray(x, dtype=np.float64)
        if x.ndim == 1:
            x = x[None, :]
        batch_mean = np.mean(x, axis=0)
        batch_var = np.var(x, axis=0)
        batch_count = x.shape[0]
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * (batch_count / tot_count)
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + np.square(delta) * (self.count * batch_count / tot_count)
        self.mean = new_mean
        self.var = np.maximum(m2 / tot_count, 1e-6)
        self.count = tot_count

    def normalize(self, x: np.ndarray, clip: float = 10.0) -> np.ndarray:
        normed = (x - self.mean) / np.sqrt(self.var + 1e-8)
        return np.clip(normed, -clip, clip).astype(np.float32)

    def state_dict(self) -> dict:
        return {"mean": self.mean.tolist(), "var": self.var.tolist(), "count": float(self.count)}

    @classmethod
    def from_state_dict(cls, d: dict) -> "RunningMeanStd":
        mean = np.asarray(d["mean"], dtype=np.float64)
        obj = cls(mean.shape)
        obj.mean = mean
        obj.var = np.asarray(d["var"], dtype=np.float64)
        obj.count = float(d["count"])
        return obj


class ImprovedMAPPOPolicy(nn.Module):
    """Decentralized parameter-shared actor + centralized global-state critic."""

    def __init__(self, local_dim: int, global_dim: int, action_dim: int):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(local_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
            nn.Linear(128, action_dim),
        )
        self.critic = nn.Sequential(
            nn.Linear(global_dim, 256),
            nn.Tanh(),
            nn.Linear(256, 128),
            nn.Tanh(),
            nn.Linear(128, 1),
        )


def build_local_obs(
    env: RailwayTerminusEnv,
    observations: Dict[str, np.ndarray],
    agents: List[str],
    use_extra_features: bool = True,
) -> np.ndarray:
    denom = max(1, len(agents) - 1)
    rows = []
    for idx, agent in enumerate(agents):
        base = observations[agent]
        if use_extra_features:
            p = env._platform_by_agent[agent]
            app_busy = max(0, env.approach_busy_until.get(p.approach_group, 0) - env.t)
            app_frac = min(1.0, app_busy / 5.0)
            is_closed = 1.0 if any(s <= env.t < e for s, e in p.closure_intervals) else 0.0
            extra = np.array([idx / denom, app_frac, is_closed], dtype=np.float32)
        else:
            extra = np.array([idx / denom], dtype=np.float32)
        rows.append(np.concatenate([base, extra]).astype(np.float32))
    return np.stack(rows)


def train_improved_mappo(
    scenario_factory,
    platform_ids: List[int],
    seed: int,
    total_timesteps: int,
    output_path: str,
    device: str = "cpu",
    reward_mode: str = "shaped_v2",
    use_action_mask: bool = True,
    normalize_obs: bool = True,
    use_extra_features: bool = True,
    training_coordination: str = "lowest_id",
    rollout_steps: int = 512,
    update_epochs: int = 6,
    minibatch_size: int = 128,
    lr: float = 3e-4,
    ent_coef: float = 0.01,
    log_path: Optional[str] = None,
    val_scenario_factory=None,
    val_interval_updates: int = 10,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device_obj = torch.device(device if device != "auto" else "cuda" if torch.cuda.is_available() else "cpu")

    env = RailwayTerminusEnv(
        scenario=scenario_factory(seed),
        seed=seed,
        coordination=training_coordination,
        reward_mode=reward_mode,
    )
    observations, _ = env.reset(seed=seed)
    agents = [f"platform_{pid}" for pid in platform_ids]

    sample_local = build_local_obs(env, observations, agents, use_extra_features=use_extra_features)
    local_dim = sample_local.shape[1]
    global_dim = local_dim * len(agents)
    action_dim = env.action_space(agents[0]).n

    policy = ImprovedMAPPOPolicy(local_dim, global_dim, action_dim).to(device_obj)
    optimizer = torch.optim.Adam(policy.parameters(), lr=lr)
    local_rms = RunningMeanStd((local_dim,)) if normalize_obs else None
    global_rms = RunningMeanStd((global_dim,)) if normalize_obs else None

    if log_path:
        os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
        open(log_path, "w", encoding="utf-8").close()

    step_count = 0
    episode_count = 0
    total_updates = max(1, (total_timesteps + rollout_steps - 1) // rollout_steps)
    update_idx = 0
    best_val_score = -1e9
    best_state_dict = None
    best_local_rms = None
    best_global_rms = None

    while step_count < total_timesteps:
        # Linear LR decay
        frac = 1.0 - (update_idx / total_updates)
        for pg in optimizer.param_groups:
            pg["lr"] = max(1e-5, lr * frac)
        update_idx += 1

        local_rollout, global_rollout, mask_rollout = [], [], []
        action_rollout, log_prob_rollout, reward_rollout = [], [], []
        value_rollout, done_rollout, next_value_rollout = [], [], []

        steps_this_batch = min(rollout_steps, total_timesteps - step_count)
        for _ in range(steps_this_batch):
            raw_local = build_local_obs(env, observations, agents, use_extra_features=use_extra_features)
            raw_global = raw_local.reshape(-1)
            if local_rms is not None:
                local_rms.update(raw_local)
                global_rms.update(raw_global)
                local = local_rms.normalize(raw_local)
                global_state = global_rms.normalize(raw_global)
            else:
                local = raw_local
                global_state = raw_global

            if use_action_mask:
                masks = np.stack([env.valid_action_mask(a) for a in agents])
            else:
                masks = np.ones((len(agents), action_dim), dtype=bool)

            local_t = torch.as_tensor(local, dtype=torch.float32, device=device_obj)
            global_t = torch.as_tensor(global_state, dtype=torch.float32, device=device_obj)
            mask_t = torch.as_tensor(masks, dtype=torch.bool, device=device_obj)

            with torch.no_grad():
                logits = policy.actor(local_t).masked_fill(~mask_t, -1e8)
                dist = Categorical(logits=logits)
                sampled = dist.sample()
                old_lp = dist.log_prob(sampled)
                val = policy.critic(global_t).squeeze(-1)

            action_dict = {a: int(act) for a, act in zip(agents, sampled.cpu().tolist())}
            next_obs, rewards, _, _, _ = env.step(action_dict)
            done = not env.agents
            team_reward = float(sum(rewards.values()) / max(1, len(rewards)))

            if done:
                next_value = 0.0
            else:
                raw_next_local = build_local_obs(env, next_obs, agents, use_extra_features=use_extra_features)
                raw_next_global = raw_next_local.reshape(-1)
                next_global = global_rms.normalize(raw_next_global) if global_rms is not None else raw_next_global
                with torch.no_grad():
                    next_value = float(
                        policy.critic(torch.as_tensor(next_global, dtype=torch.float32, device=device_obj)).item()
                    )

            local_rollout.append(local)
            global_rollout.append(global_state)
            mask_rollout.append(masks)
            action_rollout.append(sampled.cpu().numpy())
            log_prob_rollout.append(old_lp.cpu().numpy())
            reward_rollout.append(team_reward)
            value_rollout.append(float(val.item()))
            done_rollout.append(float(done))
            next_value_rollout.append(next_value)
            step_count += 1

            if done:
                episode_count += 1
                if log_path and env.episode_metrics:
                    row = dict(env.episode_metrics)
                    row["episode"] = episode_count
                    row["global_step"] = step_count
                    with open(log_path, "a", encoding="utf-8") as lf:
                        lf.write(json.dumps(row) + "\n")
                reset_seed = seed + episode_count
                env = RailwayTerminusEnv(
                    scenario=scenario_factory(reset_seed),
                    seed=reset_seed,
                    coordination=training_coordination,
                    reward_mode=reward_mode,
                )
                observations, _ = env.reset(seed=reset_seed)
            else:
                observations = next_obs

        rewards_arr = np.asarray(reward_rollout, dtype=np.float32)
        values_arr = np.asarray(value_rollout, dtype=np.float32)
        dones_arr = np.asarray(done_rollout, dtype=np.float32)
        next_vals_arr = np.asarray(next_value_rollout, dtype=np.float32)

        advantages = np.zeros_like(rewards_arr)
        gae = 0.0
        for idx in reversed(range(len(rewards_arr))):
            delta = rewards_arr[idx] + 0.99 * next_vals_arr[idx] * (1.0 - dones_arr[idx]) - values_arr[idx]
            gae = delta + 0.95 * 0.99 * (1.0 - dones_arr[idx]) * gae
            advantages[idx] = gae
        returns = advantages + values_arr
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        local_t = torch.as_tensor(np.asarray(local_rollout), dtype=torch.float32, device=device_obj)
        global_t = torch.as_tensor(np.asarray(global_rollout), dtype=torch.float32, device=device_obj)
        mask_t = torch.as_tensor(np.asarray(mask_rollout), dtype=torch.bool, device=device_obj)
        action_t = torch.as_tensor(np.asarray(action_rollout), dtype=torch.long, device=device_obj)
        old_lp_t = torch.as_tensor(np.asarray(log_prob_rollout), dtype=torch.float32, device=device_obj)
        adv_t = torch.as_tensor(advantages, dtype=torch.float32, device=device_obj).unsqueeze(1).expand(-1, len(agents))
        ret_t = torch.as_tensor(returns, dtype=torch.float32, device=device_obj)

        n_samples = len(rewards_arr)
        for _ in range(update_epochs):
            perm = torch.randperm(n_samples, device=device_obj)
            for start in range(0, n_samples, minibatch_size):
                b = perm[start:start + minibatch_size]
                logits = policy.actor(local_t[b]).masked_fill(~mask_t[b], -1e8)
                dist = Categorical(logits=logits)
                new_lp = dist.log_prob(action_t[b])
                ratio = torch.exp(new_lp - old_lp_t[b])
                b_adv = adv_t[b]
                surr1 = ratio * b_adv
                surr2 = torch.clamp(ratio, 0.8, 1.2) * b_adv
                actor_loss = -torch.minimum(surr1, surr2).mean()
                pred_val = policy.critic(global_t[b]).squeeze(-1)
                critic_loss = torch.nn.functional.mse_loss(pred_val, ret_t[b])
                entropy = dist.entropy().mean()
                loss = actor_loss + 0.5 * critic_loss - ent_coef * entropy
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                optimizer.step()

        if val_scenario_factory is not None and (update_idx % val_interval_updates == 0 or step_count >= total_timesteps):
            policy.eval()
            val_env = RailwayTerminusEnv(scenario=val_scenario_factory(9000 + seed), seed=9000 + seed, coordination=training_coordination, reward_mode=reward_mode)
            val_obs, _ = val_env.reset(seed=9000 + seed)
            while val_env.agents:
                raw_vl = build_local_obs(val_env, val_obs, val_env.agents, use_extra_features=use_extra_features)
                vl = local_rms.normalize(raw_vl) if local_rms is not None else raw_vl
                vm = np.stack([val_env.valid_action_mask(a) for a in val_env.agents]) if use_action_mask else np.ones((len(val_env.agents), action_dim), dtype=bool)
                with torch.no_grad():
                    vlogits = policy.actor(torch.as_tensor(vl, dtype=torch.float32, device=device_obj))
                    vchosen = vlogits.masked_fill(~torch.as_tensor(vm, dtype=torch.bool, device=device_obj), -1e8).argmax(dim=-1).tolist()
                val_obs, _, _, _, _ = val_env.step({a: int(act) for a, act in zip(val_env.agents, vchosen)})
            vm_dict = val_env.episode_metrics
            score = float(vm_dict.get("service_completion_percentage", 0.0)) - 0.1 * float(vm_dict.get("avg_wait", 0.0))
            if score > best_val_score:
                best_val_score = score
                best_state_dict = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}
                best_local_rms = local_rms.state_dict() if local_rms is not None else None
                best_global_rms = global_rms.state_dict() if global_rms is not None else None
            policy.train()

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    checkpoint = {
        "state_dict": best_state_dict if best_state_dict is not None else policy.state_dict(),
        "local_dim": local_dim,
        "global_dim": global_dim,
        "action_dim": action_dim,
        "platform_ids": platform_ids,
        "use_action_mask": use_action_mask,
        "use_extra_features": use_extra_features,
        "reward_mode": reward_mode,
        "local_rms": best_local_rms if best_state_dict is not None else (local_rms.state_dict() if local_rms is not None else None),
        "global_rms": best_global_rms if best_state_dict is not None else (global_rms.state_dict() if global_rms is not None else None),
        "best_val_score": best_val_score if best_state_dict is not None else None,
    }
    torch.save(checkpoint, output_path)
    env.close()
    return checkpoint


def load_improved_mappo(path: str, device: str = "cpu") -> dict:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    policy = ImprovedMAPPOPolicy(ckpt["local_dim"], ckpt["global_dim"], ckpt["action_dim"]).to(device)
    policy.load_state_dict(ckpt["state_dict"])
    policy.eval()
    ckpt["policy"] = policy
    if ckpt.get("local_rms"):
        ckpt["local_rms_obj"] = RunningMeanStd.from_state_dict(ckpt["local_rms"])
    else:
        ckpt["local_rms_obj"] = None
    return ckpt


def improved_mappo_actions(ckpt: dict, env: RailwayTerminusEnv) -> Dict[str, int]:
    policy = ckpt["policy"]
    obs_map = {a: env._observe(a) for a in env.agents}
    raw_local = build_local_obs(env, obs_map, env.agents, use_extra_features=ckpt.get("use_extra_features", True))
    rms = ckpt.get("local_rms_obj")
    local = rms.normalize(raw_local) if rms is not None else raw_local

    if ckpt.get("use_action_mask", True):
        masks = np.stack([env.valid_action_mask(a) for a in env.agents])
    else:
        masks = np.ones((len(env.agents), ckpt["action_dim"]), dtype=bool)

    with torch.no_grad():
        device = next(policy.parameters()).device
        logits = policy.actor(torch.as_tensor(local, dtype=torch.float32, device=device))
        mask_t = torch.as_tensor(masks, dtype=torch.bool, device=device)
        chosen = logits.masked_fill(~mask_t, -1e8).argmax(dim=-1).tolist()
    return {a: int(act) for a, act in zip(env.agents, chosen)}
