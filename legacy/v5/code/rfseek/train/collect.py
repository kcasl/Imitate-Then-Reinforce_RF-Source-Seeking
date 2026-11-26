from __future__ import annotations

import math

import numpy as np
import torch

from adwa_env import ADWANavigationEnv, pack_action, unpack_action
from rfseek.losses.imitation import ILLossWeights, imitation_loss


def expert_theta_go_stop(action: np.ndarray) -> tuple[float, float, float]:
    heading, go, stop = unpack_action(action)
    theta = float(math.atan2(float(heading[1]), float(heading[0])))
    return theta, 1.0 if go else 0.0, 1.0 if stop else 0.0


def collect_dagger_episodes(policy, env, device, rng, beta: float, n_episodes: int,
                            buffer, stop_dwell: int = 4):
    successes = 0
    n_steps = 0
    reached = []
    for _ in range(n_episodes):
        observation = env.reset(split="train")
        hidden = policy.blank_memory(device)
        episode_start = True
        done = False
        obs_ep, th_ep, go_ep, st_ep = [], [], [], []
        info = {"reached": False}
        dwell = 0
        while not done:
            expert = env.expert_action()
            theta_e, go_e, stop_e = expert_theta_go_stop(expert)
            obs_t = torch.as_tensor(observation, device=device)
            if float(rng.random()) < beta:
                direction = expert
                _, hidden = policy.greedy_direction(obs_t, hidden, episode_start)
            else:
                direction, _, _, hidden, _, _ = policy.act(obs_t, hidden, episode_start)
            if stop_e > 0.5 and dwell < stop_dwell:
                direction = pack_action(theta_e, go=1.0, stop=0.0)
                dwell += 1
            obs_ep.append(np.asarray(observation, dtype=np.float32))
            th_ep.append(theta_e)
            go_ep.append(go_e)
            st_ep.append(stop_e)
            observation, _, done, info = env.step(direction)
            episode_start = False
            n_steps += 1
        buffer.add(obs_ep, th_ep, go_ep, st_ep)
        reached.append(int(info["reached"]))
        successes += int(info["reached"])
    return successes / n_episodes, n_steps, reached


def train_dagger(policy, optimizer, buffer, rng, device, max_steps: int,
                 weights: ILLossWeights, batch_steps: int = 128,
                 patience: int = 120, min_delta: float = 5e-4):
    policy.train()
    best = float("inf")
    since_best = 0
    last = last_h = last_g = last_s = 0.0
    ran = 0
    for step in range(max_steps):
        obs_np, th_np, go_np, st_np, start_np = buffer.sample_episodes(
            rng, max_steps=batch_steps, start_at=step)
        loss, h_nll, g_bce, s_bce = imitation_loss(
            policy,
            torch.as_tensor(obs_np, device=device),
            torch.as_tensor(th_np, device=device),
            torch.as_tensor(go_np, device=device),
            torch.as_tensor(st_np, device=device),
            torch.as_tensor(start_np, device=device),
            weights,
        )
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
        optimizer.step()
        last = float(loss.item())
        last_h, last_g, last_s = float(h_nll.item()), float(g_bce.item()), float(s_bce.item())
        ran = step + 1
        if last < best - min_delta:
            best = last
            since_best = 0
        else:
            since_best += 1
            if since_best >= patience:
                break
    return {"loss": last, "heading_nll": last_h, "go_bce": last_g,
            "stop_bce": last_s, "steps": ran}


@torch.no_grad()
def clone_diagnostics(policy, env: ADWANavigationEnv, device, episodes: int = 8) -> dict:
    policy.eval()
    head_errs, go_hits = [], []
    stop_tp = stop_pos = stop_fp = stop_neg = 0
    for _ in range(episodes):
        observation = env.reset(split="train")
        hidden = policy.blank_memory(device)
        episode_start = True
        done = False
        while not done:
            expert = env.expert_action()
            theta_e, go_e, stop_e = expert_theta_go_stop(expert)
            obs_t = torch.as_tensor(observation, device=device)
            mem, mask = policy._reset_if_needed(hidden[0], hidden[1], episode_start)
            fused = policy.encode_observation(obs_t)
            state, mem, mask = policy._attend(fused, mem, mask)
            mu = float(policy.actor_mu(state[0]).squeeze(-1))
            go_logit = float(policy.actor_go(state[0]).squeeze(-1))
            logit = float(policy.actor_stop(state[0]).squeeze(-1))
            hidden = (mem, mask)
            err = abs(math.atan2(math.sin(mu - theta_e), math.cos(mu - theta_e)))
            head_errs.append(err)
            greedy_stop = logit > 0.0
            greedy_go = (go_logit > 0.0) and not greedy_stop
            if stop_e > 0.5:
                stop_pos += 1
                stop_tp += int(greedy_stop)
            else:
                stop_neg += 1
                stop_fp += int(greedy_stop)
            go_hits.append(int(greedy_go == (go_e > 0.5)))
            direction = pack_action(mu, go=float(greedy_go), stop=float(greedy_stop))
            observation, _, done, _ = env.step(direction)
            episode_start = False
    policy.train()
    return {
        "head_err_deg": float(np.degrees(np.mean(head_errs))) if head_errs else 0.0,
        "go_acc": float(np.mean(go_hits)) if go_hits else 0.0,
        "stop_recall": stop_tp / stop_pos if stop_pos else 0.0,
        "stop_fp": stop_fp / stop_neg if stop_neg else 0.0,
    }


def spawn_probe(env: ADWANavigationEnv, n: int = 24, split: str = "train"):
    geos, ratios, extras, buildings, walls = [], [], [], [], []
    blocked = 0
    for _ in range(n):
        env.reset(split=split)
        m = env._spawn_info
        geos.append(m["geo_m"]); ratios.append(m["detour_ratio"]); extras.append(m["extra_m"])
        walls.append(int(m.get("walls", 0)))
        buildings.append(env.building_name)
        blocked += int(m["los_blocked"])
    stats = {
        "split": split, "difficulty": env.config.difficulty, "n": n,
        "geo_mean": float(np.mean(geos)), "geo_std": float(np.std(geos)),
        "ratio_mean": float(np.mean(ratios)), "extra_mean": float(np.mean(extras)),
        "walls_mean": float(np.mean(walls)), "los_blocked": int(blocked),
        "buildings": sorted(set(buildings)),
    }
    text = (f"{split} geo={stats['geo_mean']:.1f}±{stats['geo_std']:.1f}m "
            f"ratio={stats['ratio_mean']:.2f} extra={stats['extra_mean']:.1f}m "
            f"walls={stats['walls_mean']:.1f} LOS-blocked={blocked}/{n} "
            f"maps={','.join(stats['buildings'])}")
    return text, stats


def expert_success_rate(env: ADWANavigationEnv, episodes: int = 8) -> float:
    ok = 0
    for _ in range(episodes):
        env.reset(split="train")
        done = False
        info = {"reached": False}
        while not done:
            _, _, done, info = env.step(env.expert_action())
        ok += int(info["reached"])
    return ok / episodes
