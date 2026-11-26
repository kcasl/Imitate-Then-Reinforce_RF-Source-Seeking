"""Cooperative DAgger: new Coordinator-fused RF states are the IL input.

Classic DAgger (Ross et al., 2011): execute β-mix of expert/policy, label
the *visited* state with the teacher. Here the visited observation already
contains the Coordinator token, so a newly fused SE/SC/CE snapshot is what
the Explorer clones. Discovery frames (LOS flip, residual/confidence jump,
catch-up) are repeated in the buffer so the pair's new measurements dominate
the aggregate — the same role a second agent plays at runtime.
"""
from __future__ import annotations

import numpy as np
import torch

from adwa_env import pack_action
from coopseek.spec import DISCOVERY_REPEAT
from rfseek.train.collect import expert_theta_go_stop


def collect_coop_dagger(policy, env, device, rng, beta: float, n_episodes: int,
                        buffer, stop_dwell: int = 4):
    successes = 0
    n_steps = 0
    n_discover = 0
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
            copies = DISCOVERY_REPEAT if getattr(env, "last_discovery", False) else 1
            n_discover += int(copies > 1)
            obs_np = np.asarray(observation, dtype=np.float32)
            for _k in range(copies):
                obs_ep.append(obs_np)
                th_ep.append(theta_e)
                go_ep.append(go_e)
                st_ep.append(stop_e)
            observation, _, done, info = env.step(direction)
            episode_start = False
            n_steps += 1
        buffer.add(obs_ep, th_ep, go_ep, st_ep)
        reached.append(int(info["reached"]))
        successes += int(info["reached"])
    mix = successes / max(n_episodes, 1)
    return mix, n_steps, reached, n_discover
