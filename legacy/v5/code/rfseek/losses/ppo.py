"""Heading-only PPO. GO/STOP stay at the IL clone (greedy at rollout)."""
from __future__ import annotations

import torch

from rfseek.models.policy import von_mises_entropy


def heading_ppo_loss(policy, obs, thetas, old_log_probs, advantages, returns,
                     starts, window_hidden, clip: float, value_coef: float,
                     entropy_coef: float):
    mus, _, _, predicted = policy.forward_sequence(
        obs, starts, initial_hidden=window_hidden)
    mus = mus.reshape(-1)
    thetas = thetas.reshape(-1)
    old_log_probs = old_log_probs.reshape(-1)
    dist = policy._dist(mus)
    new_lp = dist.log_prob(thetas)
    ratio = torch.exp(new_lp - old_log_probs)
    clipped = torch.clamp(ratio, 1.0 - clip, 1.0 + clip)
    policy_loss = -torch.min(ratio * advantages, clipped * advantages).mean()
    predicted = predicted.reshape(-1)
    advantages = advantages.reshape(-1)
    returns = returns.reshape(-1)
    value_loss = 0.5 * (predicted - returns).pow(2).mean()
    entropy = von_mises_entropy(policy.concentration().expand_as(mus)).mean()
    loss = policy_loss + value_coef * value_loss - entropy_coef * entropy
    return loss, entropy, policy_loss, value_loss
