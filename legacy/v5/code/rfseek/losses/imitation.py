"""Per-cue DAgger loss matching pddl/source_seeking.pddl.

Executed primitive = STOP if stop else FORWARD if go else TURN.
L_theta and L_go are therefore undefined on stop*=1 frames and are masked.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from rfseek.spec import GO_POS_WEIGHT, STOP_POS_WEIGHT, THETA_ON_STOP


@dataclass(frozen=True)
class ILLossWeights:
    theta: float = 1.0
    go: float = 1.0
    stop: float = 1.0
    stop_pos_weight: float = STOP_POS_WEIGHT
    go_pos_weight: float = GO_POS_WEIGHT
    theta_on_stop: float = THETA_ON_STOP


def _masked_mean(per_step: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weight = mask.float()
    denom = weight.sum().clamp_min(1.0)
    return (per_step * weight).sum() / denom


def imitation_loss(policy, obs, expert_theta, expert_go, expert_stop, starts,
                   weights: ILLossWeights | None = None):
    """Returns (total, heading_nll, go_bce, stop_bce)."""
    w = weights or ILLossWeights()
    mus, go_logits, stop_logits, _ = policy.forward_sequence(obs, starts)
    mus = mus.reshape(-1)
    go_logits = go_logits.reshape(-1)
    stop_logits = stop_logits.reshape(-1)
    expert_theta = expert_theta.reshape(-1)
    expert_go = expert_go.reshape(-1)
    expert_stop = expert_stop.reshape(-1)
    dist = policy._dist(mus)
    nav = (expert_stop <= 0.5).float()
    stop_mask = nav + w.theta_on_stop * (1.0 - nav)

    heading_nll = _masked_mean(-dist.log_prob(expert_theta), stop_mask)

    go_bce_step = F.binary_cross_entropy_with_logits(
        go_logits, expert_go, reduction="none")
    go_w = torch.where(expert_go > 0.5, w.go_pos_weight, 1.0) * nav
    go_bce = _masked_mean(go_bce_step, go_w)

    stop_bce_step = F.binary_cross_entropy_with_logits(
        stop_logits, expert_stop, reduction="none")
    stop_w = torch.where(expert_stop > 0.5, w.stop_pos_weight, 1.0)
    stop_bce = _masked_mean(stop_bce_step, stop_w)

    total = w.theta * heading_nll + w.go * go_bce + w.stop * stop_bce
    return total, heading_nll, go_bce, stop_bce
