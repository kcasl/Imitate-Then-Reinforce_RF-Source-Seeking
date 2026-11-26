"""IL trains everything. PPO trains heading + critic only (PDDL freeze set)."""
from __future__ import annotations

from rfseek.spec import PPO_TRAINABLE_PREFIXES


def set_il_trainable(policy) -> None:
    for param in policy.parameters():
        param.requires_grad = True


def set_ppo_trainable(policy, enabled: bool = True) -> None:
    """When enabled, freeze encoder, SMT/FF, GO, STOP.

    v4 incorrectly left actor_go trainable, so FT could drift the FORWARD cue
    while the reward had no geodesic to explain a bad heading.
    """
    if not enabled:
        set_il_trainable(policy)
        return
    for name, param in policy.named_parameters():
        param.requires_grad = name.startswith(PPO_TRAINABLE_PREFIXES)
