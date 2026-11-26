"""Curriculum stages. v5 = v4 IL, then heading-only PPO on the RF-only reward."""
from __future__ import annotations

from dataclasses import dataclass, replace

from adwa_env import DIFFICULTY_SPECS, EnvConfig


@dataclass(frozen=True)
class Stage:
    name: str
    difficulty: str
    aggregations: int
    collect_episodes: int
    greedy_gate: float
    ppo_steps: int
    bc_coef: float
    stop_pos_weight: float = 15.0


STAGES_V2 = (
    Stage("easy", "easy", aggregations=3, collect_episodes=20,
          greedy_gate=0.35, ppo_steps=20_000, bc_coef=0.50),
    Stage("modest", "modest", aggregations=2, collect_episodes=20,
          greedy_gate=0.15, ppo_steps=20_000, bc_coef=0.40),
    Stage("hard", "hard", aggregations=2, collect_episodes=16,
          greedy_gate=0.10, ppo_steps=20_000, bc_coef=0.30),
)

STAGES_V3 = (
    Stage("easy", "easy", aggregations=4, collect_episodes=24,
          greedy_gate=1.01, ppo_steps=20_000, bc_coef=1.0),
    Stage("modest", "modest", aggregations=4, collect_episodes=24,
          greedy_gate=1.01, ppo_steps=20_000, bc_coef=1.0),
    Stage("hard", "hard", aggregations=5, collect_episodes=24,
          greedy_gate=1.01, ppo_steps=20_000, bc_coef=1.0),
)

# IL diagnosis: PPO off.
STAGES_V4 = (
    Stage("easy", "easy", aggregations=4, collect_episodes=24,
          greedy_gate=1.01, ppo_steps=0, bc_coef=1.0),
    Stage("modest", "modest", aggregations=4, collect_episodes=24,
          greedy_gate=1.01, ppo_steps=0, bc_coef=1.0),
    Stage("hard", "hard", aggregations=5, collect_episodes=24,
          greedy_gate=1.01, ppo_steps=0, bc_coef=1.0),
)

# v5: same DAgger budget, then heading-only PPO on RF-only R.
STAGES_V5 = (
    Stage("easy", "easy", aggregations=4, collect_episodes=24,
          greedy_gate=1.01, ppo_steps=15_000, bc_coef=0.1),
    Stage("modest", "modest", aggregations=4, collect_episodes=24,
          greedy_gate=1.01, ppo_steps=15_000, bc_coef=0.1),
    Stage("hard", "hard", aggregations=5, collect_episodes=24,
          greedy_gate=1.01, ppo_steps=20_000, bc_coef=0.1),
)

STAGES = STAGES_V5


def stage_config(base: EnvConfig, stage: Stage) -> EnvConfig:
    spec = DIFFICULTY_SPECS[stage.difficulty]
    return replace(
        base,
        difficulty=stage.difficulty,
        min_start_source_distance_m=spec["min_m"],
        max_start_source_distance_m=spec["max_m"],
        require_detour=spec["require_detour"],
    )


def stages_for(protocol: str) -> tuple[Stage, ...]:
    return {
        "v2": STAGES_V2,
        "v3": STAGES_V3,
        "v4": STAGES_V4,
        "v5": STAGES_V5,
    }[protocol]
