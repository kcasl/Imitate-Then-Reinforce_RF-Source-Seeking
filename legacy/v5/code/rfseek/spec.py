"""Numeric contract copied from pddl/source_seeking.pddl.

Geometry and reward constants are re-exported from adwa_env so they cannot
drift from the environment that actually applies them.
"""
from __future__ import annotations

from adwa_env import (
    ACTION_DIM,
    COLLISION_PENALTY as COLLISION,
    FEATURE_DIM as OBS_DIM_V4,
    GRAZE_PENALTY as GRAZE,
    INTENSITY_REWARD_SCALE as INTENSITY_SCALE,
    MOVE_REWARD_SCALE as MOVE_SCALE,
    PREV_ACTION_DIM,
    SLACK_REWARD as SLACK,
    STOP_MISS_BASE as MISS_BASE,
    SUCCESS_REWARD as SUCCESS,
    TURN_THEN_GO_DEG,
    EnvConfig,
)

_DEFAULTS = EnvConfig()
STEP_M = float(_DEFAULTS.step_size_m)
GOAL_RADIUS_M = float(_DEFAULTS.source_radius_m)

# IL
STOP_POS_WEIGHT = 15.0
GO_POS_WEIGHT = 2.0
THETA_ON_STOP = 0.0  # mask heading NLL on stop*=1 frames

# PPO freeze set: train only these parameter-name prefixes.
PPO_TRAINABLE_PREFIXES = ("actor_mu", "critic", "log_concentration")

# Independent training seeds for reported mean±std (SAVN/MAGNet: 5).
REPORT_SEEDS = (7, 11, 23, 29, 31)
MEMORY_SIZE = 16
