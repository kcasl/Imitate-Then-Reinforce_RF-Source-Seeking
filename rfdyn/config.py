"""v6 protocol constants: environment split, action space, labels, rewards.

Every number that appears in PLAN_v6.md is defined here once.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results_v6"

# ---------------------------------------------------------------------------
# E1 — environment-level split. Paired floors (Sands1/2, Scioto1/2,
# Sisters1/2) never straddle splits (v5 had Sisters1 train / Sisters2 test and
# Sands1/Sisters1 in both train and "val seen"). Test is locked: no labels,
# no checkpoint selection, no threshold tuning.
# ---------------------------------------------------------------------------
TRAIN_ENVS = ("Cantwell", "Edgemere", "Eudora", "Greigsville", "Pablo", "Ribera",
              "Sands1", "Sands2")
VAL_ENVS = ("Swormville", "Sisters1", "Sisters2")
TEST_ENVS = ("Denmark", "Eastville", "Elmira", "Mosquito", "Scioto1", "Scioto2")
SPLITS = {"train": TRAIN_ENVS, "val": VAL_ENVS, "test": TEST_ENVS}
MANIFEST_SPLIT = {"train": "train", "val": "val", "valL": "val", "test": "test"}
DIFFICULTIES = ("easy", "modest", "hard")

# Independent training seeds (v5 used the same five).
SEEDS = (7, 11, 23, 29, 31)

# ---------------------------------------------------------------------------
# Action space — discrete, ego-frame. Replaces v5's world-frame Von Mises θ,
# whose `prev_action` (cos ψ, sin ψ) input let the heading head copy the last
# heading (shuffle ΔNLL +3.35). No world-frame angle exists in v6 I/O.
# ---------------------------------------------------------------------------
ACTIONS = ("STOP", "FORWARD", "TURN_L30", "TURN_R30", "TURN_L90", "TURN_R90")
N_ACTIONS = len(ACTIONS)
STOP, FORWARD, TURN_L30, TURN_R30, TURN_L90, TURN_R90 = range(N_ACTIONS)
MOVE_ACTIONS = (FORWARD, TURN_L30, TURN_R30, TURN_L90, TURN_R90)
N_MOVES = len(MOVE_ACTIONS)
TURN_DEG = {TURN_L30: 30.0, TURN_R30: -30.0, TURN_L90: 90.0, TURN_R90: -90.0}

STEP_M = 0.3
MAX_STEPS = 300
GOAL_RADIUS_M = 1.0          # success: STOP with geodesic <= 1 m (Anderson)

# ---------------------------------------------------------------------------
# Teacher (privileged, train envs only) and STOP labels.
# v5 STOP fired 1.0–1.8 m out: label at the disc edge + dwell GO-while-STOP +
# pos_weight 15 smeared the boundary. v6: teacher walks to 0.7 m, frames in
# the (0.7, 1.0] band are excluded from the STOP loss, no dwell, mild weight.
# ---------------------------------------------------------------------------
TEACHER_STOP_M = 0.7
STOP_IGNORE_BAND = (0.7, 1.0)
STOP_POS_WEIGHT = 3.0
TEACHER_ALIGN_DEG = 15.0      # FORWARD if |Δ| <= 15° (half the 30° turn quantum)
TEACHER_BIG_TURN_DEG = 60.0   # 90° turn if |Δ| >= 60°

# ---------------------------------------------------------------------------
# Observation (policy input). Nothing privileged; nothing world-frame.
#   cfr     : 2 x 4 x 4 x K   unit-power, common-phase-removed CFR (re, im)
#   rss     : 1               10 log10 mean|H|^2 (dB), scaled (x + 80) / 20
#   proprio : 8               one-hot a_{t-1} (6), moved fraction, bump
# v5 dead/mis-scaled channels removed: pose_xy/20, pose_time/500, world
# heading, delay_spread/36, n_paths/8, simulator-internal K-factor and
# "strongest ray" AoA (not measurable from CSI).
# ---------------------------------------------------------------------------
from rfdyn.sim.physics import N_SUBCARRIERS  # noqa: E402

CFR_SHAPE = (2, 4, 4, N_SUBCARRIERS)
CFR_DIM = int(np.prod(CFR_SHAPE))
RSS_DIM = 1
PROPRIO_DIM = N_ACTIONS + 2
OBS_DIM = CFR_DIM + RSS_DIM + PROPRIO_DIM
RSS_OFFSET_DB, RSS_SCALE_DB = 80.0, 20.0

# ---------------------------------------------------------------------------
# RL reward. Default is *oracle-assisted training*: geodesic progress is a
# train-env-only privileged signal (as in PointNav/MAGNet); never at test.
# `rf_only` is the deployable ablation (Δ RSS instead of Δ geodesic).
# ---------------------------------------------------------------------------
R_SLACK = -0.01
R_PROGRESS = 1.0      # per metre of geodesic progress
R_RSS = 0.05          # per dB of RSS change (rf_only variant)
R_SUCCESS = 10.0
R_WRONG_STOP = -2.0
R_BUMP = -0.1
