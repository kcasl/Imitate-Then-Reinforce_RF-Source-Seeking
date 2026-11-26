"""Dual-agent RF source-seeking: Explorer + Coordinator.

Not SLAM. The Explorer is the v5 seeking agent. The Coordinator is a
scripted follower that (1) calibrates the inter-agent RF link in LOS,
(2) fuses Explorer/Coordinator source measurements, (3) ships a compact
advice token into the Explorer SMT, and (4) copies the Explorer action
history so a wall between them does not strand the pair.

Papers (formulas below)
-----------------------
* Polar source fix: delay + AoA, ``p_S = p_rx + d u(θ)``. RF SLASS
  (Yan et al., 2023, arXiv:2306.15310) uses ToA distances in a joint
  robot/source estimator; we keep the closed-form polar and a weighted
  blend, not a particle filter.
* Two-station fusion: independent polar estimates from S↔E and S↔C,
  inverse-variance weights from K-factor (PIMRC-style Bayesian multi-user
  sharing of *features*, not coherent D-MIMO).
* LOS CSI template: complex-channel correlation against the t=0 LOS
  snapshot of C↔E (Wang-style CSI fingerprint). Residual rises when a
  wall enters the inter-agent ray.
* Intensity gradient along the baseline (Briñón-Arranz, IFAC 2015
  leader-follower source seeking):
      ĝ ∝ (I_E − I_C) / d_CE
  Explorer-leading if I_E > I_C.
* Delayed path copy: Coordinator replays Explorer (θ, go) so the pair
  traces the same corridor when Euclidean distance is small but a wall
  sits between them (connectivity-preserving leader-follower).

Cooperative DAgger (Ross et al. 2011, used as the pair's data loop)
-------------------------------------------------------------------
Explorer visits a state → Coordinator fuses the new SE/SC/CE snapshot into
an SMT token → teacher labels that *visited* state → the pair's buffer
aggregates it. Frames where the Coordinator reports a discovery (LOS flip,
residual jump, confidence jump, catch-up) are oversampled so new RF
structure is the training input, not only the expert's geodesic path.

v5 protocol still holds for the Explorer: action (θ, go, stop), IL then
RF-only PPO, success = STOP ∧ geodesic ≤ 1 m, no map/source/BFS in obs.
"""
from __future__ import annotations

from math import pi

from adwa_env import FEATURE_DIM, PREV_ACTION_DIM
from rf_physics import COLLISION_DIM, CSI_BASE_DIM, RF_PATH_DIM

# Formation (metres). Explorer leads; Coordinator trails.
D_SEP_M = 0.60          # desired C–E spacing (≈ 2 steps)
D_MAX_M = 1.20          # Explorer waits; Coordinator catches up
D_MIN_M = 0.30          # do not occupy the same cell
FOLLOW_BEHIND_M = 0.30  # spawn: one step behind Explorer

# Polar / fusion
K_USABLE = 0.20         # K-factor above this → delay treated as range
SIGMA_LOS_M = 0.12
SIGMA_NLOS_M = 0.55
ADV_BLEND_GRAD = 0.35   # mix intensity-gradient heading into polar advice

# CSI template
CALIB_CORR_FLOOR = 0.15

# Coordinator message packed into Explorer obs (and SMT)
# (cos, sin, conf, ce_los, d_ce/d_max, residual, tanh(ΔI), catchup, k_se, discovery)
COORD_MSG_DIM = 10
MIMO_DIM = CSI_BASE_DIM + RF_PATH_DIM + COLLISION_DIM  # 51
OBS_DIM = FEATURE_DIM + COORD_MSG_DIM  # 59 + 10 = 69
DISCOVERY_REPEAT = 3   # extra DAgger copies of a discovery state
assert MIMO_DIM + PREV_ACTION_DIM + 5 == FEATURE_DIM

REPORT_SEEDS = (7, 11, 23, 29, 31)
MEMORY_SIZE = 16
TURN_THEN_GO_RAD = 35.0 * pi / 180.0
