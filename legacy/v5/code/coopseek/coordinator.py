"""Scripted Coordinator: trail the Explorer by replaying (θ, go) history."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from coopseek.spec import D_MAX_M, D_MIN_M, D_SEP_M


@dataclass
class CoordState:
    position: np.ndarray
    heading: float
    history: deque = field(default_factory=deque)  # (unit2, go_bool)

    def remember(self, unit: np.ndarray, go: bool) -> None:
        self.history.append((np.asarray(unit, dtype=np.float64).copy(), bool(go)))

    def pop(self):
        if not self.history:
            return None
        return self.history.popleft()


def separation_m(p_e, p_c, resolution_m: float) -> float:
    return float(np.linalg.norm(np.asarray(p_e, dtype=float) - np.asarray(p_c, dtype=float))) * resolution_m


def catchup_needed(d_ce_m: float, ce_los: bool, residual: float, queue: int) -> bool:
    """Explorer waits when the pair is too far, NLOS-blocked, or the trail is long."""
    if d_ce_m >= D_MAX_M:
        return True
    if (not ce_los) and residual > 0.45 and queue >= 2:
        return True
    if queue >= 6:
        return True
    return False


def should_follow(d_ce_m: float, catchup: bool) -> bool:
    if catchup:
        return True
    return d_ce_m > D_SEP_M


def too_close(d_ce_m: float) -> bool:
    return d_ce_m < D_MIN_M
