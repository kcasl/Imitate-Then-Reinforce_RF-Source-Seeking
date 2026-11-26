"""Explorer–Coordinator source-seeking on ADWA occupancy.

Explorer is the v5 seeking agent. Coordinator is scripted: LOS-calibrate
C↔E, fuse polar source fixes, write an SMT token, copy action history.
"""
from __future__ import annotations

from math import pi

import numpy as np

from adwa_env import (
    ADWANavigationEnv, FEATURE_DIM, pack_action, unpack_action,
)
from rf_physics import path_rf_features, simulate_mimo_link

from coopseek.coordinator import (
    CoordState, catchup_needed, separation_m, should_follow, too_close,
)
from coopseek.links import (
    CECalib, fuse_source, intensity_heading, measure_link, mix_heading,
)
from coopseek.spec import (
    ADV_BLEND_GRAD, COORD_MSG_DIM, D_MAX_M, FOLLOW_BEHIND_M, OBS_DIM,
)


class CoopSeekEnv(ADWANavigationEnv):
    """Same POMDP as ADWA for the Explorer, plus a Coordinator token."""

    def __init__(self, config=None, seed: int | None = None):
        super().__init__(config=config, seed=seed)
        self.coord = CoordState(position=np.zeros(2), heading=0.0)
        self.calib: CECalib | None = None
        self._catchup = False
        self._coord_msg = np.zeros(COORD_MSG_DIM, dtype=np.float32)
        self._last_se = None
        self._last_sc = None
        self._last_ce = None
        self.last_discovery = False

    @property
    def observation_size(self) -> int:
        return OBS_DIM

    def _behind_cell(self, start, heading: float) -> tuple[int, int] | None:
        step = FOLLOW_BEHIND_M / self.resolution_m
        ux, uy = float(np.cos(heading)), float(np.sin(heading))
        candidates = [
            (start[0] - step * ux, start[1] - step * uy),
            (start[0] - step * uy, start[1] + step * ux),
            (start[0] + step * uy, start[1] - step * ux),
        ]
        for px, py in candidates:
            cell = self._cell((px, py))
            if self.world[cell[1], cell[0]]:
                continue
            if cell == self._cell(start):
                continue
            if self._line_has_wall(start, cell):
                continue
            return cell
        return None

    def reset(self, *, seed: int | None = None, split: str = "train") -> np.ndarray:
        super().reset(seed=seed, split=split)
        placed = None
        for _ in range(24):
            behind = self._behind_cell(self._cell(self.position), self.heading)
            if behind is not None:
                placed = behind
                break
            self.heading = self._sample_heading_not_facing(
                self._cell(self.position), self.source)
        if placed is None:
            # Last resort: same cell offset by one free neighbour.
            from rf_physics import neighbours
            nbs = list(neighbours(self._cell(self.position), self.world))
            if not nbs:
                raise RuntimeError("no adjacent free cell for Coordinator")
            placed = nbs[0]
        self.coord = CoordState(
            position=np.array(placed, dtype=float),
            heading=float(self.heading),
        )
        ce = measure_link(self.coord.position, self.position, self.world,
                          self.coord.heading, self.resolution_m)
        self.calib = CECalib(ce.h, ce.delay_m, ce.intensity)
        self._catchup = False
        self.last_discovery = True
        self._refresh_links()
        return self._observation()

    def _move(self, position: np.ndarray, unit: np.ndarray) -> tuple[np.ndarray, bool, float]:
        """Translate one step; wall-slide as in the parent."""
        saved = self.position.copy()
        self.position = np.asarray(position, dtype=float)
        nxt, clipped = self._commanded_move(unit)
        moved = float(np.linalg.norm(nxt - position))
        self.position = saved
        return nxt, bool(clipped), moved

    def _refresh_links(self) -> None:
        se = measure_link(self.position, self.source, self.world,
                          self.heading, self.resolution_m)
        sc = measure_link(self.coord.position, self.source, self.world,
                          self.coord.heading, self.resolution_m)
        ce = measure_link(self.coord.position, self.position, self.world,
                          self.coord.heading, self.resolution_m)
        self._last_se, self._last_sc, self._last_ce = se, sc, ce
        self._intensity = se.intensity
        residual = 0.0 if self.calib is None else self.calib.residual(ce.h)
        d_ce = separation_m(self.position, self.coord.position, self.resolution_m)
        self._catchup = catchup_needed(d_ce, ce.los, residual, len(self.coord.history))
        p_s, conf = fuse_source(self.position, self.coord.position, se, sc,
                                self.resolution_m)
        g = intensity_heading(self.position, self.coord.position, se.intensity, sc.intensity)
        theta_adv, mix_c = mix_heading(p_s, g, self.position, ADV_BLEND_GRAD)
        conf = max(conf, mix_c)
        prev = getattr(self, "_coord_msg", None)
        discovery = True if prev is None or not hasattr(self, "last_discovery") else False
        if prev is not None and prev.shape[0] >= 9:
            los_flip = abs(float(prev[3]) - (1.0 if ce.los else 0.0)) > 0.5
            d_res = abs(residual - float(prev[5]))
            d_conf = conf - float(prev[2])
            d_i = abs(float(np.tanh(se.intensity - sc.intensity)) - float(prev[6]))
            catchup_on = (self._catchup and float(prev[7]) < 0.5)
            discovery = bool(los_flip or catchup_on or d_res > 0.12
                             or d_conf > 0.15 or d_i > 0.25)
        self.last_discovery = bool(discovery)
        self._coord_msg = np.array((
            np.cos(theta_adv), np.sin(theta_adv),
            conf,
            1.0 if ce.los else 0.0,
            float(np.clip(d_ce / D_MAX_M, 0.0, 2.0)),
            residual,
            float(np.tanh(se.intensity - sc.intensity)),
            1.0 if self._catchup else 0.0,
            float(se.k_factor),
            1.0 if self.last_discovery else 0.0,
        ), dtype=np.float32)

    def _feature(self) -> np.ndarray:
        h, paths = simulate_mimo_link(
            self.position, self.source, self.world, rx_heading=self.heading,
            resolution_m=self.resolution_m,
        )
        amp = np.log10(np.abs(h) + 1e-15).ravel()
        phase = (np.angle(h) / pi).ravel()
        singular = np.log10(np.linalg.svd(h, compute_uv=False) + 1e-15)
        mean_power = np.array([np.log10(np.mean(np.abs(h) ** 2) + 1e-30)])
        self._intensity = float(mean_power[0])
        body = np.concatenate((
            amp, phase, singular, mean_power,
            path_rf_features(paths, self.heading),
            np.array((self._last_collision,), dtype=np.float32),
            self.last_direction, self._pose_vector(),
        )).astype(np.float32)
        assert body.shape[0] == FEATURE_DIM
        return np.concatenate((body, self._coord_msg)).astype(np.float32)

    def expert_action(self) -> np.ndarray:
        action = super().expert_action()
        heading, go, stop = unpack_action(action)
        if stop:
            return action
        if self._catchup:
            theta = float(np.arctan2(heading[1], heading[0]))
            return pack_action(theta, go=0.0, stop=0.0)
        return action

    def _follow_once(self) -> None:
        item = self.coord.pop()
        if item is None:
            return
        unit, go = item
        self.coord.heading = float(np.arctan2(unit[1], unit[0]))
        if not go:
            return
        nxt, _, _ = self._move(self.coord.position, unit)
        if too_close(separation_m(self.position, nxt, self.resolution_m)):
            return
        self.coord.position = nxt

    def step(self, direction: np.ndarray):
        heading_vec, go, stop = unpack_action(direction)
        if self._catchup and go and not stop:
            go = False
            direction = pack_action(
                float(np.arctan2(heading_vec[1], heading_vec[0])), go=0.0, stop=0.0)

        obs, reward, done, info = super().step(direction)
        unit = heading_vec / max(float(np.linalg.norm(heading_vec)), 1e-8)
        if not stop:
            self.coord.remember(unit, bool(go))

        d_ce = separation_m(self.position, self.coord.position, self.resolution_m)
        if should_follow(d_ce, self._catchup) and not too_close(d_ce):
            self._follow_once()
            if self._catchup and self.coord.history:
                self._follow_once()

        if not stop:
            old_i = self._intensity
            self._refresh_links()
            # Parent already added Explorer ΔI; keep that. Do not add geodesic.
            _ = old_i
        else:
            self._refresh_links()

        obs = self._observation()
        info = dict(info)
        info.update({
            "catchup": bool(self._catchup),
            "discovery": bool(self.last_discovery),
            "d_ce_m": separation_m(self.position, self.coord.position, self.resolution_m),
            "ce_los": bool(self._last_ce.los) if self._last_ce is not None else False,
            "coord_xy": (float(self.coord.position[0]), float(self.coord.position[1])),
            "explorer_xy": (float(self.position[0]), float(self.position[1])),
        })
        return obs, reward, done, info
