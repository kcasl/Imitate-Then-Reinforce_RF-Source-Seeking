"""RF-only navigation environment over real ADWA-benchmark building floorplans.

Successor to simple_2D/mimo_rl_env.py: same POMDP design (RF-CSI history plus
SAVN-CE/MAGNet-style pose and previous action in; continuous heading out;
map/coordinates/source never observed). Default reward is RF-only
(iota_BFS=0): no geodesic progress. Privileged geodesic shaping is opt-in
via EnvConfig.rf_only_reward=False. Map pool: adwa_maps.py, split by building.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
from math import pi

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import numpy as np

from adwa_maps import list_buildings, load_map
from rf_physics import (
    COLLISION_DIM, CSI_BASE_DIM, N_RX, N_TX, RF_PATH_DIM,
    bfs_distance_field, bresenham, neighbours, path_rf_features, simulate_mimo_link,
    _count_wall_crossings, _range_m,
)

# MAGNet PoseEncoder defaults: metres / 20, episode step / 500.
POSE_DIST_SCALE = 20.0
POSE_TIME_SCALE = 500.0
POSE_DIM = 5
# Prev action is (cos, sin, go). STOP is terminal so it is not carried.
PREV_ACTION_DIM = 3
ACTION_DIM = 4  # (cos, sin, go, stop)
# amp+phase+svd+power — keep name CSI_DIM for the H-derived block.
CSI_DIM = 2 * N_RX * N_TX + N_RX + 1
assert CSI_DIM == CSI_BASE_DIM
FEATURE_DIM = CSI_DIM + RF_PATH_DIM + COLLISION_DIM + PREV_ACTION_DIM + POSE_DIM

SLACK_REWARD = -0.01
SUCCESS_REWARD = 10.0  # MAGNet / SAVN-CE success bonus
DISTANCE_REWARD_SCALE = 1.0
COLLISION_PENALTY = 0.5
GRAZE_PENALTY = 0.15
INTENSITY_REWARD_SCALE = 1.5
MOVE_REWARD_SCALE = 0.3
OPEN_REWARD_SCALE = 0.2
# Wrong STOP is a terminal miss. RF-only RL uses the fixed base; the geodesic
# scale is privileged (BFS) and is only applied when rf_only_reward=False.
STOP_MISS_BASE = 0.5
STOP_MISS_DIST_SCALE = 1.0
CLEAR_RAY_MAX_M = 2.0
CLEAR_RAY_DEG = (-20.0, -10.0, 0.0, 10.0, 20.0)
TURN_THEN_GO_DEG = 35.0


def pack_action(theta: float, go: float, stop: float) -> np.ndarray:
    """(cos, sin, go, stop) — STOP preempts GO at execution time."""
    go_f = 0.0 if float(stop) > 0.5 else float(go)
    return np.array((np.cos(theta), np.sin(theta), go_f, float(stop)), dtype=np.float32)


def unpack_action(direction) -> tuple[np.ndarray, bool, bool]:
    """Accept v4 (cos,sin,go,stop) or legacy (cos,sin,stop) with implicit go."""
    vec = np.asarray(direction, dtype=float).reshape(-1)
    heading = vec[:2] if vec.size >= 2 else np.array((1.0, 0.0))
    if vec.size >= 4:
        go = float(vec[2]) > 0.5
        stop = float(vec[3]) > 0.5
    elif vec.size >= 3:
        stop = float(vec[2]) > 0.5
        go = not stop
    else:
        go, stop = True, False
    if stop:
        go = False
    return heading, go, stop

# 17 ADWA buildings, v2 split (independent of env seed).
#   train 8        — DAgger / PPO gradients
#   val seen 2     — overlap train (Sands1, Sisters1); seen-map report
#   val unseen 2   — Sands2, Scioto1; checkpoint-quality holdout
#   val 4          — seen ∪ unseen
#   test 7         — never in train or selection (Denmark, Elmira moved from train)
TRAIN_BUILDINGS = (
    "Cantwell", "Edgemere", "Eudora", "Greigsville",
    "Pablo", "Ribera", "Sands1", "Sisters1",
)
VAL_SEEN_BUILDINGS = ("Sands1", "Sisters1")
VAL_UNSEEN_BUILDINGS = ("Sands2", "Scioto1")
VAL_BUILDINGS = VAL_SEEN_BUILDINGS + VAL_UNSEEN_BUILDINGS
TEST_BUILDINGS = (
    "Eastville", "Mosquito", "Scioto2", "Sisters2", "Swormville",
    "Denmark", "Elmira",
)
HOLDOUT_BUILDINGS = TEST_BUILDINGS
UNIQUE_SPLIT_BUILDINGS = tuple(sorted(
    set(TRAIN_BUILDINGS) | set(VAL_UNSEEN_BUILDINGS) | set(TEST_BUILDINGS)
))

# Disjoint bands. No relaxed fallback — exception cases are rejected.
DIFFICULTY_SPECS = {
    "easy": {
        "min_m": 2.5, "max_m": 5.0,
        "require_los_blocked": False, "require_los_open": True,
        "require_detour": False,
        "min_walls": 0, "max_walls": 0,
        "min_detour_ratio": 1.0, "max_detour_ratio": 1.20,
        "min_extra_m": 0.0, "max_extra_m": 0.6,
        "teacher_solvable": True,
    },
    "modest": {
        "min_m": 5.0, "max_m": 8.0,
        "require_los_blocked": True, "require_los_open": False,
        "require_detour": True,
        "min_walls": 1, "max_walls": 99,
        "min_detour_ratio": 1.15, "max_detour_ratio": 1.50,
        "min_extra_m": 1.0, "max_extra_m": 3.0,
        "teacher_solvable": True,
    },
    "hard": {
        "min_m": 8.0, "max_m": 14.0,
        "require_los_blocked": True, "require_los_open": False,
        "require_detour": True,
        "min_walls": 1, "max_walls": 99,
        "min_detour_ratio": 1.40, "max_detour_ratio": 8.0,
        "min_extra_m": 2.5, "max_extra_m": 99.0,
        "teacher_solvable": True,
    },
}


@dataclass(frozen=True)
class EnvConfig:
    max_steps: int = 300
    history_length: int = 4
    source_radius_m: float = 1.0
    step_size_m: float = 0.3
    min_start_source_distance_m: float = 5.0
    max_start_source_distance_m: float = 12.0
    forward_cone_deg: float = 50.0
    require_detour: bool = True
    difficulty: str = "easy"  # easy | modest | hard | "" (legacy min/max only)
    rf_only_reward: bool = True
    turn_then_go_deg: float = TURN_THEN_GO_DEG


_MAP_POOL: dict[str, dict] | None = None


def _largest_connected_component(world: np.ndarray) -> np.ndarray:
    """Free pixels reachable from each other as an (N, 2) int array (x, y).

    Sampling start/source only from the largest component guarantees every
    episode is actually solvable even if the floorplan has disconnected pockets.
    """
    ny, nx = world.shape
    seen = world.copy()
    best: list[tuple[int, int]] = []
    for y in range(ny):
        row = seen[y]
        for x in range(nx):
            if row[x]:
                continue
            cells: list[tuple[int, int]] = []
            frontier = deque([(x, y)])
            seen[y, x] = True
            while frontier:
                cx, cy = frontier.popleft()
                cells.append((cx, cy))
                for nx_, ny_ in neighbours((cx, cy), world):
                    if not seen[ny_, nx_]:
                        seen[ny_, nx_] = True
                        frontier.append((nx_, ny_))
            if len(cells) > len(best):
                best = cells
    if not best:
        return np.zeros((0, 2), dtype=np.int32)
    return np.asarray(best, dtype=np.int32)


def _structure_band(world: np.ndarray, cells: np.ndarray, resolution_m: float,
                    near_m: float = 0.2, far_m: float = 5.0,
                    coarse_m: float = 0.05) -> np.ndarray:
    """Keep free cells whose distance-to-wall is in [near_m, far_m].

    Drops the empty outdoor field that dominates a raw occupancy PNG, so
    start/source are sampled from rooms and corridors rather than the
    unbounded white padding.
    """
    if len(cells) == 0:
        return cells
    factor = max(1, int(round(coarse_m / resolution_m)))
    h, w = world.shape
    hc, wc = max(1, h // factor), max(1, w // factor)
    coarse = world[:hc * factor, :wc * factor].reshape(hc, factor, wc, factor).any(axis=(1, 3))
    dist = np.full((hc, wc), np.inf, dtype=np.float32)
    frontier = deque()
    ys, xs = np.nonzero(coarse)
    for y, x in zip(ys.tolist(), xs.tolist()):
        dist[y, x] = 0.0
        frontier.append((x, y))
    while frontier:
        x, y = frontier.popleft()
        d = dist[y, x]
        for nx, ny in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
            if 0 <= nx < wc and 0 <= ny < hc and dist[ny, nx] > d + 1.0:
                dist[ny, nx] = d + 1.0
                frontier.append((nx, ny))
    d_m = dist * (resolution_m * factor)
    cx = np.clip(cells[:, 0] // factor, 0, wc - 1)
    cy = np.clip(cells[:, 1] // factor, 0, hc - 1)
    band = (d_m[cy, cx] >= near_m) & (d_m[cy, cx] <= far_m)
    picked = cells[band]
    return picked if len(picked) > 200 else cells


def _build_map_pool() -> dict[str, dict]:
    pool = {}
    for name in list_buildings():
        building = load_map(name)
        free_cells = _structure_band(
            building.world, _largest_connected_component(building.world),
            building.resolution_m,
        )
        pool[name] = {
            "world": building.world,
            "free_cells": free_cells,
            "resolution_m": building.resolution_m,
            "origin_m": building.origin_m,
        }
        print(f"  loaded {name}: {building.world.shape[1]}x{building.world.shape[0]} px "
              f"@ {building.resolution_m*100:.0f} cm/px, spawn={len(free_cells)}")
    return pool


def _get_map_pool() -> dict[str, dict]:
    global _MAP_POOL
    if _MAP_POOL is None:
        print("Loading ADWA occupancy maps at native PNG resolution (no downsample)")
        _MAP_POOL = _build_map_pool()
    return _MAP_POOL


class ADWANavigationEnv:
    """POMDP: RF history + pose + prev action in, a continuous 2D heading out.

    Same interface as simple_2D.mimo_rl_env.MIMORFNavigationEnv, so the
    PPO training loop in train_adwa_ppo.py is a near-verbatim reuse of
    simple_2D/train_recurrent_ppo.py, just pointed at this environment.
    """

    def __init__(self, config: EnvConfig | None = None, seed: int | None = None):
        self.config = config or EnvConfig()
        self.rng = np.random.default_rng(seed)
        self.map_pool = _get_map_pool()
        available = set(self.map_pool)
        missing = [b for b in UNIQUE_SPLIT_BUILDINGS if b not in available]
        if missing:
            raise RuntimeError(f"Split buildings not in adwa_benchmark/: {missing}; available={sorted(available)}")
        extra = sorted(available.difference(UNIQUE_SPLIT_BUILDINGS))
        if extra:
            raise RuntimeError(f"ADWA buildings not assigned to train/val/test: {extra}")
        self.train_buildings = list(TRAIN_BUILDINGS)
        self.val_buildings = list(VAL_BUILDINGS)
        self.val_seen_buildings = list(VAL_SEEN_BUILDINGS)
        self.val_unseen_buildings = list(VAL_UNSEEN_BUILDINGS)
        self.test_buildings = list(TEST_BUILDINGS)
        self.holdout_buildings = self.test_buildings

        self.building_name = self.train_buildings[0]
        self._select_building(self.building_name)
        self.position, self.heading = np.array(self.free_cells[0], dtype=float), 0.0
        self._start_position = self.position.copy()
        self._start_heading = self.heading
        self.source = self.free_cells[0]
        self.last_direction = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        self._last_collision = 0.0
        self._intensity = 0.0
        self.steps, self._remaining_distance = 0, 0
        self._path_length_m = 0.0
        self._spawn_info = {}
        self._split = "train"
        self.legacy_obs = False

    def _select_building(self, name: str) -> None:
        m = self.map_pool[name]
        self.building_name = name
        self.world = m["world"]
        self.free_cells = m["free_cells"]
        self.resolution_m = float(m["resolution_m"])

    def _sample_building(self, split: str) -> str:
        pools = {
            "train": self.train_buildings,
            "val": self.val_buildings,
            "val_seen": self.val_seen_buildings,
            "val_unseen": self.val_unseen_buildings,
            "test": self.test_buildings,
            "holdout": self.test_buildings,
        }
        pool = pools.get(split) or sorted(self.map_pool)
        return pool[int(self.rng.integers(len(pool)))]

    @property
    def observation_size(self) -> int:
        return (CSI_DIM + PREV_ACTION_DIM + POSE_DIM) if self.legacy_obs else FEATURE_DIM

    def _sample_position(self) -> tuple[int, int]:
        i = int(self.rng.integers(len(self.free_cells)))
        return int(self.free_cells[i, 0]), int(self.free_cells[i, 1])

    def _line_has_wall(self, a, b) -> bool:
        sa, sb = self._cell(a), self._cell(b)
        for x, y in bresenham(sa, sb):
            if (x, y) == sa:
                continue
            if self.world[y, x]:
                return True
        return False

    def _requires_detour(self, start, source, field) -> bool:
        """Reject a clear same-room dash; 4-connected BFS equals Manhattan in open space."""
        if self._line_has_wall(start, source):
            return True
        geo = int(field[start[1], start[0]])
        manhattan = abs(int(start[0]) - int(source[0])) + abs(int(start[1]) - int(source[1]))
        extra = max(20, int(round(1.0 / self.resolution_m)))
        return geo >= manhattan + extra

    def _heading_faces_source(self, start, heading: float, source) -> bool:
        delta = np.asarray(source, dtype=float) - np.asarray(start, dtype=float)
        dist = float(np.linalg.norm(delta))
        if dist < 1e-8:
            return True
        forward = np.array((np.cos(heading), np.sin(heading)))
        return float(forward @ (delta / dist)) >= np.cos(np.deg2rad(self.config.forward_cone_deg))

    def _sample_heading_not_facing(self, start, source) -> float:
        for _ in range(40):
            heading = float(self.rng.uniform(-pi, pi))
            if not self._heading_faces_source(start, heading, source):
                return heading
        delta = np.asarray(source, dtype=float) - np.asarray(start, dtype=float)
        return float(np.arctan2(-delta[1], -delta[0]))

    def _spawn_metrics(self, start, source, field) -> dict:
        geo_m = float(field[start[1], start[0]]) * self.resolution_m
        euc_m = float(np.linalg.norm(
            np.asarray(start, dtype=float) - np.asarray(source, dtype=float)
        )) * self.resolution_m
        ratio = geo_m / max(euc_m, 1e-3)
        extra_m = geo_m - euc_m
        los_blocked = self._line_has_wall(start, source)
        walls = int(_count_wall_crossings(start, source, self.world))
        return {
            "geo_m": geo_m, "euc_m": euc_m, "detour_ratio": ratio,
            "extra_m": extra_m, "los_blocked": los_blocked, "walls": walls,
        }

    def _difficulty_spec(self) -> dict | None:
        name = (self.config.difficulty or "").strip().lower()
        if not name:
            return None
        if name not in DIFFICULTY_SPECS:
            raise ValueError(f"Unknown difficulty={name!r}; expected easy|modest|hard")
        return DIFFICULTY_SPECS[name]

    def _accept_spawn(self, start, source, field, spec: dict | None) -> bool:
        if spec is None:
            dmin = self.config.min_start_source_distance_m / self.resolution_m
            dmax = self.config.max_start_source_distance_m / self.resolution_m
            geo = float(field[start[1], start[0]])
            if not (dmin <= geo <= dmax):
                return False
            return (not self.config.require_detour) or self._requires_detour(start, source, field)
        m = self._spawn_metrics(start, source, field)
        if not (spec["min_m"] <= m["geo_m"] <= spec["max_m"]):
            return False
        if spec.get("require_los_blocked") and not m["los_blocked"]:
            return False
        if spec.get("require_los_open") and m["los_blocked"]:
            return False
        walls = int(m["walls"])
        if walls < int(spec.get("min_walls", 0)) or walls > int(spec.get("max_walls", 99)):
            return False
        if spec["require_detour"] and not self._requires_detour(start, source, field):
            return False
        if m["detour_ratio"] < spec["min_detour_ratio"]:
            return False
        if m["detour_ratio"] > spec["max_detour_ratio"]:
            return False
        if m["extra_m"] < spec["min_extra_m"]:
            return False
        if m["extra_m"] > spec.get("max_extra_m", 99.0):
            return False
        if spec.get("teacher_solvable"):
            max_travel_m = 0.85 * self.config.max_steps * self.config.step_size_m
            if (not np.isfinite(m["geo_m"])) or m["geo_m"] > max_travel_m:
                return False
        return True

    def _sample_start_source_pair(self):
        """Source first, then a start matching the current difficulty. No relaxed fallback."""
        spec = self._difficulty_spec()
        if spec is None:
            dmin = self.config.min_start_source_distance_m / self.resolution_m
            dmax = self.config.max_start_source_distance_m / self.resolution_m
        else:
            dmin = spec["min_m"] / self.resolution_m
            dmax = spec["max_m"] / self.resolution_m
        cells = self.free_cells
        for _ in range(220):
            source = self._sample_position()
            field = bfs_distance_field(self.world, source)
            dists = field[cells[:, 1], cells[:, 0]]
            ok = (dists >= dmin) & (dists <= dmax) & np.isfinite(dists)
            if not np.any(ok):
                continue
            candidates = np.flatnonzero(ok)
            pick = self.rng.choice(candidates, size=min(160, len(candidates)), replace=False)
            for idx in pick:
                start = (int(cells[idx, 0]), int(cells[idx, 1]))
                if self._accept_spawn(start, source, field, spec):
                    return start, source, field
        return None

    def _pose_vector(self) -> np.ndarray:
        """SAVN-CE/MAGNet pose: (x, y, heading) relative to episode start, plus time."""
        meters = self.resolution_m
        dx = (float(self.position[0]) - float(self._start_position[0])) * meters
        dy = (float(self.position[1]) - float(self._start_position[1])) * meters
        c, s = np.cos(self._start_heading), np.sin(self._start_heading)
        x_rel = c * dx + s * dy
        y_rel = -s * dx + c * dy
        heading_rel = self.heading - self._start_heading
        return np.array((
            x_rel / POSE_DIST_SCALE,
            y_rel / POSE_DIST_SCALE,
            np.cos(heading_rel),
            np.sin(heading_rel),
            float(self.steps) / POSE_TIME_SCALE,
        ), dtype=np.float32)

    def _feature(self) -> np.ndarray:
        if self.legacy_obs:
            from rf_physics import _direct_channel
            h = _direct_channel(self.position, self.source, self.world, self.heading,
                                resolution_m=self.resolution_m)
            amp = np.log10(np.abs(h) + 1e-15).ravel()
            phase = (np.angle(h) / pi).ravel()
            singular = np.log10(np.linalg.svd(h, compute_uv=False) + 1e-15)
            mean_power = np.array([np.log10(np.mean(np.abs(h) ** 2) + 1e-30)])
            return np.concatenate((amp, phase, singular, mean_power,
                                   self.last_direction, self._pose_vector())).astype(np.float32)
        h, paths = simulate_mimo_link(
            self.position, self.source, self.world, rx_heading=self.heading,
            resolution_m=self.resolution_m,
        )
        amp = np.log10(np.abs(h) + 1e-15).ravel()
        phase = (np.angle(h) / pi).ravel()
        singular = np.log10(np.linalg.svd(h, compute_uv=False) + 1e-15)
        mean_power = np.array([np.log10(np.mean(np.abs(h) ** 2) + 1e-30)])
        self._intensity = float(mean_power[0])
        return np.concatenate((
            amp, phase, singular, mean_power,
            path_rf_features(paths, self.heading),
            np.array((self._last_collision,), dtype=np.float32),
            self.last_direction, self._pose_vector(),
        )).astype(np.float32)

    def _observation(self) -> np.ndarray:
        return self._feature()

    def _cell(self, point) -> tuple[int, int]:
        ny, nx = self.world.shape
        x = int(np.clip(round(float(point[0])), 0, nx - 1))
        y = int(np.clip(round(float(point[1])), 0, ny - 1))
        return x, y

    def _oracle_path_distance(self, point) -> int:
        x, y = self._cell(point)
        return int(self.distance_field[y, x])

    def apply_curriculum(self, config: EnvConfig) -> None:
        """Swap spawn difficulty without reloading occupancy maps."""
        spec = DIFFICULTY_SPECS.get((config.difficulty or "").strip().lower())
        if spec is not None:
            config = replace(
                config,
                min_start_source_distance_m=spec["min_m"],
                max_start_source_distance_m=spec["max_m"],
                require_detour=spec["require_detour"],
            )
        self.config = config

    def _source_distance_m(self) -> float:
        delta = np.asarray(self.source, dtype=float) - self.position
        return float(np.linalg.norm(delta)) * self.resolution_m

    def _in_goal(self) -> bool:
        """Anderson Rec. 2 / MAGNet: geodesic ≤ τ (default 1 m).

        Geodesic already rejects through-wall Euclidean proximity. STOP is
        required by the caller; walking through the disc is not success.
        """
        r = self.config.source_radius_m
        geo_m = self._oracle_path_distance(self.position) * self.resolution_m
        return bool(np.isfinite(geo_m) and geo_m <= r)

    def _geodesic_next_cell(self, cell: tuple[int, int]) -> tuple[int, int] | None:
        """Privileged 4-neighbour step that decreases BFS distance. Not an observation."""
        cx, cy = cell
        here = int(self.distance_field[cy, cx])
        if here <= 0:
            return None
        best_d = here
        choices: list[tuple[int, int]] = []
        for nx, ny in neighbours((cx, cy), self.world):
            d = int(self.distance_field[ny, nx])
            if d < 0 or d >= here:
                continue
            if d < best_d:
                best_d = d
                choices = [(nx, ny)]
            elif d == best_d:
                choices.append((nx, ny))
        if not choices:
            return None
        hx, hy = float(np.cos(self.heading)), float(np.sin(self.heading))
        return max(choices, key=lambda p: (p[0] - cx) * hx + (p[1] - cy) * hy)

    def _geodesic_heading_vec(self) -> np.ndarray:
        """Look-ahead BFS heading with a free straight chord. Teacher-only."""
        look = max(1, int(round(self.config.step_size_m / self.resolution_m)))
        x, y = self._cell(self.position)
        chain = [(x, y)]
        for _ in range(look):
            nxt = self._geodesic_next_cell((x, y))
            if nxt is None:
                break
            x, y = nxt
            chain.append(nxt)
        chosen = chain[0]
        for cell in chain[1:]:
            if self._line_has_wall(self.position, cell):
                break
            chosen = cell
        if chosen == chain[0] and len(chain) > 1:
            chosen = chain[1]
        delta = np.array(chosen, dtype=float) - self.position
        nrm = float(np.linalg.norm(delta))
        if nrm < 1e-8:
            return np.array((np.cos(self.heading), np.sin(self.heading)))
        return delta / nrm

    def _step_blocked(self, unit: np.ndarray) -> bool:
        """True if a 0.3 m chord along ``unit`` hits a wall before moving."""
        step_cells = self.config.step_size_m / self.resolution_m
        _, hit, _, moved = self._advance_from(self.position, unit, step_cells)
        return bool(hit and moved < 0.3 * step_cells)

    def expert_action(self) -> np.ndarray:
        """Privileged teacher: (heading, go, stop). Never written into the obs.

        Labels:
          stop = 1 iff in-goal (geodesic ≤ 1 m)
          theta = geodesic look-ahead heading (BFS)
          go = 1 iff not stopping, |Δheading| ≤ turn-then-go, and the chord is free
        TURN-then-GO lets the RX ULA rotate (CSI changes) before translating.
        """
        if self._in_goal():
            delta = np.asarray(self.source, dtype=float) - self.position
            nrm = float(np.linalg.norm(delta))
            theta = (self.heading if nrm < 1e-8
                     else float(np.arctan2(delta[1], delta[0])))
            return pack_action(theta, go=0.0, stop=1.0)

        vec = self._geodesic_heading_vec()
        theta = float(np.arctan2(vec[1], vec[0]))
        delta_h = abs(float(np.arctan2(np.sin(theta - self.heading),
                                       np.cos(theta - self.heading))))
        aligned = delta_h <= (self.config.turn_then_go_deg * pi / 180.0)
        go = 1.0 if (aligned and not self._step_blocked(vec)) else 0.0
        return pack_action(theta, go=go, stop=0.0)

    def _advance_from(self, start: np.ndarray, unit: np.ndarray, max_cells: float):
        """Walk up to ``max_cells`` along ``unit``. Return (pos, hit, normal, moved)."""
        end = start + max_cells * unit
        sx, sy = self._cell(start)
        last = np.asarray(start, dtype=float)
        for x, y in bresenham((sx, sy), self._cell(end)):
            if (x, y) == (sx, sy):
                continue
            if self.world[y, x]:
                normal = last - np.array((float(x), float(y)))
                nrm = float(np.linalg.norm(normal))
                normal = normal / nrm if nrm > 1e-8 else None
                moved = float(np.linalg.norm(last - start))
                return last, True, normal, moved
            last = np.array((float(x), float(y)))
        return end, False, None, float(np.linalg.norm(end - start))

    def _cone_clearance_m(self, heading: float) -> float:
        """Privileged forward rays for reward only; never written into the observation."""
        clears = [
            _range_m(self.position, heading + deg * pi / 180.0, self.world,
                     CLEAR_RAY_MAX_M, self.resolution_m)
            for deg in CLEAR_RAY_DEG
        ]
        return float(min(clears))

    def _commanded_move(self, unit: np.ndarray) -> tuple[np.ndarray, bool]:
        """Partial step, then slide along the wall instead of aborting the episode.

        Contact normal comes from the occupancy hit, not from a rangefinder.
        Remaining travel is projected onto the wall tangent so the agent can
        keep moving in a corridor after a glancing collision.
        """
        step_cells = self.config.step_size_m / self.resolution_m
        pos, hit, normal, moved = self._advance_from(self.position, unit, step_cells)
        if not hit:
            return pos, False
        remaining = step_cells - moved
        if remaining < 1.0 or normal is None:
            return pos, True
        t1 = np.array((-normal[1], normal[0]))
        tn = float(np.linalg.norm(t1))
        if tn < 1e-8:
            return pos, True
        t_hat = t1 / tn
        # Slide along the tangent aligned with the commanded heading.
        # Geodesic-picking here was a BFS leak into executed dynamics.
        if float(np.dot(-t_hat, unit)) > float(np.dot(t_hat, unit)):
            t_hat = -t_hat
        cand, _, _, _ = self._advance_from(pos, t_hat, remaining)
        return cand, True

    def reset(self, *, seed: int | None = None, split: str = "train") -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        found = None
        for _ in range(12):
            self._select_building(self._sample_building(split))
            found = self._sample_start_source_pair()
            if found is not None:
                break
        if found is None:
            raise RuntimeError(
                f"No valid {self.config.difficulty} spawn on split={split} "
                f"(exception cases are rejected, not relaxed)")
        start, source, field = found
        self.source = source
        self.distance_field = field
        self.position = np.array(start, dtype=float)
        self.heading = self._sample_heading_not_facing(start, source)
        self.steps = 0
        self._start_position = self.position.copy()
        self._start_heading = self.heading
        self.last_direction = np.array(
            [np.cos(self.heading), np.sin(self.heading), 0.0], dtype=np.float32)
        self._last_collision = 0.0
        self._split = split
        self._spawn_info = self._spawn_metrics(
            self._cell(self.position), tuple(int(v) for v in self.source), field
        )
        self._remaining_distance = self._oracle_path_distance(self.position)
        self._path_length_m = 0.0
        obs = self._observation()
        return obs

    def step(self, direction: np.ndarray):
        """One of TURN / FORWARD / STOP. STOP preempts GO.

        Success is STOP with geodesic ≤ 1 m (Anderson / MAGNet). Walking
        through the disc without STOP does not count.
        """
        heading_vec, go, stop = unpack_action(direction)
        norm = float(np.linalg.norm(heading_vec))
        unit = heading_vec / norm if norm > 1e-8 else np.array(
            [np.cos(self.heading), np.sin(self.heading)])

        old_distance = self._remaining_distance
        old_position = self.position.copy()
        old_intensity = self._intensity
        self.heading = float(np.arctan2(unit[1], unit[0]))
        clipped = False
        collision = False
        moved = 0.0
        clearance_m = 0.0
        if go and not stop:
            clearance_m = self._cone_clearance_m(self.heading)
            self.position, clipped = self._commanded_move(unit)
            self._remaining_distance = self._oracle_path_distance(self.position)
            moved = float(np.linalg.norm(self.position - old_position))
            step_cells = self.config.step_size_m / self.resolution_m
            collision = bool(clipped and moved < 0.3 * step_cells)
        self._path_length_m += moved * self.resolution_m
        self.steps += 1
        reached = bool(stop and self._in_goal())
        # STOP is a terminal commit. A wrong STOP ends the episode so the
        # miss penalty applies once (non-terminal STOP stacked the penalty
        # and diverged the critic).
        terminated = reached or stop or self.steps >= self.config.max_steps
        progress_m = (old_distance - self._remaining_distance) * self.resolution_m
        moved_m = moved * self.resolution_m
        travel_frac = float(np.clip(moved_m / self.config.step_size_m, 0.0, 1.0))
        rf_only = bool(self.config.rf_only_reward)
        reward = SLACK_REWARD
        if not rf_only:
            reward += DISTANCE_REWARD_SCALE * progress_m
        if stop:
            if reached:
                reward += SUCCESS_REWARD
            else:
                remaining_geo_m = self._remaining_distance * self.resolution_m
                miss = STOP_MISS_BASE
                if not rf_only:
                    miss += STOP_MISS_DIST_SCALE * remaining_geo_m
                reward -= miss
        elif go:
            reward += MOVE_REWARD_SCALE * travel_frac
            if not rf_only:
                openness = float(np.clip(clearance_m / CLEAR_RAY_MAX_M, 0.0, 1.0))
                if not collision:
                    reward += OPEN_REWARD_SCALE * travel_frac * openness
            if collision:
                reward -= COLLISION_PENALTY
            elif clipped:
                reward -= GRAZE_PENALTY
        self.last_direction = np.array(
            (unit[0], unit[1], 0.0 if stop else float(go)), dtype=np.float32)
        self._last_collision = 1.0 if collision else (0.35 if clipped else 0.0)
        obs = self._observation()
        if not stop:
            reward += INTENSITY_REWARD_SCALE * (self._intensity - old_intensity)
        remaining_geo_m = self._remaining_distance * self.resolution_m
        info = {
            "reached": reached, "collision": collision, "stop": stop, "go": go,
            "steps": self.steps, "building": self.building_name,
            "difficulty": self.config.difficulty,
            "split": getattr(self, "_split", "train"),
            "remaining_geo_m": remaining_geo_m,
            "path_m": float(self._path_length_m),
        }
        info.update(getattr(self, "_spawn_info", {}))
        return obs, float(reward), terminated, info

    def render(self, trajectory: list[tuple[float, float]] | None = None):
        fig, ax = plt.subplots(figsize=(10, 7))
        ax.imshow(self.world, origin="upper", cmap="gray_r", interpolation="nearest")
        if trajectory:
            x, y = zip(*trajectory)
            ax.plot(x, y, color="deepskyblue", lw=2, label="policy trajectory")
        ax.scatter(*self.source, marker="*", s=190, c="crimson", label="RF source", zorder=3)
        ax.scatter(*self.position, s=70, c="lime", edgecolors="black", label="agent", zorder=3)
        ny, nx = self.world.shape
        ax.set(xlim=(0, nx - 1), ylim=(ny - 1, 0), aspect="equal",
               title=f"RF-only navigation -- {self.building_name}")
        ax.legend(loc="lower right")
        return fig

    def render_animation(self, trajectory: list[tuple[float, float]], interval: int = 80) -> FuncAnimation:
        fig, ax = plt.subplots(figsize=(10, 7))
        ax.imshow(self.world, origin="upper", cmap="gray_r", interpolation="nearest")
        ax.scatter(*self.source, marker="*", s=190, c="crimson", label="RF source", zorder=3)
        trail, = ax.plot([], [], color="deepskyblue", lw=2, label="policy trajectory")
        agent = ax.scatter([], [], s=90, c="lime", edgecolors="black", label="agent", zorder=4)
        step_text = ax.text(0.02, 0.98, "", transform=ax.transAxes, va="top",
                            bbox=dict(facecolor="white", alpha=0.75, edgecolor="none"))
        ny, nx = self.world.shape
        ax.set(xlim=(0, nx - 1), ylim=(ny - 1, 0), aspect="equal",
               title=f"RF-only navigation -- {self.building_name}")
        ax.legend(loc="lower right")

        def update(frame):
            xs, ys = zip(*trajectory[:frame + 1])
            trail.set_data(xs, ys)
            agent.set_offsets([trajectory[frame]])
            step_text.set_text(f"step {frame}/{len(trajectory) - 1}")
            return trail, agent, step_text

        return FuncAnimation(fig, update, frames=len(trajectory), interval=interval, repeat=False)
