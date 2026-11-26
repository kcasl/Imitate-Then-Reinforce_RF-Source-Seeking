"""v6 RF source-seeking environment.

Same ADWA floorplans, ray-traced 4x4 MIMO channel and spawn-difficulty bands
as v5 (adwa_env), with the v6 interface:

* discrete ego-frame actions (config.ACTIONS);
* observation = wideband CFR + RSS + ego proprioception (no pose, no time,
  no world heading, no simulator-internal path features);
* AWGN at the receiver noise floor (deep NLOS is noisy, not a clean -9 decade);
* teacher, geodesic, LOS are exposed only through ``info`` / ``teacher()``.
"""
from __future__ import annotations

from math import pi

import numpy as np

from adwa_env import DIFFICULTY_SPECS, _get_map_pool
from rfdyn import config as C
from rfdyn.sim.physics import (
    CHANNEL_NOISE_VAR, bfs_distance_field, count_wall_crossings, line_has_wall,
    wideband_cfr,
)


def wrap(a: float) -> float:
    return float((a + pi) % (2 * pi) - pi)


class RFSeekEnv:
    def __init__(self, seed: int = 0, reward_mode: str = "oracle", noise: bool = True):
        self.pool = _get_map_pool()
        for split, names in C.SPLITS.items():
            missing = [b for b in names if b not in self.pool]
            if missing:
                raise RuntimeError(f"{split} buildings missing: {missing}")
        self.rng = np.random.default_rng(seed)
        self.reward_mode = reward_mode
        self.noise = noise
        self.difficulty = "easy"
        self.split = "train"

    # ------------------------------------------------------------------ maps
    def _select(self, name: str) -> None:
        m = self.pool[name]
        self.building = name
        self.world = m["world"]
        self.free_cells = m["free_cells"]
        self.res = float(m["resolution_m"])

    def _cell(self, p) -> tuple[int, int]:
        ny, nx = self.world.shape
        return (int(np.clip(round(float(p[0])), 0, nx - 1)),
                int(np.clip(round(float(p[1])), 0, ny - 1)))

    def _wall_between(self, a, b) -> bool:
        ax, ay = self._cell(a)
        bx, by = self._cell(b)
        return bool(line_has_wall(ax, ay, bx, by, self.world))

    def geo_m(self, p=None) -> float:
        x, y = self._cell(self.position if p is None else p)
        d = int(self.field[y, x])
        if d < 0:   # rounding onto a wall pixel after a slide: use nearest free cell
            ny, nx = self.field.shape
            win = self.field[max(0, y - 3):min(ny, y + 4), max(0, x - 3):min(nx, x + 4)]
            ok = win[win >= 0]
            return float(ok.min()) * self.res if len(ok) else getattr(self, "_geo", 99.0)
        return d * self.res

    # ---------------------------------------------------------------- spawns
    def _spawn_metrics(self, start, source) -> dict:
        geo = float(self.field[start[1], start[0]]) * self.res
        euc = float(np.hypot(start[0] - source[0], start[1] - source[1])) * self.res
        return {
            "geo_m": geo, "euc_m": euc, "detour_ratio": geo / max(euc, 1e-3),
            "extra_m": geo - euc, "los_blocked": self._wall_between(start, source),
            "walls": int(count_wall_crossings(float(start[0]), float(start[1]),
                                              float(source[0]), float(source[1]), self.world)),
        }

    def _requires_detour(self, start, source) -> bool:
        if self._wall_between(start, source):
            return True
        geo = int(self.field[start[1], start[0]])
        manhattan = abs(start[0] - source[0]) + abs(start[1] - source[1])
        return geo >= manhattan + max(20, int(round(1.0 / self.res)))

    def _accept(self, start, source, spec) -> dict | None:
        m = self._spawn_metrics(start, source)
        if not (spec["min_m"] <= m["geo_m"] <= spec["max_m"]):
            return None
        if spec["require_los_blocked"] and not m["los_blocked"]:
            return None
        if spec["require_los_open"] and m["los_blocked"]:
            return None
        if not (spec["min_walls"] <= m["walls"] <= spec["max_walls"]):
            return None
        if spec["require_detour"] and not self._requires_detour(start, source):
            return None
        if not (spec["min_detour_ratio"] <= m["detour_ratio"] <= spec["max_detour_ratio"]):
            return None
        if not (spec["min_extra_m"] <= m["extra_m"] <= spec["max_extra_m"]):
            return None
        if m["geo_m"] > 0.85 * C.MAX_STEPS * C.STEP_M:
            return None
        return m

    def sample_episode(self, split: str, difficulty: str, max_buildings: int = 12,
                       buildings: tuple[str, ...] | None = None) -> dict:
        """Draw (building, start, source, heading) under the v5 difficulty bands."""
        spec = DIFFICULTY_SPECS[difficulty]
        names = buildings or C.SPLITS[split]
        for _ in range(max_buildings):
            self._select(names[int(self.rng.integers(len(names)))])
            cells = self.free_cells
            dmin, dmax = spec["min_m"] / self.res, spec["max_m"] / self.res
            for _ in range(60):
                i = int(self.rng.integers(len(cells)))
                source = (int(cells[i, 0]), int(cells[i, 1]))
                self.field = bfs_distance_field(self.world, source[0], source[1])
                d = self.field[cells[:, 1], cells[:, 0]]
                ok = np.flatnonzero((d >= dmin) & (d <= dmax))
                if len(ok) == 0:
                    continue
                for idx in self.rng.choice(ok, size=min(80, len(ok)), replace=False):
                    start = (int(cells[idx, 0]), int(cells[idx, 1]))
                    m = self._accept(start, source, spec)
                    if m is None:
                        continue
                    return {"building": self.building, "difficulty": difficulty, "split": split,
                            "start": start, "source": source,
                            "heading": self._heading_not_facing(start, source),
                            "noise_seed": int(self.rng.integers(2**31 - 1)), **m}
        raise RuntimeError(f"no {difficulty} spawn on {split}")

    def _heading_not_facing(self, start, source, cone_deg: float = 50.0) -> float:
        delta = np.asarray(source, float) - np.asarray(start, float)
        u = delta / max(np.linalg.norm(delta), 1e-8)
        for _ in range(40):
            h = float(self.rng.uniform(-pi, pi))
            if np.cos(h) * u[0] + np.sin(h) * u[1] < np.cos(np.deg2rad(cone_deg)):
                return h
        return float(np.arctan2(-delta[1], -delta[0]))

    # ----------------------------------------------------------------- reset
    def reset(self, split: str = "train", difficulty: str | None = None) -> np.ndarray:
        diff = difficulty or C.DIFFICULTIES[int(self.rng.integers(3))]
        return self.reset_to(self.sample_episode(split, diff))

    def reset_to(self, ep: dict) -> np.ndarray:
        self._select(ep["building"])
        self.episode = dict(ep)
        self.source = tuple(int(v) for v in ep["source"])
        self.field = bfs_distance_field(self.world, self.source[0], self.source[1])
        self.position = np.array(ep["start"], dtype=float)
        self.heading = float(ep["heading"])
        self.difficulty = ep["difficulty"]
        self.split = ep["split"]
        self.noise_rng = np.random.default_rng(int(ep.get("noise_seed", 0)))
        self.steps = 0
        self.path_m = 0.0
        self.prev_action = -1
        self.moved_frac = 0.0
        self.bump = 0.0
        self.last_bump_forward = False
        self.n_bumps = 0
        self._geo = self.geo_m()
        self._obs = self._observe()
        return self._obs

    # ----------------------------------------------------------- observation
    def _observe(self) -> np.ndarray:
        h, _ = wideband_cfr(self.position, self.source, self.world, self.heading, self.res)
        if self.noise:
            s = np.sqrt(CHANNEL_NOISE_VAR / 2)
            h = h + s * (self.noise_rng.standard_normal(h.shape)
                         + 1j * self.noise_rng.standard_normal(h.shape))
        p = float(np.mean(np.abs(h) ** 2)) + 1e-30
        self.rss_db = 10 * np.log10(p)
        hn = h / np.sqrt(p)
        c = hn[:, :, hn.shape[2] // 2].sum()
        if abs(c) > 1e-12:
            hn = hn * (np.conj(c) / abs(c))          # unknown carrier phase removed
        cfr = np.stack((hn.real, hn.imag)).astype(np.float32).ravel()
        prop = np.zeros(C.PROPRIO_DIM, dtype=np.float32)
        if self.prev_action >= 0:
            prop[self.prev_action] = 1.0
        prop[C.N_ACTIONS] = self.moved_frac
        prop[C.N_ACTIONS + 1] = self.bump
        rss = np.array([(self.rss_db + C.RSS_OFFSET_DB) / C.RSS_SCALE_DB], dtype=np.float32)
        return np.concatenate((cfr, rss, prop))

    # --------------------------------------------------------------- teacher
    def _geodesic_heading(self) -> float:
        """BFS look-ahead (one step) with a straight free chord — v5 teacher."""
        look = max(1, int(round(C.STEP_M / self.res)))
        x, y = self._cell(self.position)
        chain = [(x, y)]
        ny, nx = self.world.shape
        for _ in range(look):
            here = int(self.field[y, x])
            if here <= 0:
                break
            best, choices = here, []
            for px, py in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                if 0 <= px < nx and 0 <= py < ny and not self.world[py, px]:
                    d = int(self.field[py, px])
                    if 0 <= d < best:
                        best, choices = d, [(px, py)]
                    elif d == best and d < here:
                        choices.append((px, py))
            if not choices:
                break
            hx, hy = np.cos(self.heading), np.sin(self.heading)
            x, y = max(choices, key=lambda p: (p[0] - x) * hx + (p[1] - y) * hy)
            chain.append((x, y))
        chosen = chain[0]
        for cell in chain[1:]:
            if self._wall_between(self.position, cell):
                break
            chosen = cell
        if chosen == chain[0] and len(chain) > 1:
            chosen = chain[1]
        d = np.array(chosen, float) - self.position
        if np.linalg.norm(d) < 1e-8:
            d = np.asarray(self.source, float) - self.position
        return float(np.arctan2(d[1], d[0]))

    def teacher(self) -> int:
        if self._geo <= C.TEACHER_STOP_M:
            return C.STOP
        delta = np.degrees(wrap(self._geodesic_heading() - self.heading))
        if abs(delta) <= C.TEACHER_ALIGN_DEG:
            if self.last_bump_forward:       # jammed: rotate off the wall
                return C.TURN_L30 if delta >= 0 else C.TURN_R30
            return C.FORWARD
        if abs(delta) >= C.TEACHER_BIG_TURN_DEG:
            return C.TURN_L90 if delta > 0 else C.TURN_R90
        return C.TURN_L30 if delta > 0 else C.TURN_R30

    # ------------------------------------------------------------------ step
    def _advance(self, start, unit, max_cells):
        end = start + max_cells * unit
        sx, sy = self._cell(start)
        ex, ey = self._cell(end)
        last = np.asarray(start, float)
        dx, dy = abs(ex - sx), -abs(ey - sy)
        stx, sty = (1 if sx < ex else -1), (1 if sy < ey else -1)
        err, x, y = dx + dy, sx, sy
        while True:
            if (x, y) != (sx, sy):
                if self.world[y, x]:
                    n = last - np.array((x, y), float)
                    nn = np.linalg.norm(n)
                    return last, True, (n / nn if nn > 1e-8 else None), float(np.linalg.norm(last - start))
                last = np.array((x, y), float)
            if (x, y) == (ex, ey):
                break
            e2 = 2 * err
            if e2 >= dy:
                err += dy; x += stx
            if e2 <= dx:
                err += dx; y += sty
        return end, False, None, float(np.linalg.norm(end - start))

    def _move(self, unit):
        """0.3 m step; on contact slide along the wall tangent nearest the heading."""
        step = C.STEP_M / self.res
        pos, hit, normal, moved = self._advance(self.position, unit, step)
        if not hit:
            return pos, False
        rem = step - moved
        if rem < 1.0 or normal is None:
            return pos, True
        t = np.array((-normal[1], normal[0]))
        if np.dot(-t, unit) > np.dot(t, unit):
            t = -t
        pos, _, _, _ = self._advance(pos, t, rem)
        return pos, True

    def step(self, action: int):
        a = int(action)
        prev_geo, prev_rss = self._geo, self.rss_db
        moved_m, clipped, collision = 0.0, False, False
        if a == C.FORWARD:
            unit = np.array((np.cos(self.heading), np.sin(self.heading)))
            old = self.position.copy()
            self.position, clipped = self._move(unit)
            moved_m = float(np.linalg.norm(self.position - old)) * self.res
            collision = bool(clipped and moved_m < 0.3 * C.STEP_M)
        elif a in C.TURN_DEG:
            self.heading = wrap(self.heading + np.radians(C.TURN_DEG[a]))
        self.steps += 1
        self.path_m += moved_m
        self._geo = self.geo_m()
        stop = a == C.STOP
        reached = bool(stop and self._geo <= C.GOAL_RADIUS_M)
        done = stop or self.steps >= C.MAX_STEPS

        self.prev_action = a
        self.moved_frac = float(np.clip(moved_m / C.STEP_M, 0, 1)) if a == C.FORWARD else 0.0
        self.bump = 1.0 if collision else (0.35 if clipped else 0.0)
        self.last_bump_forward = bool(a == C.FORWARD and collision)
        self.n_bumps += int(collision)
        if not stop:
            self._obs = self._observe()

        r = C.R_SLACK
        if stop:
            r += C.R_SUCCESS if reached else C.R_WRONG_STOP
        else:
            if self.reward_mode == "oracle":
                r += C.R_PROGRESS * (prev_geo - self._geo)
            else:
                r += C.R_RSS * (self.rss_db - prev_rss)
            if collision:
                r += C.R_BUMP
        info = {
            "reached": reached, "stop": stop, "collision": collision, "steps": self.steps,
            "geo_m": self._geo, "path_m": self.path_m, "n_bumps": self.n_bumps,
            "timeout": bool(done and not stop),
        }
        return self._obs, float(r), bool(done), info

    # ------------------------------------------------------------ diagnostics
    def state(self) -> dict:
        """Privileged state for labels/diagnostics only (never an input)."""
        return {
            "geo_m": self._geo,
            "los": not self._wall_between(self.position, self.source),
            "x": float(self.position[0]), "y": float(self.position[1]),
            "heading": self.heading,
        }

    # --------------------------------------------------- worker conveniences
    def reset_full(self, ep: dict | None = None, split: str = "train",
                   difficulty: str | None = None):
        obs = self.reset_to(ep) if ep is not None else self.reset(split, difficulty)
        return obs, self.state(), self.teacher(), self.episode

    def step_full(self, action: int):
        obs, r, done, info = self.step(action)
        return obs, r, done, info, self.state(), (C.STOP if info["stop"] else self.teacher())
