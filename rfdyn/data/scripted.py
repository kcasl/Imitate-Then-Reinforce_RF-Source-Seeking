"""E2: scripted data — DART expert demonstrations and random-walk exploration.

demo    : execute a random move w.p. eps, otherwise the teacher; label = teacher
          at every visited state (recovery / near-wall states without DAgger).
explore : forward-biased random walk without STOP; labels unused (dynamics only).
"""
from __future__ import annotations

import numpy as np

from rfdyn import config as C
from rfdyn.data.episodes import Episode
from rfdyn.sim.workers import pool_map

_MOVE_P = (0.45, 0.18, 0.18, 0.095, 0.095)     # FORWARD, ±30°, ±90°


def random_move(rng) -> int:
    return int(rng.choice(C.MOVE_ACTIONS, p=_MOVE_P))


def _rollout(env, split, difficulty, mode, eps, seed, max_steps) -> Episode:
    rng = np.random.default_rng(seed)
    env.rng = np.random.default_rng(seed + 1)
    obs, st, teach, ep = env.reset_full(None, split, difficulty)
    O, A, T, G, L = [obs], [], [teach], [st["geo_m"]], [st["los"]]
    info = {"reached": False}
    persist, last = 0, C.FORWARD
    for _ in range(max_steps):
        if mode == "demo":
            a = random_move(rng) if rng.random() < eps else teach
        else:
            if persist <= 0:
                last = random_move(rng)
                persist = int(rng.integers(1, 5)) if last == C.FORWARD else 1
            a, persist = last, persist - 1
        obs, _, done, info, st, teach = env.step_full(a)
        A.append(a)
        if a == C.STOP:
            break
        O.append(obs); T.append(teach); G.append(st["geo_m"]); L.append(st["los"])
        if done:
            break
    A = A + [-1] if len(A) < len(O) else A           # final row: no executed action
    meta = {"building": ep["building"], "difficulty": ep["difficulty"], "split": split,
            "mode": mode, "eps": float(eps), "success": bool(info.get("reached", False)),
            "geo0": float(ep["geo_m"]), "los_blocked": bool(ep["los_blocked"])}
    return Episode(np.asarray(O, np.float32), np.asarray(A, np.int8), np.asarray(T, np.int8),
                   np.asarray(G, np.float32), np.asarray(L, bool), meta)


def collect(split, mode, n_per_diff, eps_choices, seed, workers, max_steps) -> list[Episode]:
    rng = np.random.default_rng(seed)
    tasks = [(split, d, mode, float(rng.choice(eps_choices)), int(rng.integers(2**31 - 1)), max_steps)
             for d in C.DIFFICULTIES for _ in range(n_per_diff)]
    return pool_map(_rollout, tasks, workers, seed_base=seed, chunksize=4)
