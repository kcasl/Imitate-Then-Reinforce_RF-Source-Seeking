"""E1 manifests (paired evaluation episodes) and E2 transition / demonstration data.

Episode shard format (``.npz``), one row per visited state, episodes concatenated:
  obs      [N, OBS_DIM] float32   o_t (policy input at t)
  act      [N] int8               executed a_t  (-1 on the final row of an episode)
  teacher  [N] int8               privileged label at o_t (STOP/move)
  geo      [N] float32            geodesic to source (labels / diagnostics only)
  los      [N] bool               clear line to source (diagnostics only)
  ep_start [E] int64, ep_len [E]  row offsets; each episode keeps its final o_T so
                                  (o_t, a_t, o_{t+1}) transitions are explicit
  ep_meta  json                   building / difficulty / split / noise / success
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from rfdyn import config as C
from rfdyn.vec import pool_map


# --------------------------------------------------------------------- E1
def _sample_eps(env, split, building, difficulty, n, seed):
    env.rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        try:
            ep = env.sample_episode(split, difficulty, buildings=(building,), max_buildings=3)
        except RuntimeError:
            continue
        ep["episode_id"] = f"{split}/{building}/{difficulty}/{i:03d}"
        out.append({k: (list(v) if isinstance(v, tuple) else v) for k, v in ep.items()})
    return out


def build_manifest(split: str, per_cell: int, seed: int, workers: int) -> list[dict]:
    """Fixed spawns per (building, difficulty). Same list is used by every method."""
    tasks = []
    for bi, b in enumerate(C.SPLITS[split]):
        for di, d in enumerate(C.DIFFICULTIES):
            tasks.append((split, b, d, per_cell, seed * 7919 + bi * 101 + di))
    eps = []
    for chunk in pool_map(_sample_eps, tasks, workers):
        eps.extend(chunk)
    return eps


def save_manifest(eps, path: Path, note: str = "") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cells = {}
    for e in eps:
        k = f"{e['building']}/{e['difficulty']}"
        cells[k] = cells.get(k, 0) + 1
    path.write_text(json.dumps({"note": note, "n": len(eps), "cells": cells, "episodes": eps},
                               default=float, indent=0))


def load_manifest(path: Path) -> list[dict]:
    return json.loads(Path(path).read_text())["episodes"]


# --------------------------------------------------------------------- E2
def _random_move(rng) -> int:
    # Forward-biased random walk with turns of both sizes.
    return int(rng.choice(C.MOVE_ACTIONS, p=(0.45, 0.18, 0.18, 0.095, 0.095)))


def _rollout(env, split, difficulty, mode, eps, seed, max_steps):
    """mode='demo': DART — execute a random move w.p. eps, label = teacher.
    mode='explore': random walk (eps ignored), no STOP, for dynamics only."""
    rng = np.random.default_rng(seed)
    env.rng = np.random.default_rng(seed + 1)
    obs, st, teach, ep = env.reset_full(None, split, difficulty)
    O, A, T, G, L = [obs], [], [teach], [st["geo_m"]], [st["los"]]
    info = {"reached": False}
    persist, last = 0, C.FORWARD
    for _ in range(max_steps):
        if mode == "demo":
            a = _random_move(rng) if rng.random() < eps else teach
        else:
            if persist <= 0:
                last = _random_move(rng)
                persist = int(rng.integers(1, 5)) if last == C.FORWARD else 1
            a, persist = last, persist - 1
        obs, r, done, info, st, teach = env.step_full(a)
        A.append(a)
        if a == C.STOP:
            break
        O.append(obs); T.append(teach); G.append(st["geo_m"]); L.append(st["los"])
        if done:
            break
    A.append(-1)
    if len(A) > len(O):          # terminated by STOP: no o_{t+1}
        A = A[:len(O)]
        A[-1] = C.STOP
    meta = {"building": ep["building"], "difficulty": ep["difficulty"], "split": split,
            "mode": mode, "eps": float(eps), "success": bool(info.get("reached", False)),
            "geo0": float(ep["geo_m"]), "los_blocked": bool(ep["los_blocked"])}
    return (np.asarray(O, np.float32), np.asarray(A, np.int8), np.asarray(T, np.int8),
            np.asarray(G, np.float32), np.asarray(L, bool), meta)


def collect(split, mode, n_per_diff, eps_choices, seed, workers, max_steps):
    tasks = []
    rng = np.random.default_rng(seed)
    for d in C.DIFFICULTIES:
        for i in range(n_per_diff):
            e = float(rng.choice(eps_choices))
            tasks.append((split, d, mode, e, int(rng.integers(2**31 - 1)), max_steps))
    return pool_map(_rollout, tasks, workers, seed_base=seed, chunksize=4)


def save_shard(episodes, path: Path) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    lens = np.array([len(e[0]) for e in episodes], np.int64)
    starts = np.concatenate(([0], np.cumsum(lens)[:-1]))
    np.savez(path,
             obs=np.concatenate([e[0] for e in episodes]),
             act=np.concatenate([e[1] for e in episodes]),
             teacher=np.concatenate([e[2] for e in episodes]),
             geo=np.concatenate([e[3] for e in episodes]),
             los=np.concatenate([e[4] for e in episodes]),
             ep_start=starts, ep_len=lens,
             ep_meta=np.array(json.dumps([e[5] for e in episodes])))
    metas = [e[5] for e in episodes]
    return {"episodes": len(episodes), "rows": int(lens.sum()),
            "transitions": int(sum((e[1] >= 1).sum() for e in episodes)),
            "success_rate": float(np.mean([m["success"] for m in metas])),
            "buildings": sorted({m["building"] for m in metas})}


class Shard:
    def __init__(self, path: Path):
        z = np.load(path, allow_pickle=False)
        self.obs, self.act, self.teacher = z["obs"], z["act"], z["teacher"]
        self.geo, self.los = z["geo"], z["los"]
        self.ep_start, self.ep_len = z["ep_start"], z["ep_len"]
        self.meta = json.loads(str(z["ep_meta"]))

    def __len__(self):
        return len(self.ep_len)
