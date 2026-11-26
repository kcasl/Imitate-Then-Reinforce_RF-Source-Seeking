"""E1: fixed evaluation episodes per (building, difficulty), shared by every method."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from rfdyn import config as C
from rfdyn.sim.workers import pool_map


def _sample_cell(env, name, building, difficulty, n, seed):
    split = C.MANIFEST_SPLIT[name]
    env.rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        try:
            ep = env.sample_episode(split, difficulty, buildings=(building,), max_buildings=3)
        except RuntimeError:          # e.g. Edgemere has no hard spawn
            continue
        ep["episode_id"] = f"{name}/{building}/{difficulty}/{i:03d}"
        out.append({k: (list(v) if isinstance(v, tuple) else v) for k, v in ep.items()})
    return out


def build_manifest(name: str, per_cell: int, seed: int, workers: int) -> list[dict]:
    """name in config.MANIFEST_SPLIT (e.g. 'valL' draws extra spawns on the VAL buildings)."""
    split = C.MANIFEST_SPLIT[name]
    tasks = [(name, b, d, per_cell, seed * 7919 + bi * 101 + di)
             for bi, b in enumerate(C.SPLITS[split]) for di, d in enumerate(C.DIFFICULTIES)]
    return [e for chunk in pool_map(_sample_cell, tasks, workers) for e in chunk]


def save_manifest(eps: list[dict], path: Path, note: str = "") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cells: dict[str, int] = {}
    for e in eps:
        k = f"{e['building']}/{e['difficulty']}"
        cells[k] = cells.get(k, 0) + 1
    path.write_text(json.dumps({"note": note, "n": len(eps), "cells": cells, "episodes": eps},
                               default=float, indent=0))


def load_manifest(name: str) -> list[dict]:
    return json.loads((C.RESULTS / "manifests" / f"{name}.json").read_text())["episodes"]
