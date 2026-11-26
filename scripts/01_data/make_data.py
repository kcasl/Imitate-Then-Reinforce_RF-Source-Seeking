#!/usr/bin/env python3
"""E1 manifests + E2 demonstration / exploration shards -> results_v6/{manifests,data}."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from rfdyn import config as C  # noqa: E402
from rfdyn.data.episodes import save_shard  # noqa: E402
from rfdyn.data.manifests import build_manifest, save_manifest  # noqa: E402
from rfdyn.data.scripted import collect  # noqa: E402
from rfdyn.sim.workers import default_workers  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=default_workers())
    ap.add_argument("--demo-per-diff", type=int, default=1200)
    ap.add_argument("--explore-per-diff", type=int, default=600)
    ap.add_argument("--only", default="", help="comma list of: manifests,demo,explore")
    ap.add_argument("--overwrite-manifests", action="store_true")
    args = ap.parse_args()
    only = set(filter(None, args.only.split(",")))
    want = lambda k: not only or k in only  # noqa: E731
    out = C.RESULTS
    log = {}
    t0 = time.time()
    if want("manifests"):
        for split, per_cell, seed, note in (
            ("val", 20, 101, "in-training checkpoint monitoring"),
            ("valL", 60, 404, "VAL-L: final checkpoint + STOP-threshold selection (val buildings)"),
            ("test", 50, 202, "LOCKED: final evaluation only"),
            ("train", 8, 303, "seen-environment eval (fresh spawns) for Δgen"),
        ):
            path = out / "manifests" / f"{split}.json"
            if path.exists() and not args.overwrite_manifests:
                print(f"manifest {split}: exists, kept (locked)", flush=True)
                continue
            eps = build_manifest(split, per_cell, seed, args.workers)
            save_manifest(eps, out / "manifests" / f"{split}.json", note)
            log[f"manifest_{split}"] = len(eps)
            print(f"manifest {split}: {len(eps)} episodes ({time.time()-t0:.0f}s)", flush=True)
    jobs = []
    if want("demo"):
        jobs += [("demo_train", "train", "demo", args.demo_per_diff, (0.0, 0.1, 0.2, 0.3), 11, C.MAX_STEPS),
                 ("demo_val", "val", "demo", 80, (0.0, 0.1, 0.2, 0.3), 12, C.MAX_STEPS)]
    if want("explore"):
        jobs += [("explore_train", "train", "explore", args.explore_per_diff, (1.0,), 13, 120),
                 ("explore_val", "val", "explore", 100, (1.0,), 14, 120)]
    for name, split, mode, n, eps, seed, max_steps in jobs:
        episodes = collect(split, mode, n, eps, seed, args.workers, max_steps)
        stats = save_shard(episodes, out / "data" / f"{name}.npz")
        log[name] = stats
        print(f"{name}: {stats} ({time.time()-t0:.0f}s)", flush=True)
    path = out / "data" / "provenance.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    old = json.loads(path.read_text()) if path.exists() else {}
    old.update(log)
    old["split"] = {k: list(v) for k, v in C.SPLITS.items()}
    path.write_text(json.dumps(old, indent=1))


if __name__ == "__main__":
    main()
