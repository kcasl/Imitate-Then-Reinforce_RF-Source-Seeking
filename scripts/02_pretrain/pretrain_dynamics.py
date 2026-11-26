#!/usr/bin/env python3
"""E3: action-conditioned (or action-agnostic) CSI dynamics pretraining.

Unlabeled transitions from TRAIN envs only (demo + exploration rows; teacher
labels are not read). Metrics on VAL envs (unseen geometry).
Output: results_v6/runs/pretrain_<cond>_<phi>_s<seed>/
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from rfdyn import config as C  # noqa: E402
from rfdyn.data.episodes import EpisodeSet, load_shards  # noqa: E402
from rfdyn.runlog import RunLog, device  # noqa: E402
from rfdyn.train.dynamics import pretrain_dynamics  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--phi", default="cfr")
    ap.add_argument("--agnostic", action="store_true")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--data", default="demo_train,explore_train")
    args = ap.parse_args()
    cond = "agnostic" if args.agnostic else "actcond"
    run = C.RESULTS / "runs" / f"pretrain_{cond}_{args.phi}_s{args.seed}"
    log = RunLog(run)
    dev = device()
    train = EpisodeSet(load_shards(args.data.split(","), C.RESULTS / "data"), dev)
    val = EpisodeSet(load_shards(("demo_val", "explore_val"), C.RESULTS / "data"), dev)
    log(f"pretrain {cond} phi={args.phi} seed={args.seed} train_eps={len(train)} val_eps={len(val)}")
    m = pretrain_dynamics(train, val, run, phi=args.phi, conditioned=not args.agnostic,
                          steps=args.steps, seed=args.seed, log=log)
    log("train: " + json.dumps({k: v for k, v in m["train"].items()}))
    log("val_env: " + json.dumps({k: v for k, v in m["val_env"].items()}))


if __name__ == "__main__":
    main()
