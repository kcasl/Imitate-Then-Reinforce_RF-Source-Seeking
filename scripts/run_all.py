#!/usr/bin/env python3
"""Run the experiment matrix (rfdyn.methods x seeds) with dependency-aware parallel slots.

  run_all.py                                  # every arm, every seed
  run_all.py --groups v6.1 --seeds 7          # one group / one seed
  run_all.py --methods P3,P4 --budget 4 --gpus 0,1

A job is skipped when its output exists (final.json / dynamics_metrics.json) or when
another orchestrator holds its lock file (logs/<job>.lock with a live PID), so the
script can be relaunched at any time. Costs: IL/DAgger/pretrain = 1, PPO = 3.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rfdyn import config as C  # noqa: E402
from rfdyn import methods  # noqa: E402

PY = sys.executable
RUNS = C.RESULTS / "runs"
LOGS = C.RESULTS / "logs"
COST = {"il": 1, "dagger": 1, "ppo": 3, "pretrain": 1}


def _job(name, script, args, done, deps=(), cost=1):
    return {"name": name, "cmd": [PY, str(ROOT / script), *args], "done": RUNS / done,
            "deps": [RUNS / d for d in deps], "cost": cost}


def build(seeds, names) -> list[dict]:
    jobs, need_pre = [], set()
    for s in seeds:
        for n in names:
            m = methods.get(n)
            deps = []
            if m.kind == "il" and m.pretrain:
                deps.append(f"pretrain_{m.pretrain}_cfr_s{s}/dynamics_metrics.json")
                need_pre.add((m.pretrain, s))
            if m.init:
                deps.append(f"{methods.run_name(m.init, s)}/final.json")
            jobs.append(_job(methods.run_name(n, s), "scripts/03_train/train.py",
                             ["--method", n, "--seed", str(s)],
                             f"{methods.run_name(n, s)}/final.json", deps, COST[m.kind]))
    pre = [_job(f"pretrain_{c}_s{s}", "scripts/02_pretrain/pretrain_dynamics.py",
                ["--seed", str(s)] + (["--agnostic"] if c == "agnostic" else []),
                f"pretrain_{c}_cfr_s{s}/dynamics_metrics.json", cost=1) for c, s in sorted(need_pre)]
    return pre + jobs


def _locked(job) -> bool:
    lock = LOGS / f"{job['name']}.lock"
    if not lock.exists():
        return False
    try:
        os.kill(int(lock.read_text()), 0)
        return True
    except (ValueError, ProcessLookupError, PermissionError):
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default=",".join(map(str, C.SEEDS)))
    ap.add_argument("--methods", default="", help="comma list (default: all in --groups)")
    ap.add_argument("--groups", default="core,ablation,v6.1")
    ap.add_argument("--budget", type=int, default=8)
    ap.add_argument("--gpus", default="0")
    args = ap.parse_args()
    LOGS.mkdir(parents=True, exist_ok=True)
    groups = set(args.groups.split(","))
    names = (args.methods.split(",") if args.methods else
             [n for n, m in methods.METHODS.items() if m.group in groups])
    pending = [j for j in build([int(s) for s in args.seeds.split(",")], names)
               if not j["done"].exists() and not _locked(j)]
    gpus = [int(g) for g in args.gpus.split(",")]
    running: list[tuple[dict, subprocess.Popen]] = []
    print(f"{len(pending)} jobs pending: {[j['name'] for j in pending]}", flush=True)
    while pending or running:
        for j, p in list(running):
            if p.poll() is None:
                continue
            running.remove((j, p))
            (LOGS / f"{j['name']}.lock").unlink(missing_ok=True)
            ok = j["done"].exists()
            print(f"{time.strftime('%H:%M:%S')} {'DONE' if ok else 'FAILED'} {j['name']} rc={p.returncode}",
                  flush=True)
            if not ok:   # drop everything that depended on it
                pending = [q for q in pending if j["done"] not in q["deps"]]
        used = sum(j["cost"] for j, _ in running)
        for j in list(pending):
            if used + j["cost"] > args.budget or not all(d.exists() for d in j["deps"]):
                continue
            load = {g: sum(r["cost"] for r, _ in running if r["gpu"] == g) for g in gpus}
            j["gpu"] = min(gpus, key=load.get)
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(j["gpu"])}
            p = subprocess.Popen(j["cmd"], stdout=open(LOGS / f"{j['name']}.out", "w"),
                                 stderr=subprocess.STDOUT, cwd=ROOT, env=env)
            (LOGS / f"{j['name']}.lock").write_text(str(p.pid))
            running.append((j, p))
            pending.remove(j)
            used += j["cost"]
            print(f"{time.strftime('%H:%M:%S')} START {j['name']} gpu{j['gpu']}", flush=True)
        if pending and not running and not any(all(d.exists() for d in q["deps"]) for q in pending):
            print("blocked: unmet dependencies " + str([q["name"] for q in pending]), flush=True)
            break
        time.sleep(5)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
