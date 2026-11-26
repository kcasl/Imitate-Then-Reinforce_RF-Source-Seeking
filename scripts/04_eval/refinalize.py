#!/usr/bin/env python3
"""Re-run the final selection + locked evaluation for existing runs (no training).

Used when the selection protocol changes so every arm is judged by the same rule.
The previous final.json is kept as final_<tag>.json.

  refinalize.py --runs all          # every results_v6/runs/*_s*/ with best_val.pt
  refinalize.py --runs P1_s7,B1_s7
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from rfdyn import config as C  # noqa: E402
from rfdyn.eval.protocol import finalize  # noqa: E402
from rfdyn.runlog import RunLog, device  # noqa: E402
from rfdyn.sim.workers import VecEnv, default_workers  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="all")
    ap.add_argument("--workers", type=int, default=default_workers())
    ap.add_argument("--backup-tag", default="v6.0")
    args = ap.parse_args()
    root = C.RESULTS / "runs"
    runs = (sorted(p for p in root.glob("*_s*") if (p / "best_val.pt").exists() and not p.name.startswith("pretrain"))
            if args.runs == "all" else [root / r for r in args.runs.split(",")])
    dev = device()
    with VecEnv(args.workers, seed=4242) as vec:
        for run in runs:
            if (run / "final.json").exists() and not (run / f"final_{args.backup_tag}.json").exists():
                shutil.copy(run / "final.json", run / f"final_{args.backup_tag}.json")
            log = RunLog(run)
            log(f"refinalize (protocol: select on valL; previous kept as final_{args.backup_tag}.json)")
            res = finalize(run, vec, dev, log)
            print(f"{run.name}: test macroSR {res['test']['macro_sr']:.3f} ({res['checkpoint']}, tau {res['tau_stop']})",
                  flush=True)


if __name__ == "__main__":
    main()
