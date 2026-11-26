#!/usr/bin/env python3
"""Re-evaluate existing runs on the VAL buildings only (no training, no TEST, no overwrite).

Uses each run's final choice (checkpoint + tau_stop from final.json) and evaluates the
`val` (180 ep) and `valL` (540 ep) manifests. Results go to results_v6/val_recheck/<run>.json;
final.json and eval/ are left untouched. The valL number is also compared with the value
logged at selection time (final.json "selection") as a reproducibility check.

  val_recheck.py --methods B4,P4 --seeds 7,11,23,29,31
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from rfdyn import config as C  # noqa: E402
from rfdyn.data.manifests import load_manifest  # noqa: E402
from rfdyn.eval.metrics import aggregate  # noqa: E402
from rfdyn.eval.rollout import run_manifest  # noqa: E402
from rfdyn.models import load_policy  # noqa: E402
from rfdyn.runlog import device  # noqa: E402
from rfdyn.sim.workers import VecEnv, default_workers  # noqa: E402

DIFFS = ("easy", "modest", "hard")
OUT = C.RESULTS / "val_recheck"


def summarize(agg):
    d = {k: 100 * agg[f"difficulty={k}"]["sr"] for k in DIFFS}
    d["macro_sr"] = 100 * agg["macro_sr"]
    d["macro_spl"] = 100 * agg["macro_spl"]
    d["n"] = agg["all"]["n"]
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", default="B4,P4")
    ap.add_argument("--seeds", default="7,11,23,29,31")
    ap.add_argument("--workers", type=int, default=default_workers())
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    dev = device()
    mans = {s: load_manifest(s) for s in ("val", "valL")}
    res = {}
    with VecEnv(args.workers, seed=4242) as vec:
        for m in args.methods.split(","):
            for s in args.seeds.split(","):
                run = C.RESULTS / "runs" / f"{m}_s{s}"
                fin = json.loads((run / "final.json").read_text())
                ck, tau = fin["checkpoint"], fin["tau_stop"]
                policy, _ = load_policy(run / ck, dev)
                r = {"checkpoint": ck, "tau_stop": tau}
                for split, man in mans.items():
                    r[split] = summarize(aggregate(run_manifest(policy, vec, man, dev, tau_stop=tau)))
                logged = fin["selection"].get(f"{ck}@{tau}", {}).get("macro_sr")
                r["valL_logged_macro_sr"] = None if logged is None else 100 * logged
                (OUT / f"{run.name}.json").write_text(json.dumps(r, indent=1))
                res[(m, s)] = r
                print(f"{run.name:8s} {ck:12s} tau={tau:<5} val macroSR {r['val']['macro_sr']:5.1f}  "
                      f"valL macroSR {r['valL']['macro_sr']:5.1f} (logged {r['valL_logged_macro_sr']:.1f})",
                      flush=True)
    # summary
    print("\nmean ± std over seeds (SR %)")
    for split in ("val", "valL"):
        for m in args.methods.split(","):
            rows = [res[(m, s)][split] for s in args.seeds.split(",")]
            cells = []
            for k in (*DIFFS, "macro_sr", "macro_spl"):
                v = [r[k] for r in rows]
                cells.append(f"{k}={st.mean(v):5.1f}±{st.stdev(v) if len(v) > 1 else 0:.1f}")
            print(f"  {split:4s} {m:4s} " + "  ".join(cells))
    (OUT / "summary.json").write_text(json.dumps({f"{m}_s{s}": r for (m, s), r in res.items()}, indent=1))


if __name__ == "__main__":
    main()
