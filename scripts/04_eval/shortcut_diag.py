#!/usr/bin/env python3
"""H2 shortcut audit (v5 §7 analogue): Δ NLL when a feature group is shuffled
(across rows: breaks alignment, keeps marginals) or zeroed, on VAL-env demos.

Groups: cfr (CSI shape), rss, prev_action (one-hot a_{t-1}), motion (moved, bump).
v5 reference: prev_action shuffle Δheading-NLL = +3.35, CSI ≈ 0.
Output: results_v6/diagnostics/shortcut.json (+ per-run rows).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.nn import functional as F  # noqa: E402

from rfdyn import config as C  # noqa: E402
from rfdyn.data.episodes import EpisodeSet, load_shards  # noqa: E402
from rfdyn.models import load_policy  # noqa: E402
from rfdyn.runlog import device  # noqa: E402

GROUPS = {
    "cfr": slice(0, C.CFR_DIM),
    "rss": slice(C.CFR_DIM, C.CFR_DIM + 1),
    "prev_action": slice(C.CFR_DIM + 1, C.CFR_DIM + 1 + C.N_ACTIONS),
    "motion": slice(C.CFR_DIM + 1 + C.N_ACTIONS, C.OBS_DIM),
}


@torch.no_grad()
def nll(policy, obs, data, idx, mask):
    out, _ = policy.forward_seq(obs)
    teacher, act, geo = data.teacher[idx], data.act[idx], data.geo[idx]
    valid = mask & (act != -1)
    is_stop = teacher == C.STOP
    band = (geo > C.STOP_IGNORE_BAND[0]) & (geo <= C.STOP_IGNORE_BAND[1]) & ~is_stop
    mm = valid & ~is_stop
    sm = valid & ~band
    move = F.cross_entropy(out["move"][mm], teacher[mm] - 1).item()
    stop = F.binary_cross_entropy_with_logits(out["stop"][sm], is_stop[sm].float()).item()
    acc = (out["move"][mm].argmax(-1) + 1 == teacher[mm]).float().mean().item()
    return move, stop, acc


def main():
    dev = device()
    data = EpisodeSet(load_shards(["demo_val"], C.RESULTS / "data"), dev)
    idx, mask = data.padded(np.arange(len(data)))
    base_obs = data.obs[idx]
    rows = []
    runs = sorted(p for p in (C.RESULTS / "runs").glob("*_s*") if (p / "best_val.pt").exists())
    for run in runs:
        policy, _ = load_policy(run / "best_val.pt", dev)
        policy.eval()
        m0, s0, a0 = nll(policy, base_obs, data, idx, mask)
        row = {"run": run.name, "method": run.name.rsplit("_s", 1)[0], "move_nll": m0,
               "stop_nll": s0, "move_acc": a0}
        g = torch.Generator(device=dev).manual_seed(0)
        flat_valid = mask.reshape(-1)
        for name, sl in GROUPS.items():
            for mode in ("shuffle", "zero"):
                obs = base_obs.clone().reshape(-1, C.OBS_DIM)
                if mode == "zero":
                    obs[:, sl] = 0
                else:
                    v = torch.nonzero(flat_valid).squeeze(1)
                    perm = v[torch.randperm(len(v), device=dev, generator=g)]
                    obs[v, sl] = base_obs.reshape(-1, C.OBS_DIM)[perm][:, sl]
                m, s, a = nll(policy, obs.reshape(base_obs.shape), data, idx, mask)
                row[f"{mode}_{name}_dmove"] = m - m0
                row[f"{mode}_{name}_dstop"] = s - s0
                row[f"{mode}_{name}_dacc"] = a - a0
        rows.append(row)
        print(run.name, {k: round(v, 3) for k, v in row.items() if "shuffle" in k and "move" in k}, flush=True)
    by_method = {}
    for r in rows:
        by_method.setdefault(r["method"], []).append(r)
    summary = {m: {k: (float(np.mean([r[k] for r in rs])), float(np.std([r[k] for r in rs])))
                   for k in rs[0] if k not in ("run", "method")} | {"n_seeds": len(rs)}
               for m, rs in by_method.items()}
    out = C.RESULTS / "diagnostics" / "shortcut.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"rows": rows, "summary": summary,
                               "data": f"demo_val ({len(data)} episodes, VAL envs)"}, indent=1))


if __name__ == "__main__":
    main()
