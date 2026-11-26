"""Per-episode summaries, aggregation, and on-disk eval artefacts.

Failure taxonomy: success | early_stop (wrong STOP) | jam (>=10 wall hits and
<0.5 m geodesic change over the last 40 steps) | turn_loop (<15% FORWARD) | wander.
Recovery: after a wall hit, geodesic improves by >=0.5 m within 20 steps.
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from rfdyn import config as C


def summarize(ep: dict, acts: list[int], geo: np.ndarray, bump_t: list[int], info: dict,
              teacher_agree: float) -> dict:
    geo0, geo_f = float(ep["geo_m"]), float(geo[-1])
    success, path = int(info["reached"]), float(info["path_m"])
    a = np.asarray(acts)
    fwd = float((a == C.FORWARD).mean()) if len(a) else 0.0
    if success:
        cat = "success"
    elif info["stop"]:
        cat = "early_stop"
    elif info["n_bumps"] >= 10 and np.ptp(geo[-40:]) < 0.5:
        cat = "jam"
    elif fwd < 0.15:
        cat = "turn_loop"
    else:
        cat = "wander"
    rec = [float(geo[b:b + 21].min() <= geo[b] - 0.5) for b in bump_t]
    return {
        "episode_id": ep["episode_id"], "building": ep["building"], "difficulty": ep["difficulty"],
        "los_blocked": int(ep["los_blocked"]), "geo0_m": round(geo0, 3), "success": success,
        "stop": int(info["stop"]), "timeout": int(info["timeout"]), "steps": int(info["steps"]),
        "path_m": round(path, 3), "final_geo_m": round(geo_f, 3),
        "spl": round(success * geo0 / max(path, geo0), 4),
        "progress": round(float(np.clip((geo0 - geo_f) / max(geo0, 1e-3), 0, 1)), 4),
        "collisions": int(info["n_bumps"]), "fwd_frac": round(fwd, 3),
        "recovery_rate": round(float(np.mean(rec)), 3) if rec else "",
        "teacher_agree": round(teacher_agree, 3), "category": cat,
        "stop_remaining_m": round(geo_f, 3) if info["stop"] else "",
    }


def _block(rs: list[dict]) -> dict:
    if not rs:
        return {}
    cats: dict[str, int] = defaultdict(int)
    for r in rs:
        cats[r["category"]] += 1
    early = [r["stop_remaining_m"] for r in rs if r["category"] == "early_stop"]
    rec = [r["recovery_rate"] for r in rs if r["recovery_rate"] != ""]
    mean = lambda k: float(np.mean([r[k] for r in rs]))  # noqa: E731
    return {"n": len(rs), "sr": mean("success"), "spl": mean("spl"), "progress": mean("progress"),
            "collisions": mean("collisions"), "teacher_agree": mean("teacher_agree"),
            "recovery_rate": float(np.mean(rec)) if rec else None,
            "early_stop_remaining_m_median": float(np.median(early)) if early else None,
            "categories": dict(cats)}


def aggregate(rows: list[dict]) -> dict:
    out = {"all": _block(rows)}
    for key in ("difficulty", "building", "los_blocked"):
        for v in sorted({r[key] for r in rows}):
            out[f"{key}={v}"] = _block([r for r in rows if r[key] == v])
    diffs = [d for d in C.DIFFICULTIES if f"difficulty={d}" in out]
    out["macro_sr"] = float(np.mean([out[f"difficulty={d}"]["sr"] for d in diffs]))
    out["macro_spl"] = float(np.mean([out[f"difficulty={d}"]["spl"] for d in diffs]))
    return out


def format_summary(agg: dict) -> str:
    parts = [f"macroSR={agg['macro_sr']:.3f} macroSPL={agg['macro_spl']:.3f}"]
    for d in C.DIFFICULTIES:
        b = agg.get(f"difficulty={d}")
        if b:
            c = b["categories"]
            parts.append(f"{d}: SR={b['sr']:.2f} SPL={b['spl']:.2f} prog={b['progress']:.2f} "
                         f"[es={c.get('early_stop', 0)} jam={c.get('jam', 0)} "
                         f"tl={c.get('turn_loop', 0)} wd={c.get('wander', 0)}]")
    return " | ".join(parts)


def save_eval(rows: list[dict], agg: dict, out_dir: Path, tag: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"{tag}_episodes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out_dir / f"{tag}_summary.json").write_text(json.dumps(agg, indent=1))
