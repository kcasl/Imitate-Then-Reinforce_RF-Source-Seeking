"""Evaluation protocol: VAL-only checkpoint selection and τ_stop calibration, then
one locked TEST evaluation (+ SEEN fresh spawns on training buildings)."""
from __future__ import annotations

import json
from pathlib import Path

from rfdyn.data.manifests import load_manifest
from rfdyn.eval.metrics import aggregate, format_summary, save_eval
from rfdyn.eval.rollout import run_manifest
from rfdyn.models import load_policy

TAU_GRID = (0.3, 0.5, 0.7, 0.85, 0.95, 0.99)


def val_score(agg: dict) -> tuple:
    """Selection key: macro-SR, tie-break macro-SPL."""
    return (round(agg["macro_sr"], 4), round(agg["macro_spl"], 4))


def evaluate_val(policy, vec, device, tau: float = 0.5) -> dict:
    return aggregate(run_manifest(policy, vec, load_manifest("val"), device, tau_stop=tau))


def finalize(run_dir: Path, vec, device, log, candidates=("best_val.pt", "last.pt"),
             select_on: str = "valL") -> dict:
    """Pick (checkpoint, τ_stop) jointly on VAL-L (540 val-building episodes), then
    evaluate TEST (locked) and SEEN exactly once with that choice.

    In-training selection uses the small VAL set (180) and is noisy (±0.05–0.15
    between neighbouring checkpoints); the final choice among the surviving
    candidates is therefore re-made on VAL-L to limit winner's-curse inflation.
    """
    manifest = load_manifest(select_on)
    best, choice, calib = None, None, {}
    for name in candidates:
        if not (run_dir / name).exists():
            continue
        policy, ck = load_policy(run_dir / name, device)
        for t in TAU_GRID:
            agg = aggregate(run_manifest(policy, vec, manifest, device, tau_stop=t))
            calib[f"{name}@{t}"] = {"macro_sr": agg["macro_sr"], "macro_spl": agg["macro_spl"],
                                    "step": ck.get("step")}
            log(f"{select_on} {name} tau={t}: {format_summary(agg)}")
            key = (val_score(agg), -abs(t - 0.5))
            if best is None or key > best:
                best, choice = key, (name, t, ck.get("step"))
    name, tau, step = choice
    log(f"selected {name} (step {step}) tau_stop={tau} on {select_on} (val buildings only)")
    policy, _ = load_policy(run_dir / name, device)
    out = {"checkpoint": name, "ckpt_step": step, "tau_stop": tau, "selected_on": select_on,
           "selection": calib}
    for split, tag in (("test", "test"), ("train", "seen")):
        rows = run_manifest(policy, vec, load_manifest(split), device, tau_stop=tau)
        agg = aggregate(rows)
        save_eval(rows, agg, run_dir / "eval", tag)
        out[tag] = {"macro_sr": agg["macro_sr"], "macro_spl": agg["macro_spl"],
                    "sr": agg["all"]["sr"], "spl": agg["all"]["spl"]}
        log(f"{tag.upper()}: {format_summary(agg)}")
    out["gen_gap_sr"] = out["seen"]["sr"] - out["test"]["sr"]
    (run_dir / "final.json").write_text(json.dumps(out, indent=1))
    return out
