"""Aggregate outputs/v3_protocol/eval/episodes_*.csv into paper tables.

Success: pooled over seeds with a Wilson 95% interval; seed mean ± std when
more than one seed. SPL: mean ± 1.96·SE. "unseen" pools val_unseen + test.
"""
from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import csv
import math
from collections import defaultdict

import numpy as np

EVAL = Path("outputs/v3_protocol/eval")
OUT = Path("outputs/v3_protocol")
SPLITS = ("train", "val_seen", "val_unseen", "test", "unseen")
DIFFS = ("easy", "modest", "hard")
METHOD_ORDER = ("teacher", "v2_dagger_easy", "v2_dagger", "v2_ilft", "v3_dagger", "v3_ilft")
LABELS = {
    "teacher": "Teacher (map BFS, privileged)",
    "v2_dagger_easy": "v2 DAgger-only (easy clone, zero-shot)",
    "v2_dagger": "v2 DAgger-only (per-difficulty)",
    "v2_ilft": "v2 DAgger+PPO (IL+FT)",
    "v3_dagger": "v3 DAgger-only (val-selected)",
    "v3_ilft": "v3 DAgger+PPO (IL+FT, val-selected)",
}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def load():
    rows = []
    for path in sorted(EVAL.glob("episodes_*.csv")):
        with path.open() as f:
            rows.extend(csv.DictReader(f))
    return rows


def summarise(rows):
    cells = defaultdict(list)
    for r in rows:
        key = (r["method"], r["difficulty"])
        cells[key + (r["split"],)].append(r)
        if r["split"] in ("val_unseen", "test"):
            cells[key + ("unseen",)].append(r)
    out = {}
    for key, eps in cells.items():
        succ = np.array([int(e["success"]) for e in eps])
        spl = np.array([float(e["spl"]) for e in eps])
        k, n = int(succ.sum()), len(succ)
        lo, hi = wilson(k, n)
        by_seed = defaultdict(list)
        for e in eps:
            by_seed[e["seed"]].append(int(e["success"]))
        seed_means = [np.mean(v) for v in by_seed.values()]
        out[key] = {
            "k": k, "n": n, "success": k / n, "lo": lo, "hi": hi,
            "spl": float(spl.mean()),
            "spl_ci": float(1.96 * spl.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0,
            "seeds": len(by_seed),
            "seed_std": float(np.std(seed_means)) if len(seed_means) > 1 else float("nan"),
            "walls": float(np.mean([float(e["walls"]) for e in eps])),
            "geo": float(np.mean([float(e["geo_m"]) for e in eps])),
        }
    return out


def fmt_succ(c):
    s = f"{c['success']*100:.1f} [{c['lo']*100:.0f}–{c['hi']*100:.0f}]"
    if c["seeds"] > 1:
        s += f" ±{c['seed_std']*100:.0f}"
    return s


def main():
    rows = load()
    if not rows:
        print("no episode CSVs under", EVAL)
        return
    table = summarise(rows)
    methods = [m for m in METHOD_ORDER if any(k[0] == m for k in table)]

    with (OUT / "summary.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "difficulty", "split", "n", "seeds", "success", "wilson_lo",
                    "wilson_hi", "seed_std", "spl", "spl_ci95", "geo_m", "walls"])
        for m in methods:
            for d in DIFFS:
                for s in SPLITS:
                    c = table.get((m, d, s))
                    if c:
                        w.writerow([m, d, s, c["n"], c["seeds"], f"{c['success']:.4f}",
                                    f"{c['lo']:.4f}", f"{c['hi']:.4f}", f"{c['seed_std']:.4f}",
                                    f"{c['spl']:.4f}", f"{c['spl_ci']:.4f}",
                                    f"{c['geo']:.3f}", f"{c['walls']:.2f}"])

    md = [
        "# ADWA RF source seeking — v3 results",
        "",
        "Success % with Wilson 95% CI in brackets; `±` = std across seeds. "
        "SPL uses the shortest path to the 1 m success disc (geo − 1 m), so SPL ≤ 1.",
        "Splits: train 8 maps · val_seen = Sands1+Sisters1 (also in train) · "
        "val_unseen = Sands2+Scioto1 · test = 7 never-seen maps · **unseen = val_unseen ∪ test**.",
        "",
    ]
    for d in DIFFS:
        md += [f"## {d}", "",
               "| method | n/cell | train | val_seen | val_unseen | test | **unseen** | SPL unseen |",
               "|---|---|---|---|---|---|---|---|"]
        for m in methods:
            cs = {s: table.get((m, d, s)) for s in SPLITS}
            if not any(cs.values()):
                continue
            n = cs["train"]["n"] if cs["train"] else "—"
            cells = [fmt_succ(cs[s]) if cs[s] else "—" for s in SPLITS]
            spl_u = (f"{cs['unseen']['spl']:.2f} ±{cs['unseen']['spl_ci']:.2f}"
                     if cs["unseen"] else "—")
            md.append(f"| {LABELS.get(m, m)} | {n} | " + " | ".join(cells) + f" | {spl_u} |")
        md.append("")
    (OUT / "RESULTS.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
