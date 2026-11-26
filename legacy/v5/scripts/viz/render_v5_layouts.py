#!/usr/bin/env python3
"""Static layout figures for the v5 IL+FT note: map grid + metrics bars."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path("/data/jw_workspace/MIMO/MIMOPathFinder")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from adwa_env import TEST_BUILDINGS, TRAIN_BUILDINGS, VAL_UNSEEN_BUILDINGS
from adwa_maps import list_buildings, load_map

SICM = Path("/home/robust_lab/jw_workspace/SICM/paper")
OUT = SICM / "figs/v5_il_ft"
METRICS = SICM / "figs/v5_il_ft_metrics.json"


def map_split(name: str) -> str:
    if name in TRAIN_BUILDINGS:
        return "train"
    if name in VAL_UNSEEN_BUILDINGS:
        return "val-unseen"
    if name in TEST_BUILDINGS:
        return "test"
    return "other"


def render_map_grid():
    names = list_buildings()
    n = len(names)
    cols = 6
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(14.4, 2.35 * rows))
    axes = np.atleast_2d(axes)
    colors = {"train": "#2563eb", "val-unseen": "#d97706", "test": "#dc2626", "other": "#6b7280"}
    for i, name in enumerate(names):
        ax = axes[i // cols, i % cols]
        b = load_map(name)
        ax.imshow(b.world, origin="lower", cmap="gray_r", interpolation="nearest")
        split = map_split(name)
        ax.set_title(f"{name}\n{split}", fontsize=8, color=colors[split], pad=2)
        ax.set_xticks([]); ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color(colors[split])
            spine.set_linewidth(1.6)
        ny, nx = b.world.shape
        ax.set_xlabel(f"{nx*b.resolution_m:.1f}×{ny*b.resolution_m:.1f} m", fontsize=7)
    for j in range(n, rows * cols):
        axes[j // cols, j % cols].axis("off")
    fig.suptitle("ADWA occupancy maps  ·  train (blue) / val-unseen (amber) / test (red)",
                 fontsize=11)
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "adwa_map_grid.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    print("wrote", path)


def render_metrics():
    if not METRICS.is_file():
        print("no metrics json yet")
        return
    blob = json.loads(METRICS.read_text())
    diffs = ("easy", "modest", "hard")
    series = [
        ("no-SMT IL", "nomem_il", "#93c5fd"),
        ("no-SMT IL+FT", "nomem_ft", "#1d4ed8"),
        ("SMT IL", "smt_il", "#fca5a5"),
        ("SMT IL+FT", "smt_ft", "#b91c1c"),
    ]
    x = np.arange(len(diffs))
    width = 0.18
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2))
    for ax, metric, ylabel, ylim in (
        (axes[0], "success", "Test success", (0, 0.85)),
        (axes[1], "spl", "Test SPL", (0, 0.85)),
    ):
        for i, (lab, key, color) in enumerate(series):
            means, stds = [], []
            for d in diffs:
                rec = blob.get(f"{key}_{d}", {})
                means.append(float(rec.get(f"{metric}_mean", 0.0)))
                stds.append(float(rec.get(f"{metric}_std", 0.0)))
            ax.bar(x + (i - 1.5) * width, means, width, yerr=stds, capsize=3,
                   color=color, edgecolor="black", linewidth=0.4, label=lab)
        ax.set_xticks(x)
        ax.set_xticklabels(diffs)
        ax.set_ylabel(ylabel)
        ax.set_ylim(*ylim)
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)
    axes[0].legend(fontsize=8, ncol=2, loc="upper right")
    fig.suptitle("Protocol v5  ·  5 seeds {7,11,23,29,31}  ·  mean ± std  ·  held-out buildings",
                 fontsize=11)
    fig.tight_layout()
    path = OUT / "metrics_bars.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    print("wrote", path)


if __name__ == "__main__":
    render_map_grid()
    render_metrics()
