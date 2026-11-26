#!/usr/bin/env python3
"""Paper trajectory figures matched to Table `tab:main_sr` (baselines vs. IL -> RL fine-tuning).

  fig_method_grid   rows = unseen test episodes (easy / modest / hard), columns = methods;
                    baselines (no RL FT) in cool colours, proposed (IL -> RL FT) in warm colours.
  fig_rlft_effect   same episode, IL policy (dashed) vs. the same policy after RL fine-tuning
                    (solid); top row IL (DAgger), bottom row Dyn(B) + IL (DAgger).

Background: noiseless ray-traced RSS of the source (dB, relative to its maximum in the crop),
shown as a light grey field with 5 dB iso-contours. Policies are replayed with the checkpoint and
VAL-calibrated tau_stop from final.json (seed 7); the per-episode noise seed makes replays
deterministic and every replay outcome is checked against the evaluation CSV.
Output: paper/figs/qual/fig_method_grid.{pdf,png}, fig_rlft_effect.{pdf,png}
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib import patheffects as pe  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from make_qual_figs import rollout, teacher_rollout  # noqa: E402
from rfdyn import config as C  # noqa: E402
from rfdyn.data.manifests import load_manifest  # noqa: E402
from rfdyn.models import load_policy  # noqa: E402
from rfdyn.runlog import device  # noqa: E402
from rfdyn.sim.env import RFSeekEnv  # noqa: E402
from rfdyn.sim.physics import warmup, wideband_cfr  # noqa: E402

OUT = ROOT / "paper" / "figs" / "qual"
RUNS = C.RESULTS / "runs"

for f in Path("/usr/share/fonts/opentype/urw-base35").glob("NimbusRoman-*.otf"):
    font_manager.fontManager.addfont(str(f))
plt.rcParams.update({"font.family": "Nimbus Roman", "mathtext.fontset": "stix", "font.size": 7.5,
                     "axes.linewidth": 0.5})

INK, INK2 = "#1a1a1a", "#6b6b6b"
WALL, FLOOR_LO, FLOOR_HI = "#3b3b3b", "#c9ced4", "#ffffff"
GOAL = "#2f9e44"
# Paul Tol "vibrant" (colour-blind safe): cool = baselines, warm = proposed (IL -> RL FT)
M = {  # key: (label, colour, group)
    "B1": ("IL (BC)", "#8a8a8a", "base"),
    "B3": ("IL (DAgger)", "#33bbee", "base"),
    "P3": ("Dyn + IL (DAgger)", "#0077bb", "base"),
    "B4": ("IL (DAgger) + RL FT", "#ee7733", "prop"),
    "P4": ("Dyn + IL (DAgger) + RL FT", "#cc3311", "prop"),
}
FAIL_NAME = {"early_stop": "early STOP", "jam": "stuck at wall", "wander": "wandering",
             "turn_loop": "turning in place", "timeout": "timeout"}
MK_START = dict(marker="s", ms=5.0, color="white", mec=INK, mew=1.1)
MK_SRC = dict(marker="*", ms=9.5, color="#ffd43b", mec=INK, mew=0.6)
MK_OK = dict(marker="o", ms=4.8, mec=INK, mew=0.6)       # colour = method colour
MK_FAIL = dict(marker="X", ms=6.0, mec="white", mew=0.6)
HALO = [pe.Stroke(linewidth=2.6, foreground="white", alpha=0.9), pe.Normal()]


# ------------------------------------------------------------------ data
class Ctx:
    def __init__(self, seed):
        self.dev, self.seed = device(), seed
        self.env = RFSeekEnv(seed=0)
        self.eps = {e["episode_id"]: e for e in load_manifest("test")}
        self.pol, self.csv, self.mismatch, self.cache = {}, {}, [], {}

    def row(self, key, eid):
        if key not in self.csv:
            f = RUNS / f"{key}_s{self.seed}" / "eval" / "test_episodes.csv"
            self.csv[key] = {r["episode_id"]: r for r in csv.DictReader(open(f))}
        return self.csv[key][eid]

    def run(self, key, eid):
        if (key, eid) in self.cache:
            return self.cache[(key, eid)]
        if key not in self.pol:
            d = RUNS / f"{key}_s{self.seed}"
            fin = json.loads((d / "final.json").read_text())
            p, _ = load_policy(d / fin["checkpoint"], self.dev)
            p.eval()
            self.pol[key] = (p, fin["tau_stop"])
        p, tau = self.pol[key]
        tr = rollout(p, self.env, self.eps[eid], tau, self.dev)
        r = self.row(key, eid)
        ok = r["success"] == "1"
        tr["category"], tr["spl"] = r["category"], float(r["spl"])
        print(f"  {key:3s} {eid:28s} replay={'S' if tr['reached'] else 'F'} eval={'S' if ok else 'F'} "
              f"steps={tr['steps']:3d} spl={tr['spl']:.2f} {r['category']}", flush=True)
        tr["match"] = ok == tr["reached"]
        self.cache[(key, eid)] = tr
        return tr

    def pick(self, cands, keys):
        """First candidate whose replay reproduces the evaluation outcome for every method."""
        for e in cands:
            if all(self.run(k, e)["match"] for k in keys):
                return e
            print(f"  skip {e}: replay differs from eval", flush=True)
        raise RuntimeError("no reproducible candidate")


class Scene:
    """One episode: fixed-aspect map crop, RSS field, teacher + policy rollouts."""

    def __init__(self, ctx, eid, keys, aspect=1.15, pad_m=0.8, rss_step=4):
        self.eid, self.ep = eid, ctx.eps[eid]
        self.trs = {k: ctx.run(k, eid) for k in keys}
        ctx.mismatch += [(k, eid) for k, t in self.trs.items() if not t["match"]]
        self.geo0 = float(ctx.row(keys[0], eid)["geo0_m"])
        env = ctx.env
        self.tch = teacher_rollout(env, self.ep)
        self.res, self.src, world = env.res, env.source, env.world
        ny, nx = world.shape
        pts = list(self.trs.values()) + [self.tch]
        xs = np.concatenate([t["x"] for t in pts] + [[self.src[0]]])
        ys = np.concatenate([t["y"] for t in pts] + [[self.src[1]]])
        pad = pad_m / self.res
        x0, x1, y0, y1 = xs.min() - pad, xs.max() + pad, ys.min() - pad, ys.max() + pad
        w, h = x1 - x0, y1 - y0
        if w / h < aspect:   # widen
            cx, w = (x0 + x1) / 2, h * aspect
            x0, x1 = cx - w / 2, cx + w / 2
        else:                # heighten
            cy, h = (y0 + y1) / 2, w / aspect
            y0, y1 = cy - h / 2, cy + h / 2

        def clamp(a, b, n):
            span = min(b - a, n)
            a = min(max(a, 0), n - span)
            return int(a), int(a + span)
        x0, x1 = clamp(x0, x1, nx)
        y0, y1 = clamp(y0, y1, ny)
        self.img = world[y0:y1, x0:x1]
        self.aspect = (x1 - x0) / (y1 - y0)
        self.ext = [x0 * self.res, x1 * self.res, y0 * self.res, y1 * self.res]
        # noiseless RSS field on a coarse grid (cells)
        s = int(rss_step / (100 * self.res)) if self.res < 0.05 else 1
        s = max(s, 1) * 1  # rss_step in cm
        gx, gy = np.arange(x0, x1, s), np.arange(y0, y1, s)
        f = np.full((len(gy), len(gx)), np.nan)
        for j, y in enumerate(gy):
            for i, x in enumerate(gx):
                if not world[y, x]:
                    hh, _ = wideband_cfr((float(x), float(y)), self.src, world, 0.0, self.res)
                    f[j, i] = 10 * np.log10(np.mean(np.abs(hh) ** 2) + 1e-30)
        self.rss = f - np.nanmax(f)
        self.rss_ext = [gx[0] * self.res, (gx[-1] + s) * self.res, gy[0] * self.res, (gy[-1] + s) * self.res]
        print(f"  scene {eid}: crop {w * self.res:.1f}x{h * self.res:.1f} m, rss grid {f.shape}", flush=True)

    @property
    def los(self):
        return "NLOS" if int(self.ep.get("los_blocked", self.ep["difficulty"] != "easy")) else "LOS"


# ------------------------------------------------------------------ drawing
def _blur(f, sigma):
    """NaN-aware separable Gaussian blur (normalised convolution) in dB of mean power."""
    k = np.arange(-3 * sigma, 3 * sigma + 1)
    g = np.exp(-0.5 * (k / sigma) ** 2)
    m = np.isfinite(f)
    p = np.where(m, 10 ** (np.nan_to_num(f) / 10), 0.0)
    w = m.astype(float)
    for ax in (0, 1):
        p = np.apply_along_axis(lambda v: np.convolve(v, g, "same"), ax, p)
        w = np.apply_along_axis(lambda v: np.convolve(v, g, "same"), ax, w)
    out = 10 * np.log10(np.maximum(p / np.maximum(w, 1e-9), 1e-12))
    return np.where(m, out, np.nan)


def free_corner(sc: Scene, pts, wfrac=0.30, hfrac=0.16):
    """Corner of the crop with the fewest trajectory points (for the scale bar)."""
    e = sc.ext
    w, h = e[1] - e[0], e[3] - e[2]
    best = None
    for cx, cy in ((1, 0), (0, 0), (1, 1), (0, 1)):
        xa = e[1] - wfrac * w if cx else e[0]
        ya = e[3] - hfrac * h if cy else e[2]
        n = int(((pts[:, 0] >= xa) & (pts[:, 0] <= xa + wfrac * w) &
                 (pts[:, 1] >= ya) & (pts[:, 1] <= ya + hfrac * h)).sum())
        if best is None or n < best[0]:
            best = (n, cx, cy)
    return best[1:]


def draw_map(ax, sc: Scene, scalebar=False, pts=None):
    e = sc.ext
    if not hasattr(sc, "rss_s"):
        sc.rss_s = _blur(sc.rss, sigma=6)          # ~25 cm: removes small-scale fading speckle
        sc.rss_s -= np.nanmax(sc.rss_s)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("rss", [FLOOR_LO, "#eef1f4", FLOOR_HI])
    ax.imshow(np.clip(sc.rss_s, -30, 0), cmap=cmap, vmin=-30, vmax=0, origin="lower", extent=sc.rss_ext,
              interpolation="bilinear", zorder=0)
    gx = np.linspace(sc.rss_ext[0], sc.rss_ext[1], sc.rss_s.shape[1])
    gy = np.linspace(sc.rss_ext[2], sc.rss_ext[3], sc.rss_s.shape[0])
    ax.contour(gx, gy, np.nan_to_num(sc.rss_s, nan=-99), levels=[-20, -10], colors="#a9b1ba",
               linewidths=0.4, linestyles="-", zorder=1)
    wall = np.ma.masked_where(~sc.img, np.ones_like(sc.img, float))
    ax.imshow(wall, cmap=matplotlib.colors.ListedColormap([WALL]), origin="lower", extent=e,
              interpolation="nearest", zorder=2)
    sx, sy = sc.src[0] * sc.res, sc.src[1] * sc.res
    ax.add_patch(plt.Circle((sx, sy), C.GOAL_RADIUS_M, fc=GOAL, alpha=0.13, lw=0, zorder=3))
    ax.add_patch(plt.Circle((sx, sy), C.GOAL_RADIUS_M, fill=False, ec=GOAL, lw=0.7, ls=(0, (2, 1.4)), zorder=3))
    ax.plot(sx, sy, zorder=20, **MK_SRC)
    ax.set_xlim(e[0], e[1]); ax.set_ylim(e[2], e[3])
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("#9a9a9a"); s.set_linewidth(0.5)
    if scalebar:
        w, h = e[1] - e[0], e[3] - e[2]
        L = 2 if w > 5 else 1
        allp = np.concatenate([np.c_[t["x"], t["y"]] * sc.res for t in [*sc.trs.values(), sc.tch]]
                              + [[[sx, sy]]])
        cx, cy = free_corner(sc, allp)
        bx = e[1] - 0.05 * w - L if cx else e[0] + 0.05 * w
        by = e[3] - 0.09 * h if cy else e[2] + 0.05 * h
        ax.plot([bx, bx + L], [by, by], color=INK, lw=1.4, solid_capstyle="butt", zorder=25,
                path_effects=[pe.Stroke(linewidth=3.0, foreground="white"), pe.Normal()])
        ax.text(bx + L / 2, by + 0.015 * h, f"{L} m", ha="center", va="bottom", fontsize=6.2, zorder=25,
                path_effects=[pe.withStroke(linewidth=2.0, foreground="white")])


def draw_start(ax, sc: Scene):
    x, y = sc.tch["x"][0] * sc.res, sc.tch["y"][0] * sc.res
    ax.plot(x, y, zorder=21, **MK_START)


def draw_teacher(ax, sc: Scene):
    ax.plot(sc.tch["x"] * sc.res, sc.tch["y"] * sc.res, color=INK, lw=0.7, ls=(0, (0.6, 1.4)),
            dash_capstyle="round", alpha=0.75, zorder=4)


def draw_traj(ax, sc: Scene, tr, color, ls="-", lw=1.6, z=6, alpha=1.0):
    x, y = tr["x"] * sc.res, tr["y"] * sc.res
    ax.plot(x, y, color=color, lw=lw, ls=ls, alpha=alpha, zorder=z, solid_capstyle="round",
            solid_joinstyle="round", dash_capstyle="round", path_effects=HALO)
    if tr["reached"]:
        ax.plot(x[-1], y[-1], color=color, zorder=z + 1, **MK_OK)
    else:
        ax.plot(x[-1], y[-1], color=color, zorder=z + 1, **MK_FAIL)


OK_C, BAD_C = "#1f7a3a", "#b3261e"


def outcome(tr):
    """(text, colour) shown under a panel."""
    if tr["reached"]:
        return f"$\\checkmark$ success, SPL {tr['spl']:.2f}", OK_C
    return "$\\times$ " + FAIL_NAME.get(tr["category"], tr["category"]), BAD_C


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight",
                    pad_inches=0.02)
    plt.close(fig)
    print("saved", OUT / f"{name}.pdf")


def common_handles():
    return [Line2D([], [], color=INK, lw=0.8, ls=(0, (0.6, 1.4)), label="geodesic teacher (ref.)"),
            Line2D([], [], ls="", label="start", **MK_START),
            Line2D([], [], ls="", label="RF source (1 m goal)", **MK_SRC),
            Line2D([], [], ls="", color=INK2, label="STOP inside goal", **MK_OK),
            Line2D([], [], ls="", color=INK2, label="failure", **MK_FAIL)]


def rss_note(fig, y):
    fig.text(0.5, y, "Floor shading: ray-traced RSS of the source (white = strong; contours at "
             "$-$10 / $-$20 dB from the peak)", ha="center", va="bottom", fontsize=6.2, color=INK2,
             style="italic")


# ------------------------------------------------------------------ figures
def fig_method_grid(ctx, eids, keys=("B1", "B3", "P3", "B4", "P4")):
    scenes = [Scene(ctx, e, keys, aspect=1.6) for e in eids]
    nr, nc = len(scenes), len(keys)
    W = 7.16
    lm, rm, gap, hgap, ggap = 0.30, 0.02, 0.05, 0.20, 0.12
    cw = (W - lm - rm - gap * (nc - 1) - ggap) / nc
    top, bot = 0.52, 0.52
    rh = [cw / sc.aspect for sc in scenes]
    H = top + bot + sum(rh) + (nr - 1) * hgap + 0.12
    fig = plt.figure(figsize=(W, H))
    print(f"  grid figure {W:.2f} x {H:.2f} in, aspects {[round(sc.aspect, 2) for sc in scenes]}")
    nb = sum(M[k][2] == "base" for k in keys)
    xs, x = [], lm
    for j in range(nc):
        if j == nb:
            x += ggap
        xs.append(x)
        x += cw + gap
    for i, sc in enumerate(scenes):
        yb = H - top - sum(rh[:i + 1]) - i * hgap
        for j, k in enumerate(keys):
            ax = fig.add_axes([xs[j] / W, yb / H, cw / W, rh[i] / H])
            draw_map(ax, sc, scalebar=(j == nc - 1))
            draw_teacher(ax, sc)
            tr = sc.trs[k]
            draw_traj(ax, sc, tr, M[k][1])
            draw_start(ax, sc)
            t, c = outcome(tr)
            ax.text(0.5, -0.025, t, transform=ax.transAxes, ha="center", va="top", fontsize=6.6, color=c)
            if i == 0:
                ax.text(0.5, 1.045, M[k][0], transform=ax.transAxes, ha="center", va="bottom",
                        fontsize=7.0, color=INK, weight="bold")
                ax.plot([0.10, 0.90], [1.022, 1.022], transform=ax.transAxes, color=M[k][1], lw=2.4,
                        solid_capstyle="round", clip_on=False)
        d = sc.ep["difficulty"]
        fig.text((lm - 0.11) / W, (yb + rh[i] / 2) / H,
                 f"{d.capitalize()}  ({sc.los}, {sc.geo0:.1f} m)\n{sc.ep['building']}",
                 rotation=90, ha="center", va="center", fontsize=7.0, linespacing=1.3)
    yb = (H - top + 0.30) / H
    for g, lab, col in (("base", "Baselines (no RL fine-tuning)", "#0077bb"),
                        ("prop", r"Proposed (IL $\rightarrow$ RL fine-tuning)", "#cc3311")):
        js = [j for j, k in enumerate(keys) if M[k][2] == g]
        x0, x1 = xs[js[0]] / W, (xs[js[-1]] + cw) / W
        fig.add_artist(Line2D([x0, x0, x1, x1], [yb - 0.010, yb, yb, yb - 0.010], color=col, lw=0.8,
                              transform=fig.transFigure))
        fig.text((x0 + x1) / 2, yb + 0.005, lab, ha="center", va="bottom", fontsize=7.6, color=col,
                 weight="bold")
    fig.legend(handles=common_handles(), loc="lower center", ncol=5, frameon=False, fontsize=6.8,
               bbox_to_anchor=(0.5, 0.0), handletextpad=0.4, columnspacing=1.4)
    rss_note(fig, 0.24 / H)
    save(fig, "fig_method_grid")


def fig_rlft_effect(ctx, eids, pairs=(("B3", "B4"), ("P3", "P4"))):
    keys = [k for p in pairs for k in p]
    scenes = [Scene(ctx, e, keys) for e in eids]
    nr, nc = len(pairs), len(scenes)
    W = 7.16
    lm, rm, gap, hgap = 0.32, 0.02, 0.06, 0.36
    avail = W - lm - rm - gap * (nc - 1)
    rh = avail / sum(sc.aspect for sc in scenes)           # common row height, widths follow aspect
    ws = [rh * sc.aspect for sc in scenes]
    top, bot = 0.30, 0.50
    H = top + bot + nr * rh + (nr - 1) * hgap + 0.30
    fig = plt.figure(figsize=(W, H))
    for i, (a, b) in enumerate(pairs):
        yb = H - top - (i + 1) * rh - i * hgap
        x = lm
        for j, sc in enumerate(scenes):
            ax = fig.add_axes([x / W, yb / H, ws[j] / W, rh / H])
            x += ws[j] + gap
            draw_map(ax, sc, scalebar=(j == nc - 1 and i == 0))
            draw_teacher(ax, sc)
            draw_traj(ax, sc, sc.trs[a], M[a][1], ls=(0, (2.2, 1.3)), lw=1.3, z=6)
            draw_traj(ax, sc, sc.trs[b], M[b][1], lw=1.7, z=8)
            draw_start(ax, sc)
            for r, (k, pre) in enumerate(((a, "IL"), (b, "+RL FT"))):
                t, c = outcome(sc.trs[k])
                yy = -3 - 8.5 * r                                 # points below the axes
                ax.annotate(pre, (0, 0), xycoords="axes fraction", xytext=(0, yy), textcoords="offset points",
                            ha="left", va="top", fontsize=6.3, color=M[k][1], weight="bold")
                ax.annotate(t, (0, 0), xycoords="axes fraction", xytext=(27, yy), textcoords="offset points",
                            ha="left", va="top", fontsize=6.3, color=c)
            if i == 0:
                d = sc.ep["difficulty"]
                ax.text(0.5, 1.03, f"{d.capitalize()} ({sc.los}, {sc.geo0:.1f} m), {sc.ep['building']}",
                        transform=ax.transAxes, ha="center", va="bottom", fontsize=6.9)
        fig.text((lm - 0.13) / W, (yb + rh / 2) / H, M[a][0] + r"  $\rightarrow$  + RL FT", rotation=90,
                 ha="center", va="center", fontsize=7.0, weight="bold")
    h = []
    for a, b in pairs:
        h += [Line2D([], [], color=M[a][1], lw=1.3, ls=(0, (2.2, 1.3)), label=M[a][0]),
              Line2D([], [], color=M[b][1], lw=1.7, label=M[b][0])]
    fig.legend(handles=h + common_handles(), loc="lower center", ncol=5, frameon=False, fontsize=6.8,
               bbox_to_anchor=(0.5, 0.0), handletextpad=0.4, columnspacing=1.1)
    rss_note(fig, 0.36 / H)
    save(fig, "fig_rlft_effect")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--only", default="grid,rlft")
    # candidates (seed-7 eval CSV): both RL-FT policies succeed, B1 and B3 fail; tried in order
    ap.add_argument("--grid", default="test/Mosquito/easy/038,test/Scioto1/easy/038,test/Elmira/easy/021|"
                    "test/Scioto1/modest/039,test/Mosquito/modest/014,test/Scioto1/modest/012|"
                    "test/Scioto1/hard/049,test/Scioto1/hard/002,test/Eastville/hard/046,test/Elmira/hard/017")
    ap.add_argument("--rlft", default="test/Elmira/easy/021,test/Scioto1/easy/038|"
                    "test/Mosquito/modest/014,test/Scioto1/modest/012,test/Mosquito/modest/045|"
                    "test/Scioto1/hard/023,test/Scioto1/hard/049|test/Denmark/hard/004,test/Eastville/hard/046")
    args = ap.parse_args()
    warmup()
    ctx = Ctx(args.seed)
    if "grid" in args.only:
        keys = ("B1", "B3", "P3", "B4", "P4")
        fig_method_grid(ctx, [ctx.pick(g.split(","), keys) for g in args.grid.split("|")], keys)
    if "rlft" in args.only:
        keys = ("B3", "B4", "P3", "P4")
        fig_rlft_effect(ctx, [ctx.pick(g.split(","), keys) for g in args.rlft.split("|")])
    print("replay/eval mismatches:", ctx.mismatch or "none")


if __name__ == "__main__":
    main()
