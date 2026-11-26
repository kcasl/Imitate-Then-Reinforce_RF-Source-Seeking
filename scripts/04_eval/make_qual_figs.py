#!/usr/bin/env python3
"""Paper qualitative figures: replays locked TEST-manifest episodes with trained policies.

  fig_traj_compare   B1 / P1 / B4 / P4 on the same unseen episode (easy / modest / hard)
  fig_failure_modes  early-stop / jam / wander / turn-loop examples (B1)
  fig_timeseries     map + geodesic distance, RSS, P(stop) along one hard episode
  fig_gallery        P4 on long hard episodes, one per unseen test building (full floor plan)

Each run uses its best_val.pt and VAL-calibrated tau_stop (final.json), as in evaluation;
the per-episode noise_seed makes replays deterministic (the script reports any replay/eval
mismatch). The teacher path (privileged geodesic expert) is drawn only as a reference.
Output: paper/figs/qual/*.{pdf,png}
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib import patheffects as pe  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from rfdyn import config as C  # noqa: E402
from rfdyn.data.manifests import load_manifest  # noqa: E402
from rfdyn.models import load_policy  # noqa: E402
from rfdyn.runlog import device  # noqa: E402
from rfdyn.sim.env import RFSeekEnv  # noqa: E402
from rfdyn.sim.physics import warmup  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "paper" / "figs" / "qual"
RUNS = C.RESULTS / "runs"

INK, INK2 = "#1a1a1a", "#5f5d58"
SRC, GOAL, START, BUMP = "#d93b3b", "#1a9e6e", "#3d3c39", "#e0622c"
METHODS = {  # key: (label, color, linestyle)
    "B1": ("B1 IL", "#8c8a84", (0, (3.5, 1.8))),
    "P1": ("P1 Dyn+IL", "#e0622c", "-"),
    "B4": ("B4 IL+DAgger+RL", "#2a78d6", "-"),
    "P4": ("P4 Dyn(B)+IL+DAgger+RL", "#1a9e6e", "-"),
}
SOLO = "#2a78d6"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.titlesize": 8,
                     "mathtext.fontset": "dejavusans", "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6})


# ------------------------------------------------------------------ rollouts
@torch.no_grad()
def rollout(policy, env, ep, tau, dev):
    obs = env.reset_to(ep)
    tr = _new(env)
    state = policy.initial_state(1, dev)
    start = torch.ones(1, 1, dtype=torch.bool, device=dev)
    done, info = False, {}
    while not done:
        out, state = policy.forward_seq(torch.as_tensor(obs, device=dev)[None, None], state, start)
        start[:] = False
        p = float(torch.sigmoid(out["stop"][0, 0]))
        a = C.STOP if p > tau else int(out["move"][0, 0].argmax()) + 1
        obs, _, done, info = env.step(a)
        _push(tr, env, p, info)
    return _close(tr, info)


def teacher_rollout(env, ep):
    env.reset_to(ep)
    tr = _new(env)
    done, info = False, {}
    while not done:
        _, _, done, info = env.step(env.teacher())
        _push(tr, env, np.nan, info)
    return _close(tr, info)


def _new(env):
    st = env.state()
    return {"x": [st["x"]], "y": [st["y"]], "geo": [st["geo_m"]], "rss": [env.rss_db],
            "p_stop": [], "bump": [], "act": []}


def _push(tr, env, p, info):
    st = env.state()
    tr["act"].append(env.prev_action)
    tr["x"].append(st["x"]); tr["y"].append(st["y"]); tr["geo"].append(st["geo_m"])
    tr["rss"].append(env.rss_db); tr["p_stop"].append(p)
    if info["collision"]:
        tr["bump"].append(len(tr["x"]) - 1)


def _close(tr, info):
    for k in ("x", "y", "geo", "rss", "p_stop"):
        tr[k] = np.asarray(tr[k], float)
    tr.update(reached=bool(info["reached"]), stop=bool(info["stop"]), steps=int(info["steps"]),
              path_m=float(info["path_m"]))
    return tr


class Scene:
    """One episode: map crop + rollouts of several policies (+ teacher)."""

    def __init__(self, ctx, eid, keys, teacher=True, full=False, pad_m=0.9, min_aspect=0.85):
        self.ep = ctx.eps[eid]
        self.trs = {k: ctx.run(k, self.ep) for k in keys}
        self.tch = teacher_rollout(ctx.env, self.ep) if teacher else None
        env = ctx.env
        self.res, self.src = env.res, env.source
        ny, nx = env.world.shape
        if full:
            x0, y0, x1, y1 = 0, 0, nx, ny
        else:
            pts = list(self.trs.values()) + ([self.tch] if self.tch else [])
            xs = np.concatenate([t["x"] for t in pts] + [[self.src[0]]])
            ys = np.concatenate([t["y"] for t in pts] + [[self.src[1]]])
            pad = pad_m / self.res
            x0, x1 = max(0, int(xs.min() - pad)), min(nx, int(xs.max() + pad))
            y0, y1 = max(0, int(ys.min() - pad)), min(ny, int(ys.max() + pad))
            need = int(min_aspect * (y1 - y0)) - (x1 - x0)  # widen narrow crops (room for titles)
            if need > 0:
                x0 = max(0, x0 - need // 2)
                x1 = min(nx, x0 + int(min_aspect * (y1 - y0)))
                x0 = max(0, x1 - int(min_aspect * (y1 - y0)))
        self.img = env.world[y0:y1, x0:x1].copy()
        self.ext = [x0 * self.res, x1 * self.res, y0 * self.res, y1 * self.res]

    @property
    def aspect(self):  # width / height
        return (self.ext[1] - self.ext[0]) / (self.ext[3] - self.ext[2])

    @property
    def los(self):
        return "NLOS" if int(self.ep.get("los_blocked", self.ep["difficulty"] != "easy")) else "LOS"


# ------------------------------------------------------------------ drawing
def draw_map(ax, sc: Scene, scalebar=True):
    e = sc.ext
    ax.imshow(np.where(sc.img, 0.24, 1.0), cmap="gray", vmin=0, vmax=1, origin="lower",
              extent=e, interpolation="nearest")
    sx, sy = sc.src[0] * sc.res, sc.src[1] * sc.res
    ax.add_patch(plt.Circle((sx, sy), C.GOAL_RADIUS_M, fc=GOAL, alpha=0.16, lw=0, zorder=2))
    ax.add_patch(plt.Circle((sx, sy), C.GOAL_RADIUS_M, fill=False, ec=GOAL, lw=0.8, ls="--", zorder=2))
    ax.plot(sx, sy, marker="*", ms=11, color=SRC, mec="white", mew=0.7, zorder=12)
    ax.set_xlim(e[0], e[1]); ax.set_ylim(e[2], e[3])
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("#bdbab3"); s.set_linewidth(0.6)
    if scalebar:
        w, h = e[1] - e[0], e[3] - e[2]
        L = 2 if w > 3.5 else 1
        by = e[2] + 0.045 * h
        pts = [(sx, sy)] + [(x, y) for t in sc.trs.values() for x, y in zip(t["x"] * sc.res, t["y"] * sc.res)]
        if sc.tch is not None:
            pts += list(zip(sc.tch["x"] * sc.res, sc.tch["y"] * sc.res))
        pts = np.asarray(pts)
        best = None
        for bx in (e[1] - 0.05 * w - L, e[0] + 0.05 * w):
            m = 0.35
            n = int(((pts[:, 0] > bx - m) & (pts[:, 0] < bx + L + m) & (pts[:, 1] < by + 0.12 * h + m)).sum())
            n += 1000 * int(abs(sx - (bx + L / 2)) < L / 2 + 1.2 and sy < by + 0.12 * h + 1.2)
            if best is None or n < best[0]:
                best = (n, bx)
        bx = best[1]
        halo = [pe.withStroke(linewidth=2.2, foreground="white")]
        ax.plot([bx, bx + L], [by, by], color=INK, lw=1.6, solid_capstyle="butt", zorder=14,
                path_effects=[pe.Stroke(linewidth=3.2, foreground="white"), pe.Normal()])
        ax.text(bx + L / 2, by + 0.07, f"{L} m", ha="center", va="bottom", fontsize=6.3, zorder=14,
                path_effects=halo)


def draw_traj(ax, sc: Scene, tr, color, ls="-", lw=1.5, z=4, bumps=False):
    x, y = tr["x"] * sc.res, tr["y"] * sc.res
    ax.plot(x, y, color=color, lw=lw, ls=ls, zorder=z, solid_capstyle="round", solid_joinstyle="round")
    if bumps and tr["bump"]:
        b = np.asarray(tr["bump"])
        ax.scatter(x[b], y[b], s=9, marker="x", color=BUMP, lw=0.7, zorder=z + 1)
    m = "o" if tr["reached"] else "X"
    ax.plot(x[-1], y[-1], marker=m, ms=5 if tr["reached"] else 6, color=color, mec="white", mew=0.6, zorder=z + 2)


def draw_start(ax, sc: Scene):
    t = next(iter(sc.trs.values()))
    ax.plot(t["x"][0] * sc.res, t["y"][0] * sc.res, marker="s", ms=5, color=START, mec="white",
            mew=0.6, zorder=11)


def draw_teacher(ax, sc: Scene):
    ax.plot(sc.tch["x"] * sc.res, sc.tch["y"] * sc.res, color=INK, lw=0.8, ls=(0, (1, 1.5)), zorder=3)


def draw_all(ax, sc: Scene, keys, solo_color=None, bumps=False):
    draw_map(ax, sc)
    if sc.tch is not None:
        draw_teacher(ax, sc)
    for z, k in enumerate(keys):
        c, ls = (solo_color, "-") if solo_color else METHODS[k][1:]
        draw_traj(ax, sc, sc.trs[k], c, ls, z=4 + 2 * z, bumps=bumps)
    draw_start(ax, sc)


def handles(keys=(), teacher=True, outcome=True, solo=None, bumps=False):
    h = [Line2D([], [], color=METHODS[k][1], ls=METHODS[k][2], lw=1.6, label=METHODS[k][0]) for k in keys]
    if solo:
        h.append(Line2D([], [], color=SOLO, lw=1.6, label=solo))
    if teacher:
        h.append(Line2D([], [], color=INK, ls=(0, (1, 1.5)), lw=0.9, label="teacher (ref.)"))
    h += [Line2D([], [], ls="", marker="s", ms=4.5, color=START, label="start"),
          Line2D([], [], ls="", marker="*", ms=9, color=SRC, label="source (1 m goal)")]
    if bumps:
        h.append(Line2D([], [], ls="", marker="x", ms=4.5, color=BUMP, label="wall contact"))
    if outcome:
        h += [Line2D([], [], ls="", marker="o", ms=4.5, color=INK2, label="STOP ✓"),
              Line2D([], [], ls="", marker="X", ms=5.5, color=INK2, label="fail")]
    return h


def row_axes(fig, scenes, top=0.84, bottom=0.17, left=0.005, right=0.995, gap=0.012):
    """Equal-height axes side by side, widths proportional to each crop's aspect."""
    W, H = fig.get_size_inches()
    h_frac = top - bottom
    widths = [sc.aspect * h_frac * H / W for sc in scenes]
    avail = right - left - gap * (len(scenes) - 1)
    if sum(widths) > avail:  # shrink height to fit
        f = avail / sum(widths)
        widths = [w * f for w in widths]
        h_frac *= f
    x = left + (avail - sum(widths)) / 2
    axes = []
    for w in widths:
        axes.append(fig.add_axes([x, top - h_frac, w, h_frac]))
        x += w + gap
    return axes


def title2(ax, head, sub):
    ax.text(0.0, 1.0, head, transform=ax.transAxes, ha="left", va="bottom", fontsize=7.8, weight="bold")
    ax.text(0.0, 1.0, sub, transform=ax.transAxes, ha="left", va="bottom", fontsize=6.8, color=INK2,
            linespacing=1.0)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("saved", OUT / f"{name}.pdf")


# ------------------------------------------------------------------ figures
def fig_traj_compare(ctx, ids):
    keys = list(METHODS)
    scs = [Scene(ctx, e, keys) for e in ids]
    fig = plt.figure(figsize=(7.16, 2.6))
    for ax, sc, tag in zip(row_axes(fig, scs), scs, "abc"):
        draw_all(ax, sc, keys)
        title2(ax, f"({tag}) {sc.ep['difficulty'].capitalize()} · {sc.los}\n",
               f"\n{sc.ep['building']} · {sc.ep['geo_m']:.1f} m")
        ctx.check(sc)
    fig.legend(handles=handles(keys), loc="lower center", ncol=5, frameon=False, fontsize=6.8,
               bbox_to_anchor=(0.5, 0.0), handlelength=2.0, columnspacing=1.0)
    save(fig, "fig_traj_compare")


def fig_failure_modes(ctx, items, key="B1"):
    scs = [Scene(ctx, e, [key], teacher=False) for _, e in items]
    fig = plt.figure(figsize=(7.16, 2.15))
    for ax, sc, (name, _) in zip(row_axes(fig, scs, top=0.80, bottom=0.14), scs, items):
        draw_all(ax, sc, [key], solo_color=SOLO, bumps=True)
        tr = sc.trs[key]
        if name.startswith("Turn"):
            ax.add_patch(plt.Circle((tr["x"][-1] * sc.res, tr["y"][-1] * sc.res), 0.35, fill=False,
                                    ec=SOLO, lw=0.9, ls=(0, (2, 1.2)), zorder=9))
        tr = sc.trs[key]
        act = np.asarray(tr["act"])
        tail = len(act) - (np.flatnonzero(act == C.FORWARD)[-1] + 1 if (act == C.FORWARD).any() else 0)
        if tr["stop"] and not tr["reached"]:
            sub = f"STOP at {tr['geo'][-1]:.2f} m from source"
        elif name.startswith("Turn"):
            sub = f"last {tail} steps turning in place"
        elif name.startswith("Jam"):
            sub = f"{len(tr['bump'])} wall hits in 300 steps"
        else:
            sub = f"{tr['path_m']:.0f} m travelled, timeout"
        title2(ax, f"{name}\n", f"\n{sub}")
        ctx.check(sc)
    fig.legend(handles=handles(solo=f"{key} trajectory", teacher=False, outcome=False, bumps=True) +
               [Line2D([], [], ls="", marker="X", ms=5.5, color=SOLO, label="episode end")],
               loc="lower center", ncol=6, frameon=False, fontsize=6.8, bbox_to_anchor=(0.5, 0.0))
    save(fig, "fig_failure_modes")


def fig_timeseries(ctx, eid):
    keys = list(METHODS)
    sc = Scene(ctx, eid, keys)
    fig = plt.figure(figsize=(7.16, 2.75))
    axm = row_axes(fig, [sc], top=0.86, bottom=0.2, left=0.0, right=0.36)[0]
    draw_all(axm, sc, keys)
    title2(axm, f"(a) {sc.ep['difficulty'].capitalize()} · {sc.los}\n", f"\n{sc.ep['building']} · {sc.ep['geo_m']:.1f} m")
    x0, x1 = 0.43, 0.995
    ax1 = fig.add_axes([x0, 0.665, x1 - x0, 0.255])
    ax2 = fig.add_axes([x0, 0.395, x1 - x0, 0.255])
    ax3 = fig.add_axes([x0, 0.20, x1 - x0, 0.18])
    tmax = 0
    for k in keys:
        tr = sc.trs[k]
        c, ls = METHODS[k][1:]
        t = np.arange(len(tr["geo"]))
        tmax = max(tmax, len(t) - 1)
        ax1.plot(t, tr["geo"], color=c, ls=ls, lw=1.1)
        ax2.plot(t, tr["rss"], color=c, ls=ls, lw=0.9)
        tp = np.arange(1, len(tr["p_stop"]) + 1)
        ax3.plot(tp, tr["p_stop"], color=c, ls=ls, lw=0.9)
        for a, y in ((ax1, tr["geo"][-1]), (ax3, tr["p_stop"][-1])):
            a.plot(t[-1], y, "o" if tr["reached"] else "X", color=c, ms=4, mec="white", mew=0.5, zorder=5)
    ax1.plot(np.arange(len(sc.tch["geo"])), sc.tch["geo"], color=INK, lw=0.8, ls=(0, (1, 1.5)))
    ax1.axhspan(0, C.GOAL_RADIUS_M, color=GOAL, alpha=0.16, lw=0)
    ax1.set_ylabel("dist. [m]")
    ax2.set_ylabel("RSS [dB]")
    ax3.set_ylabel("P(stop)")
    ax3.set_ylim(-0.05, 1.08); ax3.set_yticks([0, 1])
    ax3.set_xlabel("step", labelpad=1)
    for a, lab in ((ax1, "(b) geodesic distance to source"), (ax2, "(c) received power"),
                   (ax3, "(d) stop probability")):
        a.set_xlim(-2, tmax + 2)
        a.grid(alpha=0.25, lw=0.4)
        a.text(0.99, 0.95, lab, transform=a.transAxes, ha="right", va="top", fontsize=6.8, color=INK2,
               bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.5))
        a.yaxis.set_label_coords(-0.085, 0.5)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
    for a in (ax1, ax2):
        a.tick_params(labelbottom=False)
    fig.legend(handles=handles(keys), loc="lower center", ncol=5, frameon=False, fontsize=6.8,
               bbox_to_anchor=(0.5, -0.07), handlelength=2.0, columnspacing=1.0)
    ctx.check(sc)
    save(fig, "fig_timeseries")


def fig_gallery(ctx, ids, key="P4"):
    scs = [Scene(ctx, e, [key], full=True) for e in ids]
    fig = plt.figure(figsize=(7.16, 4.7))
    tops = (0.92, 0.47)
    for r in range(2):
        row = scs[3 * r:3 * r + 3]
        for ax, sc in zip(row_axes(fig, row, top=tops[r], bottom=tops[r] - 0.38, gap=0.02), row):
            draw_all(ax, sc, [key], solo_color=METHODS[key][1])
            tr = sc.trs[key]
            spl = sc.ep["geo_m"] / max(tr["path_m"], sc.ep["geo_m"]) if tr["reached"] else 0.0
            title2(ax, f"{sc.ep['building']}\n", f"\n{sc.ep['geo_m']:.1f} m · SPL {spl:.2f}")
    fig.legend(handles=[Line2D([], [], color=METHODS[key][1], lw=1.6, label=f"{METHODS[key][0]}")] +
               handles(teacher=True, outcome=False), loc="lower center", ncol=4, frameon=False,
               fontsize=6.8, bbox_to_anchor=(0.5, 0.0))
    save(fig, "fig_gallery")


# ------------------------------------------------------------------ main
class Ctx:
    def __init__(self, seed):
        self.dev = device()
        self.env = RFSeekEnv(seed=0)
        self.eps = {e["episode_id"]: e for e in load_manifest("test")}
        self.pol, self.seed, self.mismatch = {}, seed, []
        self.csv = {}

    def rows(self, key):
        if key not in self.csv:
            f = RUNS / f"{key}_s{self.seed}" / "eval" / "test_episodes.csv"
            self.csv[key] = {r["episode_id"]: r for r in csv.DictReader(open(f))}
        return self.csv[key]

    def run(self, key, ep):
        if key not in self.pol:
            d = RUNS / f"{key}_s{self.seed}"
            p, _ = load_policy(d / "best_val.pt", self.dev)
            p.eval()
            self.pol[key] = (p, json.loads((d / "final.json").read_text())["tau_stop"])
        p, tau = self.pol[key]
        return rollout(p, self.env, ep, tau, self.dev)

    def check(self, sc):
        eid = sc.ep["episode_id"]
        for k, tr in sc.trs.items():
            ok = self.rows(k)[eid]["success"] == "1"
            print(f"  {k:3s} {eid:30s} replay={'S' if tr['reached'] else 'F'} eval={'S' if ok else 'F'} "
                  f"steps={tr['steps']}", flush=True)
            if ok != tr["reached"]:
                self.mismatch.append((k, eid))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--only", default="traj,fail,ts,gallery")
    args = ap.parse_args()
    only = set(args.only.split(","))
    warmup()
    ctx = Ctx(args.seed)

    if "traj" in only:
        fig_traj_compare(ctx, ["test/Denmark/easy/007", "test/Eastville/modest/005", "test/Scioto1/hard/033"])
    if "fail" in only:
        rows = ctx.rows("B1")
        wc = [e for e, r in rows.items() if r["category"] == "wander" and r["difficulty"] != "easy"][:25]

        def coverage(e):
            t = ctx.run("B1", ctx.eps[e])
            r = ctx.env.res
            return len({(int(x * r // 0.5), int(y * r // 0.5)) for x, y in zip(t["x"], t["y"])})  # 0.5 m cells
        wander = max(wc, key=coverage)
        print("wander pick:", wander)
        fig_failure_modes(ctx, [("Early stop", "test/Eastville/modest/013"),
                                ("Jam at wall", "test/Denmark/modest/017"),
                                ("Wander", wander),
                                ("Turn loop", "test/Eastville/modest/028")])
    if "ts" in only:
        fig_timeseries(ctx, "test/Scioto1/hard/033")
    if "gallery" in only:
        # per building: longest hard episode that P4 solves in both eval and replay
        rows, gal = ctx.rows("P4"), []
        for b in C.SPLITS["test"]:
            cand = sorted((e for e, r in rows.items() if r["building"] == b and r["success"] == "1"
                           and r["difficulty"] == "hard"), key=lambda e: -float(rows[e]["geo0_m"]))
            for e in cand:
                if ctx.run("P4", ctx.eps[e])["reached"]:
                    gal.append(e)
                    break
        print("gallery:", gal)
        fig_gallery(ctx, gal)
    print("replay/eval mismatches:", ctx.mismatch or "none")


if __name__ == "__main__":
    main()
