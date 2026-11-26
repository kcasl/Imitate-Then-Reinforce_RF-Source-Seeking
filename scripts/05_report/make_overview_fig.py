#!/usr/bin/env python3
"""Method overview figure (paper Fig. 1): imitation -> RL fine-tuning as the main pipeline.

Top row   : train-building data -> [ (1) imitation (BC, DAgger) -> (2) RL fine-tuning (PPO) ]
            -> deployment on unseen buildings. Self-supervised dynamics pretraining only
            initialises the policy's CSI encoder / transition model.
Bottom row: the single policy network trained by both stages (CSI encoder, action-conditioned
            dynamics features, GRU, STOP / move heads).

Output: paper/figs/fig0_overview.{pdf,png}
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "paper" / "figs"

for f in Path("/usr/share/fonts/opentype/urw-base35").glob("NimbusRoman-*.otf"):
    font_manager.fontManager.addfont(str(f))
plt.rcParams.update({"font.family": "Nimbus Roman", "mathtext.fontset": "stix", "font.size": 7.5})

INK, GREY = "#1a1a1a", "#666666"
BLUE, BLUE_F = "#2a6fd6", "#dde9fa"
ORG, ORG_F = "#d9622b", "#fde6da"
GREY_F, GREY_E = "#ececec", "#555555"
DASH = (0, (3, 2))


def box(ax, x, y, w, h, title, lines=(), fc=BLUE_F, ec=BLUE, lw=0.9, fs=7.0, tfs=7.8, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.5",
                                fc=fc, ec=ec, lw=lw, ls=ls))
    lh = 2.0
    top = y + h / 2 + len(lines) * lh / 2
    ax.text(x + w / 2, top, title, ha="center", va="center", fontsize=tfs, weight="bold", color=INK)
    for i, s in enumerate(lines):
        ax.text(x + w / 2, top - (i + 1) * lh, s, ha="center", va="center", fontsize=fs, color=INK)
    return (x, y, w, h)


def arr(ax, pts, color=INK, ls="-", lw=0.8):
    for (x0, y0), (x1, y1) in zip(pts[:-2], pts[1:-1]):
        ax.plot([x0, x1], [y0, y1], color=color, ls=ls, lw=lw)
    ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=6.5, color=color,
                                 lw=lw, ls=ls, shrinkA=0, shrinkB=0))


def label(ax, x, y, s, color=GREY, fs=6.6, ha="center", va="center", bg=False, **kw):
    if bg:
        kw["bbox"] = dict(fc="white", ec="none", pad=0.5)
    ax.text(x, y, s, ha=ha, va=va, fontsize=fs, color=color, zorder=6, **kw)


def L(b, f=0.5):
    return (b[0], b[1] + b[3] * f)


def R(b, f=0.5):
    return (b[0] + b[2], b[1] + b[3] * f)


def T(b, f=0.5):
    return (b[0] + b[2] * f, b[1] + b[3])


def B(b, f=0.5):
    return (b[0] + b[2] * f, b[1])


def main():
    W, H = 100.0, 38.0
    fig = plt.figure(figsize=(7.16, 7.16 * H / W))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")

    # ------------------------------------------------------------- top row: training pipeline
    y0, h = 17.5, 10.0
    data = box(ax, 0.5, y0, 14.0, h, "Train buildings",
               ["geodesic teacher", "DART demos", "random walks"], fc=GREY_F, ec=GREY_E)
    pre = box(ax, 17.5, y0 + 1.0, 11.5, h - 2.0, "Dynamics",
              ["pretraining", "self-supervised"], fc="white", ec=BLUE, ls=(0, (2.5, 1.5)))

    ex0, ey0, ex1, ey1 = 32.0, 15.2, 81.0, 33.0
    ax.add_patch(FancyBboxPatch((ex0, ey0), ex1 - ex0, ey1 - ey0, boxstyle="round,pad=0,rounding_size=0.6",
                                fc="none", ec=BLUE, lw=1.0, ls=(0, (4, 2.5))))
    label(ax, ex0 + 0.9, ey1 - 1.5, "IL → RL", color=BLUE, fs=8.2, ha="left", weight="bold")

    il = box(ax, 34.0, y0, 19.5, h, "(1) Imitation learning",
             ["BC on DART demos", r"DAgger ($\beta$: 0.5 → 0)", "teacher labels"])
    rl = box(ax, 59.5, y0, 19.5, h, "(2) RL fine-tuning",
             ["PPO from the IL policy", "KL anchor to IL policy", "geodesic-progress reward"],
             fc=ORG_F, ec=ORG, lw=1.1)
    arr(ax, [R(il), L(rl)], color=INK, lw=1.0)
    label(ax, 56.5, y0 + h / 2 + 1.4, r"init $\pi$", color=INK, fs=7.0)

    # deployment sits next to the policy network (bottom row): the trained pi is what is deployed
    dep = box(ax, 85.5, 0.6, 14.0, 11.5, "Unseen buildings",
              ["test, locked", "CSI + own motion", "no map / pose"], fc=GREY_F, ec=GREY_E)
    arr(ax, [(81.0, 6.35), L(dep)], color=ORG, lw=1.1)
    label(ax, 83.2, 8.0, r"$\pi^\star$", color=ORG, fs=7.8)

    # data flows (all from the train buildings)
    arr(ax, [R(data), L(pre)], color=GREY, ls=DASH)
    ty = H - 1.6
    dx = data[0] + data[2] / 2
    ix, rx = il[0] + il[2] * 0.6, rl[0] + rl[2] / 2
    ax.plot([dx, dx, rx], [y0 + h, ty, ty], color=GREY, ls=DASH, lw=0.8)
    arr(ax, [(ix, ty), (ix, il[1] + il[3])], color=GREY, ls=DASH)
    arr(ax, [(rx, ty), (rx, rl[1] + rl[3])], color=GREY, ls=DASH)
    label(ax, 23.0, ty, "demos + expert labels", bg=True)
    label(ax, 56.5, ty, "rollouts + reward", bg=True)
    label(ax, 7.5, ty + 0.05, "train only", fs=6.0, bg=True, style="italic")

    # ------------------------------------------------------------- bottom row: policy network
    py0, ph = 2.0, 7.4
    px0, px1 = 17.5, 81.0
    ax.add_patch(FancyBboxPatch((px0, py0 - 1.4), px1 - px0, ph + 4.1, boxstyle="round,pad=0,rounding_size=0.6",
                                fc="#f6f6f6", ec="#aaaaaa", lw=0.7))
    label(ax, px0 + 0.8, py0 + ph + 1.6, r"Policy $\pi$", color=INK, fs=7.4, ha="left", weight="bold")
    o = box(ax, 19.0, py0, 6.0, ph, r"$o_t$", ["CSI"], fc="white", ec=GREY_E, tfs=8.0)
    enc = box(ax, 27.5, py0, 8.5, ph, r"$f_\theta$", ["encoder"], tfs=8.5)
    dyn = box(ax, 38.5, py0, 20.0, ph, r"Action-cond. dynamics $g_\omega$",
              [r"surprise $z_t-\hat z_t$,  lookahead $\Delta\hat z^{(a)}$"], tfs=7.4)
    gru = box(ax, 60.5, py0, 6.5, ph, "GRU", [r"$+\,a_{t-1}$"], tfs=8.0)
    head = box(ax, 69.0, py0, 10.8, ph, "Heads", [r"STOP $|$ move×5"], fc="white", ec=BLUE, tfs=7.6)
    arr(ax, [R(o), L(enc)])
    arr(ax, [R(enc), L(dyn)])
    label(ax, 37.25, py0 + ph / 2 + 1.2, r"$z_t$", color=INK, fs=6.8)
    arr(ax, [R(dyn), L(gru)])
    arr(ax, [R(gru), L(head)])

    # pretraining initialises f_theta and g_omega
    pcx = pre[0] + pre[2] / 2
    iy = 13.4
    ex_, gx_ = enc[0] + enc[2] / 2, dyn[0] + 4.0
    ax.plot([pcx, pcx], [pre[1], iy], color=BLUE, ls=DASH, lw=0.8)
    ax.plot([ex_, gx_], [iy, iy], color=BLUE, ls=DASH, lw=0.8)
    ax.plot([pcx, ex_], [iy, iy], color=BLUE, ls=DASH, lw=0.8)
    arr(ax, [(ex_, iy), (ex_, py0 + ph)], color=BLUE, ls=DASH)
    arr(ax, [(gx_, iy), (gx_, py0 + ph)], color=BLUE, ls=DASH)
    label(ax, pcx, iy, "init", color=BLUE, fs=6.4, bg=True)

    # both stages update the whole network
    for b, c in ((il, BLUE), (rl, ORG)):
        x = b[0] + b[2] * 0.5
        arr(ax, [B(b), (x, py0 + ph + 2.7)], color=c, ls=DASH, lw=0.9)
    label(ax, 56.5, 13.2, "(1) then (2) update all parameters", fs=6.0, bg=True)

    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig0_overview.{ext}", dpi=300 if ext == "png" else None,
                    bbox_inches="tight", pad_inches=0.02)
    print(OUT / "fig0_overview.pdf")


if __name__ == "__main__":
    main()
