#!/usr/bin/env python3
"""Replay one manifest episode with a trained policy and save a GIF.

  render_episode_gif.py --run P1_s7 --episode test/Eastville/hard/016
Uses the run's best_val.pt and its VAL-calibrated τ_stop (final.json).
Output: results_v6/figs/gif/<run>__<episode>.gif
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402

from rfdyn import config as C  # noqa: E402
from rfdyn.data.manifests import load_manifest  # noqa: E402
from rfdyn.models import load_policy  # noqa: E402
from rfdyn.runlog import device  # noqa: E402
from rfdyn.sim.env import RFSeekEnv  # noqa: E402
from rfdyn.sim.physics import warmup  # noqa: E402

ACT_TXT = {C.STOP: "STOP", C.FORWARD: "FORWARD", C.TURN_L30: "TURN +30°",
           C.TURN_R30: "TURN −30°", C.TURN_L90: "TURN +90°", C.TURN_R90: "TURN −90°"}


@torch.no_grad()
def rollout(policy, env, ep, tau, dev):
    obs = env.reset_to(ep)
    st = env.state()
    frames = [dict(x=st["x"], y=st["y"], h=st["heading"], geo=st["geo_m"], a=None,
                   rss=env.rss_db, p_stop=0.0, bump=0.0)]
    state = policy.initial_state(1, dev)
    start = torch.ones(1, 1, dtype=torch.bool, device=dev)
    done, info = False, {}
    while not done:
        out, state = policy.forward_seq(torch.as_tensor(obs, device=dev)[None, None], state, start)
        start[:] = False
        p = float(torch.sigmoid(out["stop"][0, 0]))
        a = C.STOP if p > tau else int(out["move"][0, 0].argmax()) + 1
        obs, _, done, info = env.step(a)
        st = env.state()
        frames.append(dict(x=st["x"], y=st["y"], h=st["heading"], geo=st["geo_m"], a=a,
                           rss=env.rss_db, p_stop=p, bump=env.bump))
    return frames, info


def render(env, frames, info, ep, run, out):
    res = env.res
    xs = np.array([f["x"] for f in frames]); ys = np.array([f["y"] for f in frames])
    sx, sy = env.source
    pad = 1.5 / res
    x0, x1 = min(xs.min(), sx) - pad, max(xs.max(), sx) + pad
    y0, y1 = min(ys.min(), sy) - pad, max(ys.max(), sy) + pad
    ny, nx = env.world.shape
    x0, y0 = max(0, int(x0)), max(0, int(y0))
    x1, y1 = min(nx, int(x1)), min(ny, int(y1))
    crop = env.world[y0:y1, x0:x1]
    ext = [x0 * res, x1 * res, y0 * res, y1 * res]

    W = 6.0
    H = W * (y1 - y0) / max(x1 - x0, 1)
    fig = plt.figure(figsize=(W, H + 1.9), dpi=110)
    ax = fig.add_axes([0.02, 1.25 / (H + 1.9), 0.96, H / (H + 1.9)])
    ax.imshow(np.where(crop, 0.15, 0.97), cmap="gray", vmin=0, vmax=1, origin="lower",
              extent=ext, interpolation="nearest")
    ax.add_patch(plt.Circle((sx * res, sy * res), C.GOAL_RADIUS_M, color="#1baf7a", alpha=0.18, lw=0))
    ax.add_patch(plt.Circle((sx * res, sy * res), C.GOAL_RADIUS_M, fill=False, ec="#1baf7a", lw=1.2, ls="--"))
    ax.plot(sx * res, sy * res, marker="*", ms=18, color="#e34948", mec="white", mew=1, zorder=5)
    ax.text(sx * res - C.GOAL_RADIUS_M - 0.15, sy * res, "RF source\n(1 m goal)", ha="right",
            va="center", fontsize=8, color="#0b0b0b", zorder=6,
            bbox=dict(facecolor="white", alpha=0.8, edgecolor="none", pad=1))
    ax.plot(xs[0] * res, ys[0] * res, "o", ms=8, color="#52514e", zorder=4)
    ax.text(xs[0] * res, ys[0] * res - 0.45, "start", ha="center", fontsize=8, color="#52514e")
    trail, = ax.plot([], [], color="#2a78d6", lw=2.2, zorder=3)
    bumps = ax.scatter([], [], s=40, marker="x", color="#eb6834", zorder=4, label="wall contact")
    agent = ax.scatter([], [], s=90, color="#2a78d6", edgecolors="white", linewidths=1.5, zorder=6)
    arrow = ax.quiver([0], [0], [1], [0], color="#0b0b0b", scale=12, width=0.008, zorder=7)
    # 5 m scale bar
    bx, by = ext[0] + 0.5, ext[2] + 0.4
    ax.plot([bx, bx + 5], [by, by], color="#0b0b0b", lw=3)
    ax.text(bx + 2.5, by + 0.2, "5 m", ha="center", fontsize=8)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_aspect("equal")
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    for s in ax.spines.values():
        s.set_visible(False)
    diff = ep.get("difficulty", ep["episode_id"].split("/")[2])
    los = "NLOS" if int(ep.get("los_blocked", diff != "easy")) else "LOS"
    title = (f"{run} · {ep['building']} · {diff} ({los}) · geodesic {ep['geo_m']:.1f} m\n"
             f"policy input: wideband 4×4 CSI + own motion only (no map / pose / source)")
    fig.text(0.03, 1 - 0.08 / (H + 1.9), title, fontsize=9, color="#0b0b0b", va="top")
    hud = fig.text(0.03, 1.15 / (H + 1.9), "", va="top", fontsize=9, family="monospace", color="#0b0b0b")

    n = len(frames)
    hold = 12

    def update(k):
        k = min(k, n - 1)
        f = frames[k]
        trail.set_data(xs[:k + 1] * res, ys[:k + 1] * res)
        b = [(fr["x"] * res, fr["y"] * res) for fr in frames[:k + 1] if fr["bump"] >= 1.0]
        bumps.set_offsets(np.array(b) if b else np.empty((0, 2)))
        agent.set_offsets([[f["x"] * res, f["y"] * res]])
        arrow.set_offsets([[f["x"] * res, f["y"] * res]])
        arrow.set_UVC([np.cos(f["h"])], [np.sin(f["h"])])
        act = ACT_TXT.get(f["a"], "—")
        line = (f"step {k:3d}   action {act:<10s}\n"
                f"geodesic to source {f['geo']:5.2f} m\n"
                f"RSS {f['rss']:7.1f} dB   P(stop) {f['p_stop']:.2f}")
        if k == n - 1:
            line += ("\n\nSUCCESS — STOP inside 1 m" if info.get("reached") else "\n\nFAILED")
            line += f"\npath {info['path_m']:.1f} m  SPL {ep['geo_m'] / max(info['path_m'], ep['geo_m']):.2f}"
        hud.set_text(line)
        return trail, agent, arrow, hud, bumps

    anim = FuncAnimation(fig, update, frames=n + hold, interval=180, blit=False)
    out.parent.mkdir(parents=True, exist_ok=True)
    anim.save(out, writer=PillowWriter(fps=6))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="P1_s7")
    ap.add_argument("--episode", default="test/Eastville/hard/016")
    args = ap.parse_args()
    warmup()
    dev = device()
    run = C.RESULTS / "runs" / args.run
    policy, _ = load_policy(run / "best_val.pt", dev)
    policy.eval()
    tau = json.loads((run / "final.json").read_text())["tau_stop"]
    split = args.episode.split("/")[0]
    ep = next(e for e in load_manifest(split)
              if e["episode_id"] == args.episode)
    env = RFSeekEnv(seed=0)
    frames, info = rollout(policy, env, ep, tau, dev)
    out = C.RESULTS / "figs" / "gif" / f"{args.run}__{args.episode.replace('/', '_')}.gif"
    render(env, frames, info, ep, args.run, out)
    print(json.dumps({"out": str(out), "reached": info["reached"], "steps": info["steps"],
                      "path_m": info["path_m"], "tau_stop": tau}))


if __name__ == "__main__":
    main()
