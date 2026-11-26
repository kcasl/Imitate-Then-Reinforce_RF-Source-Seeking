"""Metre-scale map + RSS field + receivable range. PNG and GIF per difficulty."""
from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))


import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyBboxPatch
import numpy as np

_FONT = FontProperties(family="DejaVu Sans")

from adwa_env import ADWANavigationEnv, DIFFICULTY_SPECS, EnvConfig
from rf_physics import (
    ELEMENT_SPACING, LIGHT_SPEED, NOISE_POWER_W, TX_POWER_W, WAVELENGTH,
    WALL_LOSS_DB, _count_wall_crossings, bfs_distance_field,
)
from train_adwa_curriculum import stage_config, STAGES

OUT = Path("outputs/v2_protocol/viz")
RX_THRESH_DBM = 10 * np.log10(NOISE_POWER_W * 1000.0)  # -90 dBm
TX_DBM = 10 * np.log10(TX_POWER_W * 1000.0)            # 20 dBm


def rss_dbm(source, cell, world, resolution_m: float) -> float:
    delta = np.asarray(cell, float) - np.asarray(source, float)
    dist_m = max(float(np.linalg.norm(delta)) * resolution_m, 0.05)
    walls = _count_wall_crossings(source, cell, world)
    fspl = 20.0 * np.log10(4.0 * np.pi * dist_m / WAVELENGTH)
    return float(TX_DBM - fspl - WALL_LOSS_DB * walls)


def rss_field(env, step_m: float = 0.25):
    """Coarse RSS heatmap in the bounding box of start/source + 4 m margin."""
    res = env.resolution_m
    start = env._cell(env.position)
    source = tuple(int(v) for v in env.source)
    margin = int(4.0 / res)
    xs = [start[0], source[0]]
    ys = [start[1], source[1]]
    x0 = max(0, min(xs) - margin)
    x1 = min(env.world.shape[1] - 1, max(xs) + margin)
    y0 = max(0, min(ys) - margin)
    y1 = min(env.world.shape[0] - 1, max(ys) + margin)
    stride = max(1, int(round(step_m / res)))
    grid_x = np.arange(x0, x1 + 1, stride)
    grid_y = np.arange(y0, y1 + 1, stride)
    field = np.full((len(grid_y), len(grid_x)), np.nan, dtype=np.float32)
    for i, y in enumerate(grid_y):
        for j, x in enumerate(grid_x):
            if env.world[y, x]:
                continue
            field[i, j] = rss_dbm(source, (x, y), env.world, res)
    extent = (
        (x0 - 0.5) * res, (x1 + 0.5) * res,
        (y0 - 0.5) * res, (y1 + 0.5) * res,
    )
    return field, extent, (x0, x1, y0, y1)


def add_scale_bar(ax, length_m: float = 5.0, origin=(0.08, 0.08)):
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    width = abs(x1 - x0)
    height = abs(y1 - y0)
    x = x0 + origin[0] * width if x1 > x0 else x0 - origin[0] * width
    y = min(y0, y1) + origin[1] * height
    ax.plot([x, x + length_m], [y, y], color="black", lw=3.0, solid_capstyle="butt")
    ax.plot([x, x], [y - 0.15, y + 0.15], color="black", lw=2)
    ax.plot([x + length_m, x + length_m], [y - 0.15, y + 0.15], color="black", lw=2)
    ax.text(x + length_m / 2, y + 0.35, f"{length_m:.0f} m", ha="center", va="bottom",
            fontsize=10, fontweight="bold",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.8))


def teacher_traj(env):
    traj = [(float(env.position[0]) * env.resolution_m,
             float(env.position[1]) * env.resolution_m)]
    rss = [env._intensity]
    done = False
    info = {"reached": False, "steps": 0}
    while not done:
        _, _, done, info = env.step(env.expert_action())
        traj.append((float(env.position[0]) * env.resolution_m,
                     float(env.position[1]) * env.resolution_m))
        rss.append(env._intensity)
    return traj, rss, info


def draw_static(ax, env, field, extent, spawn, title):
    walls = env.world.astype(float)
    ny, nx = env.world.shape
    res = env.resolution_m
    ax.imshow(walls, origin="lower", cmap="gray", interpolation="nearest",
              extent=(0, nx * res, 0, ny * res), alpha=0.55)
    im = ax.imshow(field, origin="lower", cmap="magma", interpolation="nearest",
                   extent=extent, alpha=0.75, vmin=-95, vmax=-20)
    sx = float(env.source[0]) * res
    sy = float(env.source[1]) * res
    ax.scatter([sx], [sy], marker="*", s=220, c="crimson", zorder=5, label="RF source")
    ax.scatter([traj0 := spawn["start_xy"][0]], [spawn["start_xy"][1]],
               s=80, c="gold", edgecolors="black", zorder=5, label="start")
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)", fontproperties=_FONT)
    ax.set_ylabel("y (m)", fontproperties=_FONT)
    ax.set_title("")
    ax.text(0.5, 1.02, title, transform=ax.transAxes, ha="center", va="bottom",
            fontsize=10, fontproperties=_FONT)
    cb = plt.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label("P_rx (dBm), FSPL + 18 dB/wall", fontproperties=_FONT)
    add_scale_bar(ax)
    ax.legend(loc="upper right", fontsize=8)
    note = (f"TX {TX_DBM:.0f} dBm  ·  λ={WAVELENGTH*100:.1f} cm  ·  "
            f"ULA spacing λ/2={ELEMENT_SPACING*100:.1f} cm  ·  wall loss {WALL_LOSS_DB:.0f} dB")
    ax.text(0.5, -0.12, note, transform=ax.transAxes, ha="center", fontsize=8)
    return sx, sy


def render_one(env, difficulty: str, out_dir: Path):
    spawn = dict(env._spawn_info)
    spawn["start_xy"] = (float(env.position[0]) * env.resolution_m,
                         float(env.position[1]) * env.resolution_m)
    field, extent, _ = rss_field(env)
    traj, rss, info = teacher_traj(env)
    tag = "success" if info.get("reached") else "miss"
    los = "NLOS" if spawn["los_blocked"] else "LOS"
    title = (f"{difficulty} | {env.building_name} | geo {spawn['geo_m']:.1f} m | "
             f"walls {int(spawn.get('walls', 0))} | {los} | teacher {tag}")

    fig, ax = plt.subplots(figsize=(9.2, 7.2))
    draw_static(ax, env, field, extent, spawn, title)
    xs, ys = zip(*traj)
    ax.plot(xs, ys, color="deepskyblue", lw=2.0, label="teacher path")
    fig.tight_layout()
    png = out_dir / f"{difficulty}_rf.png"
    fig.savefig(png, dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9.2, 7.2))
    draw_static(ax, env, field, extent, spawn, title)
    trail, = ax.plot([], [], color="deepskyblue", lw=2.2)
    agent = ax.scatter([], [], s=70, c="lime", edgecolors="black", zorder=6)
    txt = ax.text(0.02, 0.98, "", transform=ax.transAxes, va="top",
                  bbox=dict(facecolor="white", alpha=0.85, edgecolor="none"), fontsize=9)

    def update(frame):
        trail.set_data(xs[:frame + 1], ys[:frame + 1])
        agent.set_offsets([traj[frame]])
        prx = rss[min(frame, len(rss) - 1)]
        # _intensity is log10(mean |h|^2); show dB-ish
        txt.set_text(f"step {frame}/{len(traj)-1}   intensity={prx:.2f} (log10 power)")
        return trail, agent, txt

    anim = FuncAnimation(fig, update, frames=len(traj), interval=90, blit=True)
    gif = out_dir / f"{difficulty}_rf.gif"
    anim.save(gif, writer=PillowWriter(fps=12))
    plt.close(fig)
    print(f"wrote {png} and {gif}")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    env = None
    for stage in STAGES:
        cfg = stage_config(EnvConfig(), stage)
        if env is None:
            env = ADWANavigationEnv(cfg, seed=11)
        else:
            env.apply_curriculum(cfg)
        env.reset(split="train")
        print(f"{stage.difficulty}: {env.building_name} {env._spawn_info}")
        render_one(env, stage.difficulty, OUT)


if __name__ == "__main__":
    main()
