"""v4 policy GIFs: SMT on vs off, one test episode per difficulty.

Val-selected DAgger checkpoints. Same spawn for both models.
"""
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
from matplotlib.animation import FuncAnimation, PillowWriter
import torch

from adwa_env import ADWANavigationEnv, EnvConfig
from train_adwa_curriculum import STAGES_V4, stage_config
from train_adwa_ppo import policy_from_checkpoint
from visualize_rf_scenario import draw_static, rss_field

ROOT = Path("/data/jw_workspace/MIMO/MIMOPathFinder")
OUT = ROOT / "outputs/v4_protocol/viz"
SICM = Path("/home/robust_lab/jw_workspace/SICM/paper/figs")
XFER = Path("/tmp/xfer")
CKPT = ROOT / "checkpoints"

LABEL = {"nomem": "no-SMT (FF)", "smt": "SMT (M=16)"}
CKPTS = {
    "nomem": "adwa_v4_nomem_s7_daggerbest_{d}.pt",
    "smt": "adwa_v4_smt_s7_daggerbest_{d}.pt",
}


def load_policy(kind: str, difficulty: str, device):
    path = CKPT / CKPTS[kind].format(d=difficulty)
    ck = torch.load(path, map_location=device, weights_only=False)
    policy = policy_from_checkpoint(ck).to(device).eval()
    return policy, path


def rollout(policy, env, device, seed, split):
    obs = env.reset(seed=seed, split=split)
    spawn = dict(env._spawn_info)
    res = env.resolution_m
    spawn["start_xy"] = (float(env.position[0]) * res, float(env.position[1]) * res)
    traj = [spawn["start_xy"]]
    hidden = policy.blank_memory(device)
    start, done = True, False
    info = {"reached": False, "steps": 0, "remaining_geo_m": float("nan")}
    with torch.no_grad():
        while not done:
            direction, hidden = policy.greedy_direction(
                torch.as_tensor(obs, device=device), hidden, start)
            obs, _, done, info = env.step(direction)
            start = False
            traj.append((float(env.position[0]) * res, float(env.position[1]) * res))
    return traj, info, spawn


def pick_seed(policies, env, device, split, tries=24):
    """Prefer both-success, then any success, then closest miss."""
    best = None
    for seed in range(1000, 1000 + tries):
        runs = {k: rollout(p, env, device, seed, split) for k, p in policies.items()}
        ok = {k: bool(runs[k][1]["reached"]) for k in runs}
        geo = min(float(runs[k][1].get("remaining_geo_m", 99)) for k in runs)
        steps = sum(int(runs[k][1].get("steps", 0)) for k in runs)
        score = (int(ok["nomem"]) + int(ok["smt"]), int(any(ok.values())), -geo, -steps)
        cand = (score, seed, runs)
        if best is None or cand[0] > best[0]:
            best = cand
        print(
            f"  seed {seed}: nomem={'OK' if ok['nomem'] else 'miss'} "
            f"smt={'OK' if ok['smt'] else 'miss'} "
            f"{runs['nomem'][2]['geo_m']:.1f}m {env.building_name}",
            flush=True,
        )
        if ok["nomem"] and ok["smt"]:
            return seed, runs
    return best[1], best[2]


def _title(kind, difficulty, env, spawn, info):
    verdict = "success" if info["reached"] else "miss"
    los = "NLOS" if spawn.get("los_blocked") else "LOS"
    return (
        f"{LABEL[kind]} | {difficulty} | {env.building_name} (test) | "
        f"geo {spawn['geo_m']:.1f} m | walls {int(spawn.get('walls', 0))} | "
        f"{los} | {verdict} {info['steps']} steps"
    )


def render_one(env, seed, split, traj, info, spawn, kind, difficulty, dests):
    env.reset(seed=seed, split=split)
    field, extent, _ = rss_field(env)
    fig, ax = plt.subplots(figsize=(9.2, 7.2))
    draw_static(ax, env, field, extent, spawn, _title(kind, difficulty, env, spawn, info))
    color = "lime" if info["reached"] else "deepskyblue"
    trail, = ax.plot([], [], color=color, lw=2.2)
    dot = ax.scatter([], [], s=70, c="white", edgecolors="black", zorder=6)
    txt = ax.text(0.02, 0.98, "", transform=ax.transAxes, va="top", fontsize=9,
                  bbox=dict(facecolor="white", alpha=0.85, edgecolor="none"))
    frames = len(traj)
    stride = max(1, frames // 140)

    def update(frame):
        i = min(frame, frames - 1)
        xs, ys = zip(*traj[: i + 1])
        trail.set_data(xs, ys)
        dot.set_offsets([traj[i]])
        txt.set_text(f"step {i}/{frames - 1}")
        return trail, dot, txt

    anim = FuncAnimation(fig, update, frames=range(0, frames, stride),
                         interval=80, blit=True)
    stem = f"v4_{kind}_{difficulty}_test"
    for dest in dests:
        dest.mkdir(parents=True, exist_ok=True)
        gif = dest / f"{stem}.gif"
        anim.save(gif, writer=PillowWriter(fps=12))
        update(frames - 1)
        fig.savefig(dest / f"{stem}.png", dpi=110)
        print(f"wrote {gif}", flush=True)
    plt.close(fig)


def render_compare(env, seed, split, runs, difficulty, dests):
    env.reset(seed=seed, split=split)
    field, extent, _ = rss_field(env)
    fig, axes = plt.subplots(1, 2, figsize=(16, 7.2))
    artists = []
    for ax, kind in zip(axes, ("nomem", "smt")):
        traj, info, spawn = runs[kind]
        draw_static(ax, env, field, extent, spawn,
                    _title(kind, difficulty, env, spawn, info))
        color = "lime" if info["reached"] else "deepskyblue"
        trail, = ax.plot([], [], color=color, lw=2.2)
        dot = ax.scatter([], [], s=70, c="white", edgecolors="black", zorder=6)
        txt = ax.text(0.02, 0.98, "", transform=ax.transAxes, va="top", fontsize=9,
                      bbox=dict(facecolor="white", alpha=0.85, edgecolor="none"))
        artists.append((traj, trail, dot, txt))
    fig.suptitle(
        f"v4 DAgger, same test spawn  ·  {difficulty}  ·  seed {seed}",
        fontsize=12,
    )
    fig.tight_layout()
    frames = max(len(a[0]) for a in artists)
    stride = max(1, frames // 140)

    def update(frame):
        out = []
        for traj, trail, dot, txt in artists:
            i = min(frame, len(traj) - 1)
            xs, ys = zip(*traj[: i + 1])
            trail.set_data(xs, ys)
            dot.set_offsets([traj[i]])
            txt.set_text(f"step {i}/{len(traj) - 1}")
            out += [trail, dot, txt]
        return out

    anim = FuncAnimation(fig, update, frames=range(0, frames, stride),
                         interval=80, blit=True)
    stem = f"v4_compare_{difficulty}_test"
    for dest in dests:
        dest.mkdir(parents=True, exist_ok=True)
        gif = dest / f"{stem}.gif"
        anim.save(gif, writer=PillowWriter(fps=12))
        update(frames - 1)
        fig.savefig(dest / f"{stem}.png", dpi=110)
        print(f"wrote {gif}", flush=True)
    plt.close(fig)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dests = (OUT, SICM, XFER)
    env = None
    for stage in STAGES_V4:
        d = stage.difficulty
        cfg = stage_config(EnvConfig(rf_only_reward=True), stage)
        if env is None:
            env = ADWANavigationEnv(cfg, seed=7)
        else:
            env.apply_curriculum(cfg)
        policies = {}
        for kind in ("nomem", "smt"):
            policies[kind], path = load_policy(kind, d, device)
            print(f"{d} {kind}: {path.name} use_memory={policies[kind].use_memory}",
                  flush=True)
        seed, runs = pick_seed(policies, env, device, "test")
        print(f"PICK {d} seed={seed} nomem={runs['nomem'][1]['reached']} "
              f"smt={runs['smt'][1]['reached']} {env.building_name}", flush=True)
        for kind in ("nomem", "smt"):
            traj, info, spawn = runs[kind]
            render_one(env, seed, "test", traj, info, spawn, kind, d, dests)
        render_compare(env, seed, "test", runs, d, dests)


if __name__ == "__main__":
    main()
