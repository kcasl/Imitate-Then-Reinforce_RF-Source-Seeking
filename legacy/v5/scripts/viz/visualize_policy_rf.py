"""Side-by-side policy GIFs on unseen maps: DAgger-only vs IL+FT, same spawn.

Background = metre-scale RSS field (FSPL + 18 dB/wall) from
visualize_rf_scenario. For each difficulty we search
unseen spawns and prefer one where the two policies disagree, so the GIF shows
the generalisation gap instead of two identical traces.

  python scripts/viz/visualize_policy_rf.py --dagger 'checkpoints/adwa_v3_s7_daggerbest_{d}.pt' \
      --ilft 'checkpoints/adwa_v3_s7_ftbest_{d}.pt' --tag v3_s7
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

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import torch

from adwa_env import ADWANavigationEnv, EnvConfig
from train_adwa_curriculum import STAGES, stage_config
from train_adwa_ppo import policy_from_checkpoint
from visualize_rf_scenario import draw_static, rss_field

plt.rcParams["font.family"] = "DejaVu Sans"


def load_policy(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    return policy_from_checkpoint(ck).to(device).eval()


def rollout(policy, env, device, seed, split):
    obs = env.reset(seed=seed, split=split)
    spawn = dict(env._spawn_info)
    res = env.resolution_m
    spawn["start_xy"] = (float(env.position[0]) * res, float(env.position[1]) * res)
    traj = [spawn["start_xy"]]
    hidden = policy.blank_memory(device)
    start = True
    done = False
    info = {"reached": False, "steps": 0}
    with torch.no_grad():
        while not done:
            direction, hidden = policy.greedy_direction(
                torch.as_tensor(obs, device=device), hidden, start)
            obs, _, done, info = env.step(direction)
            start = False
            traj.append((float(env.position[0]) * res, float(env.position[1]) * res))
    return traj, info, spawn


def pick_episode(dagger, ilft, env, device, split, tries):
    """Prefer IL+FT success & DAgger miss, then any disagreement, then first."""
    first = None
    disagree = None
    for seed in range(1000, 1000 + tries):
        a = rollout(dagger, env, device, seed, split)
        b = rollout(ilft, env, device, seed, split)
        ok_a, ok_b = bool(a[1]["reached"]), bool(b[1]["reached"])
        if first is None:
            first = (seed, a, b)
        if ok_b and not ok_a:
            return seed, a, b
        if disagree is None and ok_a != ok_b:
            disagree = (seed, a, b)
    return disagree or first


def render(env, seed, split, runs, difficulty, out_path, tag):
    env.reset(seed=seed, split=split)
    field, extent, _ = rss_field(env)
    spawn = runs[0][2]
    fig, axes = plt.subplots(1, 2, figsize=(16, 7.2))
    artists = []
    for ax, (name, (traj, info, _)) in zip(axes, (("DAgger-only", runs[0]), ("IL+FT", runs[1]))):
        verdict = "success" if info["reached"] else "miss"
        title = (f"{name} | {difficulty} | {env.building_name} (unseen {split}) | "
                 f"geo {spawn['geo_m']:.1f} m | walls {int(spawn.get('walls', 0))} | {verdict}")
        draw_static(ax, env, field, extent, spawn, title)
        trail, = ax.plot([], [], color="lime" if info["reached"] else "deepskyblue", lw=2.2)
        dot = ax.scatter([], [], s=70, c="white", edgecolors="black", zorder=6)
        txt = ax.text(0.02, 0.98, "", transform=ax.transAxes, va="top", fontsize=9,
                      bbox=dict(facecolor="white", alpha=0.85, edgecolor="none"))
        artists.append((traj, trail, dot, txt))
    fig.suptitle(f"{tag}: same spawn, RF-only policies (map never observed)", fontsize=12)
    fig.tight_layout()
    frames = max(len(a[0]) for a in artists)

    def update(frame):
        out = []
        for traj, trail, dot, txt in artists:
            i = min(frame, len(traj) - 1)
            xs, ys = zip(*traj[:i + 1])
            trail.set_data(xs, ys)
            dot.set_offsets([traj[i]])
            txt.set_text(f"step {i}/{len(traj) - 1}")
            out += [trail, dot, txt]
        return out

    stride = max(1, frames // 160)
    anim = FuncAnimation(fig, update, frames=range(0, frames, stride), interval=80, blit=True)
    anim.save(out_path, writer=PillowWriter(fps=12))
    update(frames - 1)
    fig.savefig(out_path.with_suffix(".png"), dpi=110)
    plt.close(fig)
    print(f"wrote {out_path}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dagger", required=True, help="path pattern with {d}")
    parser.add_argument("--ilft", required=True, help="path pattern with {d}")
    parser.add_argument("--tag", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--tries", type=int, default=12)
    parser.add_argument("--out", default="outputs/v3_protocol/viz")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    env = None
    for stage in STAGES:
        d = stage.difficulty
        cfg = stage_config(EnvConfig(), stage)
        if env is None:
            env = ADWANavigationEnv(cfg, seed=0)
        else:
            env.apply_curriculum(cfg)
        dagger = load_policy(args.dagger.format(d=d), device)
        ilft = load_policy(args.ilft.format(d=d), device)
        seed, a, b = pick_episode(dagger, ilft, env, device, args.split, args.tries)
        print(f"{d}: seed={seed} dagger={a[1]['reached']} ilft={b[1]['reached']}", flush=True)
        render(env, seed, args.split, (a, b), d,
               out_dir / f"policy_{args.tag}_{d}_{args.split}.gif", args.tag)


if __name__ == "__main__":
    main()
