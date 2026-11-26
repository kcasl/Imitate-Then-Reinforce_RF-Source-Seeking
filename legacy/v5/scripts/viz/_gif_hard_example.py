"""Replay the known hard-stage success and write one GIF."""

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from dataclasses import fields, replace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import torch

from adwa_env import ADWANavigationEnv, DIFFICULTY_SPECS, EnvConfig
from train_adwa_ppo import RecurrentActorCritic

CKPT = Path("checkpoints/adwa_split_hard.pt")
OUT = Path("/data/jw_workspace/MIMO/MIMOPathFinder/outputs/hard_example")
SICM = Path("/home/robust_lab/jw_workspace/SICM/paper/figs/hard_example")
EVAL_SEED = 7 + 68525  # trainer maybe_eval seed at end-hard


def hard_config(raw: dict) -> EnvConfig:
    valid = {f.name for f in fields(EnvConfig)}
    cfg = EnvConfig(**{k: v for k, v in raw.items() if k in valid})
    spec = DIFFICULTY_SPECS["hard"]
    return replace(
        cfg,
        difficulty="hard",
        min_start_source_distance_m=spec["min_m"],
        max_start_source_distance_m=spec["max_m"],
        require_detour=spec["require_detour"],
    )


def rollout(env, policy, split: str):
    observation = env.reset(split=split)
    hidden = policy.blank_memory()
    start = True
    done = False
    traj = [(float(env.position[0]), float(env.position[1]))]
    info = {"reached": False}
    while not done:
        direction, hidden = policy.greedy_direction(
            torch.as_tensor(observation), hidden, start)
        observation, _, done, info = env.step(direction)
        traj.append((float(env.position[0]), float(env.position[1])))
        start = False
    spawn = dict(getattr(env, "_spawn_info", {}))
    return traj, info, spawn


def save_gif(env, traj, info, spawn, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.imshow(env.world, origin="upper", cmap="gray_r", interpolation="nearest")
    ax.scatter(*env.source, marker="*", s=220, c="crimson", label="RF source", zorder=3)
    ax.scatter(*traj[0], s=80, c="gold", edgecolors="black", label="start", zorder=3)
    trail, = ax.plot([], [], color="deepskyblue", lw=2.2, label="policy")
    agent = ax.scatter([], [], s=90, c="lime", edgecolors="black", zorder=4)
    ny, nx = env.world.shape
    tag = "success" if info.get("reached") else "miss"
    ax.set(xlim=(0, nx - 1), ylim=(ny - 1, 0), aspect="equal",
           title=(f"hard  {env.building_name}  geo={spawn.get('geo_m', 0):.1f}m  "
                  f"LOS-blocked  {tag} in {info.get('steps', 0)} steps"))
    ax.legend(loc="lower right")
    step_text = ax.text(0.02, 0.98, "", transform=ax.transAxes, va="top",
                        bbox=dict(facecolor="white", alpha=0.8, edgecolor="none"))

    def update(frame):
        xs, ys = zip(*traj[:frame + 1])
        trail.set_data(xs, ys)
        agent.set_offsets([traj[frame]])
        step_text.set_text(f"step {frame}/{len(traj) - 1}")
        return trail, agent, step_text

    anim = FuncAnimation(fig, update, frames=len(traj), interval=80, repeat=False)
    gif = path.with_suffix(".gif")
    png = path.with_suffix(".png")
    anim.save(gif, writer="pillow", fps=8)
    env.position = __import__("numpy").asarray(traj[-1], dtype=float)
    env.render(traj).savefig(png, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return gif, png


def main():
    ckpt = torch.load(CKPT, map_location="cpu", weights_only=False)
    policy = RecurrentActorCritic(
        ckpt["observation_size"], memory_size=int(ckpt.get("memory_size", 16)))
    policy.load_state_dict(ckpt["model"])
    policy.eval()
    env = ADWANavigationEnv(hard_config(ckpt.get("env_config", {})), seed=EVAL_SEED)
    print(f"ckpt={CKPT} phase={ckpt.get('phase')} steps={ckpt.get('total_steps')}", flush=True)

    chosen = None
    for _ in range(6):
        rollout(env, policy, "train")
    for i in range(6):
        traj, info, spawn = rollout(env, policy, "val")
        print(f"replay val[{i}] {info.get('building')} reached={info['reached']} "
              f"steps={info['steps']} geo={spawn.get('geo_m', 0):.1f}m", flush=True)
        if info["reached"] and chosen is None:
            chosen = (traj, info, spawn)

    if chosen is None:
        raise SystemExit("expected Sands2 hard success did not replay")

    traj, info, spawn = chosen
    gif, png = save_gif(env, traj, info, spawn, OUT)
    SICM.parent.mkdir(parents=True, exist_ok=True)
    save_gif(env, traj, info, spawn, SICM)
    print(f"GIF {gif}  PNG {png}  building={info['building']} "
          f"steps={info['steps']} geo={spawn['geo_m']:.1f}m extra={spawn['extra_m']:.1f}m",
          flush=True)


if __name__ == "__main__":
    main()
