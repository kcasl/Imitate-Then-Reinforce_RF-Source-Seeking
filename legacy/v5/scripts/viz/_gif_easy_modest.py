"""Replay one successful easy and modest eval episode; write GIFs."""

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
import numpy as np
import torch

from adwa_env import ADWANavigationEnv, DIFFICULTY_SPECS, EnvConfig
from train_adwa_ppo import RecurrentActorCritic

ROOT = Path("/data/jw_workspace/MIMO/MIMOPathFinder")
SICM = Path("/home/robust_lab/jw_workspace/SICM/paper/figs")

JOBS = (
    # Replay the end-of-stage eval stream; keep the nicest success
    # (LOS-blocked, then extra path, then more steps).
    dict(name="easy", ckpt="checkpoints/adwa_split_easy.pt", steps=22544,
         splits=("train", "val", "test"), n=6),
    dict(name="modest", ckpt="checkpoints/adwa_split_modest.pt", steps=45489,
         splits=("train", "val", "test"), n=6),
)


def stage_config(raw: dict, difficulty: str) -> EnvConfig:
    valid = {f.name for f in fields(EnvConfig)}
    cfg = EnvConfig(**{k: v for k, v in raw.items() if k in valid})
    spec = DIFFICULTY_SPECS[difficulty]
    return replace(
        cfg,
        difficulty=difficulty,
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
    return traj, info, dict(getattr(env, "_spawn_info", {}))


def save_gif(env, traj, info, spawn, difficulty: str, path: Path):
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
           title=(f"{difficulty}  {env.building_name}  geo={spawn.get('geo_m', 0):.1f}m  "
                  f"{'LOS-blocked' if spawn.get('los_blocked') else 'LOS'}  "
                  f"{tag} in {info.get('steps', 0)} steps"))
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
    anim.save(path.with_suffix(".gif"), writer="pillow", fps=8)
    env.position = np.asarray(traj[-1], dtype=float)
    env.render(traj).savefig(path.with_suffix(".png"), dpi=140, bbox_inches="tight")
    plt.close(fig)


def score(info, spawn):
    return (
        int(info.get("reached", False)),
        int(bool(spawn.get("los_blocked"))),
        float(spawn.get("extra_m", 0.0)),
        int(info.get("steps", 0)),
    )


def run_job(job):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ROOT / job["ckpt"], map_location=device, weights_only=False)
    policy = RecurrentActorCritic(
        ckpt["observation_size"], memory_size=int(ckpt.get("memory_size", 16)))
    policy.load_state_dict(ckpt["model"])
    policy.to(device)
    policy.eval()
    env = ADWANavigationEnv(stage_config(ckpt.get("env_config", {}), job["name"]),
                            seed=7 + job["steps"])
    print(f"=== {job['name']} ckpt steps={ckpt.get('total_steps')} device={device} ===", flush=True)

    def rollout_dev(split):
        observation = env.reset(split=split)
        hidden = policy.blank_memory(device)
        start = True
        done = False
        traj = [(float(env.position[0]), float(env.position[1]))]
        info = {"reached": False}
        while not done:
            direction, hidden = policy.greedy_direction(
                torch.as_tensor(observation, device=device), hidden, start)
            observation, _, done, info = env.step(direction)
            traj.append((float(env.position[0]), float(env.position[1])))
            start = False
        return traj, info, dict(getattr(env, "_spawn_info", {}))

    best = None
    for split in job["splits"]:
        for i in range(job["n"]):
            traj, info, spawn = rollout_dev(split)
            print(f"  {split}[{i}] {info.get('building')} reached={info['reached']} "
                  f"steps={info['steps']} geo={spawn.get('geo_m', 0):.1f}m "
                  f"extra={spawn.get('extra_m', 0):.1f}m LOS={bool(spawn.get('los_blocked'))}",
                  flush=True)
            cand = (score(info, spawn), traj, info, spawn,
                    env.building_name, tuple(int(v) for v in env.source))
            if best is None or cand[0] > best[0]:
                best = cand
    if best is None or not best[2].get("reached"):
        raise SystemExit(f"{job['name']} had no successful replay")
    _, traj, info, spawn, building, source = best
    env._select_building(building)
    env.source = np.asarray(source, dtype=float)
    print(f"  PICK {building} steps={info['steps']} "
          f"geo={spawn.get('geo_m', 0):.1f}m extra={spawn.get('extra_m', 0):.1f}m "
          f"LOS={bool(spawn.get('los_blocked'))}", flush=True)
    stem = f"{job['name']}_example"
    save_gif(env, traj, info, spawn, job["name"], ROOT / "outputs" / stem)
    save_gif(env, traj, info, spawn, job["name"], SICM / stem)
    print(f"  wrote {stem}.gif", flush=True)


def main():
    for job in JOBS:
        run_job(job)


if __name__ == "__main__":
    main()
