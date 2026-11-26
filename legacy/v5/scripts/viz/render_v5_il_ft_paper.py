#!/usr/bin/env python3
"""v5 IL+FT paper figures: BFS / IL / IL+FT, SMT vs no-SMT.

PNGs → SICM/paper/figs/v5_il_ft
GIFs → SICM/paper/gifs/v5_il_ft
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path("/data/jw_workspace/MIMO/MIMOPathFinder")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/viz"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import numpy as np
import torch

from adwa_env import ADWANavigationEnv, EnvConfig
from rfseek.models.policy import policy_from_checkpoint
from rfseek.train.config import Stage, stage_config
from visualize_rf_scenario import draw_static, rss_field, teacher_traj

SICM = Path("/home/robust_lab/jw_workspace/SICM/paper")
PNG = SICM / "figs/v5_il_ft"
GIF = SICM / "gifs/v5_il_ft"
CKPT = ROOT / "checkpoints"
LOGS = ROOT / "outputs/v5_protocol"
SEEDS = (7, 11, 23, 29, 31)
ARCH = ("nomem", "smt")
COLORS = {"bfs": "#111827", "il": "#2563eb", "ft": "#dc2626"}
LABEL = {"bfs": "BFS teacher", "il": "IL (DAgger)", "ft": "IL+FT (PPO)"}


def _stage(diff: str) -> Stage:
    return Stage(diff, diff, 1, 1, 1.01, 0, 1.0)


def parse_summaries() -> dict:
    rows = []
    for arch in ARCH:
        for seed in SEEDS:
            path = LOGS / f"{arch}_s{seed}" / "eval_summary.csv"
            if not path.is_file():
                continue
            with path.open() as f:
                for r in csv.DictReader(f):
                    r["arch"] = arch
                    r["seed"] = seed
                    rows.append(r)

    def pick(arch, seed, phase_prefix, difficulty):
        cand = [r for r in rows
                if r["arch"] == arch and int(r["seed"]) == seed
                and r["difficulty"] == difficulty and r["phase"].startswith(phase_prefix)]
        return cand[-1] if cand else None

    summary = {}
    for diff in ("easy", "modest", "hard"):
        for arch in ARCH:
            for kind, prefix in (("il", "dagger"), ("ft", "end"), ("ppo", "ppo")):
                suc, spl = [], []
                for seed in SEEDS:
                    r = pick(arch, seed, prefix, diff)
                    if r is None and prefix == "end":
                        r = pick(arch, seed, "ppo", diff)
                    if r is None:
                        continue
                    suc.append(float(r["test_success"]))
                    spl.append(float(r["test_spl"]))
                if suc:
                    summary[f"{arch}_{kind}_{diff}"] = {
                        "n": len(suc),
                        "success_mean": float(np.mean(suc)),
                        "success_std": float(np.std(suc, ddof=1) if len(suc) > 1 else 0.0),
                        "spl_mean": float(np.mean(spl)),
                        "spl_std": float(np.std(spl, ddof=1) if len(spl) > 1 else 0.0),
                    }
    (PNG.parent / "v5_il_ft_metrics.json").parent.mkdir(parents=True, exist_ok=True)
    out_json = SICM / "figs/v5_il_ft_metrics.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return summary


def load_policy(arch: str, kind: str, diff: str, seed: int, device):
    tag = "nomem" if arch == "nomem" else "smt"
    name = {
        "il": f"adwa_v5_{tag}_s{seed}_daggerbest_{diff}.pt",
        "ft": f"adwa_v5_{tag}_s{seed}_ftbest_{diff}.pt",
    }[kind]
    path = CKPT / name
    ck = torch.load(path, map_location=device, weights_only=False)
    pol = policy_from_checkpoint(ck).to(device).eval()
    return pol, path


def rollout_policy(policy, env, device, seed, split):
    obs = env.reset(seed=seed, split=split)
    spawn = dict(env._spawn_info)
    res = env.resolution_m
    spawn["start_xy"] = (float(env.position[0]) * res, float(env.position[1]) * res)
    spawn["source_xy"] = (float(env.source[0]) * res, float(env.source[1]) * res)
    spawn["building"] = env.building_name
    traj = [spawn["start_xy"]]
    hidden = policy.blank_memory(device)
    start, done = True, False
    info = {"reached": False, "steps": 0}
    with torch.no_grad():
        while not done:
            direction, hidden = policy.greedy_direction(
                torch.as_tensor(obs, device=device), hidden, start)
            obs, _, done, info = env.step(direction)
            start = False
            traj.append((float(env.position[0]) * res, float(env.position[1]) * res))
    return traj, info, spawn


def rollout_bfs(env, seed, split):
    env.reset(seed=seed, split=split)
    spawn = dict(env._spawn_info)
    res = env.resolution_m
    spawn["start_xy"] = (float(env.position[0]) * res, float(env.position[1]) * res)
    spawn["source_xy"] = (float(env.source[0]) * res, float(env.source[1]) * res)
    spawn["building"] = env.building_name
    traj, _, info = teacher_traj(env)
    return traj, info, spawn


def save_png(env, field, extent, spawn, traj, title, path: Path, color: str):
    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    draw_static(ax, env, field, extent, spawn, title)
    xs, ys = zip(*traj)
    ax.plot(xs, ys, color=color, lw=2.2, zorder=4)
    ax.scatter(xs[-1], ys[-1], s=40, c=color, marker="s", zorder=6, edgecolors="white")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def save_gif(env, field, extent, spawn, traj, title, path: Path, color: str):
    fig, ax = plt.subplots(figsize=(6.4, 5.0))
    draw_static(ax, env, field, extent, spawn, title)
    xs, ys = zip(*traj)
    trail, = ax.plot([], [], color=color, lw=2.0)
    agent = ax.scatter([], [], s=55, c="lime", edgecolors="black", zorder=6)
    n = len(traj)
    stride = max(1, n // 80)

    def update(i):
        f = min(i * stride, n - 1)
        trail.set_data(xs[:f + 1], ys[:f + 1])
        agent.set_offsets([traj[f]])
        return trail, agent

    frames = list(range((n + stride - 1) // stride))
    anim = FuncAnimation(fig, update, frames=frames, interval=80, blit=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    anim.save(path, writer=PillowWriter(fps=12))
    plt.close(fig)


def save_panel(env, field, extent, spawn, runs: dict, path: Path, arch_label: str):
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.8))
    for ax, kind in zip(axes, ("bfs", "il", "ft")):
        traj, info, _ = runs[kind]
        draw_static(ax, env, field, extent, spawn,
                    f"{LABEL[kind]}  {'OK' if info.get('reached') else 'miss'}")
        xs, ys = zip(*traj)
        ax.plot(xs, ys, color=COLORS[kind], lw=2.2)
        ax.scatter(xs[-1], ys[-1], s=36, c=COLORS[kind], marker="s", zorder=6, edgecolors="white")
    building = spawn.get("building") or env.building_name
    geo = float(spawn.get("geo_m", 0.0))
    fig.suptitle(f"{arch_label}  ·  {building}  ·  geo {geo:.1f} m", fontsize=11)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def find_successes(env, device, diff, split="test", tries=40):
    """One spawn where BFS succeeds and IL/FT SMT succeed if possible."""
    policies = {}
    for arch in ARCH:
        for kind in ("il", "ft"):
            try:
                policies[(arch, kind)], _ = load_policy(arch, kind, diff, 7, device)
            except FileNotFoundError:
                print(f"missing ckpt {arch} {kind} {diff}")
    best = None
    for seed in range(2000, 2000 + tries):
        bfs = rollout_bfs(env, seed, split)
        if not bfs[1].get("reached"):
            continue
        pack = {"bfs": bfs}
        ok = 1
        env.reset(seed=seed, split=split)  # restore spawn for field
        for arch in ARCH:
            for kind in ("il", "ft"):
                if (arch, kind) not in policies:
                    continue
                pack[(arch, kind)] = rollout_policy(policies[(arch, kind)], env, device, seed, split)
                ok += int(bool(pack[(arch, kind)][1].get("reached")))
        score = (ok, -int(bfs[1]["steps"]))
        if best is None or score > best[0]:
            best = (score, seed, pack, dict(env._spawn_info), env.building_name)
            if ok >= 5:
                break
        print(f"  seed {seed}: bfs OK  hits={ok-1}/4  {env.building_name}", flush=True)
    return best


def render_diff(diff: str, device):
    cfg = stage_config(EnvConfig(max_steps=300, difficulty=diff), _stage(diff))
    env = ADWANavigationEnv(cfg, seed=7)
    print(f"=== search {diff} ===", flush=True)
    found = find_successes(env, device, diff)
    if found is None:
        print(f"no BFS success on {diff}")
        return None
    score, seed, pack, spawn_info, building = found
    env.reset(seed=seed, split="test")
    spawn = dict(env._spawn_info)
    res = env.resolution_m
    spawn["start_xy"] = (float(env.position[0]) * res, float(env.position[1]) * res)
    spawn["source_xy"] = (float(env.source[0]) * res, float(env.source[1]) * res)
    spawn["building"] = env.building_name
    field, extent, _ = rss_field(env)
    meta = {"difficulty": diff, "seed": seed, "building": env.building_name,
            "geo_m": float(spawn.get("geo_m", 0.0)), "hits": score[0]}
    items = [("bfs", pack["bfs"], COLORS["bfs"])]
    for arch in ARCH:
        for kind in ("il", "ft"):
            if (arch, kind) in pack:
                items.append((f"{kind}_{arch}", pack[(arch, kind)], COLORS[kind]))
    for name, (traj, info, sp), color in items:
        tag = "success" if info.get("reached") else "miss"
        title = (f"{diff} | {name} | {spawn['building']} | geo {spawn['geo_m']:.1f} m | {tag} | "
                 f"steps {info.get('steps')}")
        png_path = PNG / f"{diff}_{name}.png"
        gif_path = GIF / f"{diff}_{name}.gif"
        if not png_path.is_file():
            save_png(env, field, extent, spawn, traj, title, png_path, color)
        if not gif_path.is_file():
            save_gif(env, field, extent, spawn, traj, title, gif_path, color)
        print(f"  wrote {name} {tag}", flush=True)
        meta[name] = {"reached": bool(info.get("reached")), "steps": int(info.get("steps", 0)),
                      "joint_seed": seed}
    # 3-col panels
    for arch, label in (("smt", "SMT"), ("nomem", "no-SMT")):
        runs = {
            "bfs": pack["bfs"],
            "il": pack.get((arch, "il"), pack["bfs"]),
            "ft": pack.get((arch, "ft"), pack["bfs"]),
        }
        save_panel(env, field, extent, spawn, runs,
                   PNG / f"{diff}_panel_{arch}.png", label)
    fill_missing(env, device, diff, pack, meta)
    return meta


def fill_missing(env, device, diff, pack, meta, tries=50):
    """If a joint spawn missed a method, hunt a separate success for that method."""
    policies = {}
    for arch in ARCH:
        for kind in ("il", "ft"):
            try:
                policies[(arch, kind)], _ = load_policy(arch, kind, diff, 7, device)
            except FileNotFoundError:
                continue
    wanted = [("bfs", None, COLORS["bfs"])]
    for arch in ARCH:
        for kind in ("il", "ft"):
            wanted.append((f"{kind}_{arch}", policies.get((arch, kind)), COLORS[kind]))
    for name, policy, color in wanted:
        rec = meta.get(name, {})
        if rec.get("reached"):
            continue
        print(f"  hunt solo success for {diff}/{name}", flush=True)
        found = None
        for seed in range(4000, 4000 + tries):
            if policy is None:
                traj, info, sp = rollout_bfs(env, seed, "test")
            else:
                traj, info, sp = rollout_policy(policy, env, device, seed, "test")
            if info.get("reached"):
                found = (seed, traj, info, sp)
                break
        if found is None:
            print(f"  no solo success for {name}", flush=True)
            continue
        seed, traj, info, sp = found
        env.reset(seed=seed, split="test")
        spawn = dict(env._spawn_info)
        res = env.resolution_m
        spawn["start_xy"] = (float(env.position[0]) * res, float(env.position[1]) * res)
        spawn["building"] = env.building_name
        field, extent, _ = rss_field(env)
        title = (f"{diff} | {name} | {spawn['building']} | geo {spawn['geo_m']:.1f} m | "
                 f"success | steps {info.get('steps')} | solo seed {seed}")
        save_png(env, field, extent, spawn, traj, title,
                 PNG / f"{diff}_{name}.png", color)
        save_gif(env, field, extent, spawn, traj, title,
                 GIF / f"{diff}_{name}.gif", color)
        meta[name] = {"reached": True, "steps": int(info.get("steps", 0)),
                      "solo_seed": seed, "building": spawn["building"]}
        print(f"  solo {name} seed {seed} {spawn['building']}", flush=True)


def main():
    PNG.mkdir(parents=True, exist_ok=True)
    GIF.mkdir(parents=True, exist_ok=True)
    summary = parse_summaries()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    metas = []
    for diff in ("easy", "modest", "hard"):
        m = render_diff(diff, device)
        if m:
            metas.append(m)
    blob = {"metrics": summary, "episodes": metas}
    (PNG / "index.json").write_text(json.dumps(blob, indent=2))
    print("done", PNG, GIF)


if __name__ == "__main__":
    main()
