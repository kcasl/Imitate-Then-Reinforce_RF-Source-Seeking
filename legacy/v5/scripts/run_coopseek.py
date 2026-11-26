#!/usr/bin/env python3
"""Smoke / eval for Explorer–Coordinator RF seeking.

  python scripts/run_coopseek.py --episodes 2
  python scripts/run_coopseek.py --il --il-steps 200
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from adwa_env import DIFFICULTY_SPECS, EnvConfig
from coopseek.env import CoopSeekEnv
from coopseek.policy import CoopExplorerPolicy
from coopseek.spec import OBS_DIM, REPORT_SEEDS
from rfseek.losses.imitation import ILLossWeights
from rfseek.train.buffer import DaggerBuffer
from coopseek.dagger import collect_coop_dagger
from rfseek.train.collect import clone_diagnostics, train_dagger
from rfseek.train.config import Stage, stage_config
from rfseek.train.freeze import set_il_trainable


def teacher_episode(env: CoopSeekEnv) -> dict:
    obs = env.reset(split="train")
    done = False
    info = {}
    trail_e, trail_c = [env.position.copy()], [env.coord.position.copy()]
    while not done:
        obs, _, done, info = env.step(env.expert_action())
        trail_e.append(env.position.copy())
        trail_c.append(env.coord.position.copy())
    return {
        "reached": bool(info.get("reached")),
        "steps": int(info.get("steps", 0)),
        "path_m": float(info.get("path_m", 0.0)),
        "d_ce_m": float(info.get("d_ce_m", 0.0)),
        "building": info.get("building"),
        "obs_dim": int(obs.shape[0]),
        "travel_e_cells": float(np.linalg.norm(trail_e[-1] - trail_e[0])),
        "travel_c_cells": float(np.linalg.norm(trail_c[-1] - trail_c[0])),
    }


def _log(path: Path, row: dict) -> None:
    line = json.dumps(row)
    print(line, flush=True)
    with path.open("a") as f:
        f.write(line + "\n")


def train_il(env: CoopSeekEnv, seed: int, out: Path) -> None:
    """Cooperative DAgger: Explorer clones teacher on Coordinator-fused states."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = CoopExplorerPolicy(observation_size=OBS_DIM).to(device)
    set_il_trainable(net)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    buf = DaggerBuffer()
    rng = np.random.default_rng(seed)
    log_path = out / f"train_s{seed}.jsonl"
    ckpt_dir = out / f"s{seed}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    stages = (("easy", 4, 16), ("modest", 3, 16), ("hard", 3, 16))
    print(f"coopseek IL device={device} seed={seed} stages={stages}", flush=True)
    for name, aggs, n_ep in stages:
        st = Stage(name, name, aggregations=aggs, collect_episodes=n_ep,
                   greedy_gate=1.01, ppo_steps=0, bc_coef=1.0)
        env.apply_curriculum(stage_config(env.config, st))
        print(f"=== stage={name} ===", flush=True)
        for agg in range(aggs):
            beta = 1.0 if aggs == 1 else 1.0 - agg / max(aggs - 1, 1)
            mix, n_steps, reached, n_disc = collect_coop_dagger(
                net, env, device, rng, beta, n_ep, buf, stop_dwell=4)
            fit = train_dagger(net, opt, buf, rng, device, max_steps=800,
                               weights=ILLossWeights())
            clone = clone_diagnostics(net, env, device, episodes=6)
            row = {
                "phase": "coop-dagger", "stage": name, "agg": agg, "beta": beta,
                "seed": seed, "mix_success": mix, "n_steps": n_steps,
                "n_discover": n_disc,
                "reached": float(np.mean(reached)) if reached else 0.0,
                **{k: fit[k] for k in ("loss", "heading_nll", "go_bce", "stop_bce")},
                "head_err_deg": clone["head_err_deg"],
                "go_acc": clone["go_acc"],
                "stop_recall": clone["stop_recall"],
            }
            _log(log_path, row)
            torch.save({"state_dict": net.state_dict(), "obs_dim": OBS_DIM,
                        "seed": seed, "stage": name, "agg": agg},
                       ckpt_dir / f"explorer_s{seed}_{name}_a{agg}.pt")
        torch.save({"state_dict": net.state_dict(), "obs_dim": OBS_DIM,
                    "seed": seed, "stage": name},
                   ckpt_dir / f"explorer_s{seed}_dagger_{name}.pt")
    torch.save({"state_dict": net.state_dict(), "obs_dim": OBS_DIM, "seed": seed},
               ckpt_dir / f"explorer_s{seed}_last.pt")
    print(f"wrote {ckpt_dir / f'explorer_s{seed}_last.pt'}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=0)
    p.add_argument("--seed", type=int, default=REPORT_SEEDS[0])
    p.add_argument("--il", action="store_true")
    p.add_argument("--train", action="store_true", help="full easy→hard DAgger IL")
    p.add_argument("--il-steps", type=int, default=200)
    p.add_argument("--out", type=str, default="outputs/coopseek")
    args = p.parse_args()
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    env = CoopSeekEnv(EnvConfig(max_steps=80, difficulty="easy"), seed=args.seed)
    if args.episodes > 0:
        rows = [teacher_episode(env) for _ in range(args.episodes)]
        print(json.dumps(rows, indent=2))
        (out / "smoke.json").write_text(json.dumps(rows, indent=2))
    if args.train:
        train_il(env, args.seed, out)
        return
    if args.il:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        net = CoopExplorerPolicy(observation_size=OBS_DIM).to(device)
        opt = torch.optim.Adam(net.parameters(), lr=3e-4)
        buf = DaggerBuffer()
        rng = np.random.default_rng(args.seed)
        collect_coop_dagger(net, env, device, rng, beta=1.0, n_episodes=8, buffer=buf)
        stats = train_dagger(net, opt, buf, rng, device, max_steps=args.il_steps,
                             weights=ILLossWeights())
        print(json.dumps(stats, indent=2))
        torch.save({"state_dict": net.state_dict(), "obs_dim": OBS_DIM},
                   out / "explorer_il.pt")
        print(f"wrote {out / 'explorer_il.pt'}")


if __name__ == "__main__":
    main()
