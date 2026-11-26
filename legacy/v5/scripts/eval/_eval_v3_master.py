"""Paired n-episode eval per (method, difficulty, split); writes per-episode CSV.

Every cell re-seeds the env from (difficulty, split), so all methods face the
same spawns. Run one group per process, then aggregate with
scripts/report/_report_v3.py.

  python scripts/eval/_eval_v3_master.py --group teacher
  python scripts/eval/_eval_v3_master.py --group v2
  python scripts/eval/_eval_v3_master.py --group v3 --seed 7
"""
from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import argparse
import csv
import zlib
from pathlib import Path

import numpy as np
import torch

from adwa_env import ADWANavigationEnv, EnvConfig
from train_adwa_curriculum import evaluate_detailed, spl_score, stage_config, STAGES
from train_adwa_ppo import RecurrentActorCritic

SPLITS = ("train", "val_seen", "val_unseen", "test")
DIFFS = ("easy", "modest", "hard")
OUT = Path("outputs/v3_protocol/eval")
FIELDS = ("group", "seed", "method", "difficulty", "split", "episode", "building",
          "geo_m", "walls", "los_blocked", "success", "spl", "ep_steps", "remaining_geo_m")


def cell_seed(difficulty: str, split: str) -> int:
    return zlib.crc32(f"{difficulty}/{split}".encode()) % (2**31)


def load_policy(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    policy = RecurrentActorCritic(ck["observation_size"],
                                  memory_size=int(ck.get("memory_size", 16)))
    policy.load_state_dict(ck["model"])
    return policy.to(device).eval()


def jobs_for(group: str, seed: int):
    """(method, checkpoint or None, difficulty)."""
    if group == "teacher":
        return [("teacher", None, d) for d in DIFFS]
    if group == "v2":
        return ([(f"v2_dagger", f"checkpoints/adwa_v2_dagger_{d}.pt", d) for d in DIFFS]
                + [(f"v2_ilft", f"checkpoints/adwa_v2_{d}.pt", d) for d in DIFFS])
    prefix = f"checkpoints/adwa_v3_s{seed}"
    return ([("v3_dagger", f"{prefix}_daggerbest_{d}.pt", d) for d in DIFFS]
            + [("v3_ilft", f"{prefix}_ftbest_{d}.pt", d) for d in DIFFS])


def run_teacher(env, n):
    rows = []
    for _ in range(n):
        env.reset(split=env._eval_split)
        spawn = dict(env._spawn_info)
        done = False
        info = {"reached": False, "steps": 0}
        while not done:
            _, _, done, info = env.step(env.expert_action())
        success = int(info["reached"])
        path_m = float(info.get("path_m", int(info["steps"]) * env.config.step_size_m))
        rows.append({
            "building": env.building_name, "geo_m": float(spawn["geo_m"]),
            "walls": int(spawn.get("walls", 0)), "los_blocked": int(bool(spawn["los_blocked"])),
            "success": success,
            "spl": spl_score(success, float(spawn["geo_m"]), path_m),
            "ep_steps": int(info["steps"]),
            "remaining_geo_m": float(info.get("remaining_geo_m", 0.0)),
        })
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", choices=("teacher", "v2", "v3"), required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n", type=int, default=32)
    parser.add_argument("--splits", nargs="+", default=list(SPLITS),
                        help="Subset of train/val_seen/val_unseen/test.")
    parser.add_argument("--out-name", default="",
                        help="CSV name under outputs/v3_protocol/eval/. Empty = default.")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUT.mkdir(parents=True, exist_ok=True)
    tag = args.group if args.group != "v3" else f"v3_s{args.seed}"
    out_path = OUT / (args.out_name or f"episodes_{tag}.csv")
    handle = out_path.open("w", newline="", buffering=1)
    writer = csv.DictWriter(handle, fieldnames=FIELDS)
    writer.writeheader()

    env = None
    for method, ckpt, diff in jobs_for(args.group, args.seed):
        if ckpt is not None and not Path(ckpt).exists():
            print(f"skip missing {ckpt}", flush=True)
            continue
        policy = load_policy(ckpt, device) if ckpt else None
        cfg = stage_config(EnvConfig(), next(s for s in STAGES if s.difficulty == diff))
        if env is None:
            env = ADWANavigationEnv(cfg, seed=0)
        else:
            env.apply_curriculum(cfg)
        for split in args.splits:
            env.rng = np.random.default_rng(cell_seed(diff, split))
            if policy is None:
                env._eval_split = split
                rows = run_teacher(env, args.n)
            else:
                rows = []
                for ep in evaluate_detailed(policy, env, device, args.n, split)["episodes"]:
                    rows.append({k: ep[k] for k in ("building", "geo_m", "walls", "los_blocked",
                                                     "success", "spl", "ep_steps",
                                                     "remaining_geo_m")})
            for i, row in enumerate(rows):
                writer.writerow({"group": tag, "seed": args.seed, "method": method,
                                 "difficulty": diff, "split": split, "episode": i, **row})
            succ = sum(int(r["success"]) for r in rows) / len(rows)
            spl = sum(float(r["spl"]) for r in rows) / len(rows)
            print(f"{tag} {method:10s} {diff:6s} {split:10s} success={succ:.1%} SPL={spl:.2f}",
                  flush=True)
    handle.close()
    print("wrote", out_path, flush=True)


if __name__ == "__main__":
    main()
