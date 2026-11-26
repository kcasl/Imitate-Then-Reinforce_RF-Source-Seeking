"""Final v2 report: teacher / DAgger-only / IL+FT × difficulty × seen/unseen.

Targeted cells only (n=16). Incremental CSV so a long run is not lost.
"""
from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


import numpy as np
import torch

from adwa_env import ADWANavigationEnv, EnvConfig
from train_adwa_curriculum import evaluate_detailed, spl_score, stage_config, STAGES
from train_adwa_ppo import RecurrentActorCritic

N = 16
SPLITS = ("train", "val_seen", "val_unseen", "test")
OUT = Path("outputs/v2_protocol")
CSV = OUT / "master_eval.csv"

# (tag, ckpt or None for teacher, difficulties)
JOBS = (
    ("teacher", None, ("easy", "modest", "hard")),
    ("dagger_easy", "checkpoints/adwa_v2_dagger_easy.pt", ("easy", "modest", "hard")),
    ("dagger_modest", "checkpoints/adwa_v2_dagger_modest.pt", ("modest",)),
    ("dagger_hard", "checkpoints/adwa_v2_dagger_hard.pt", ("hard",)),
    ("ilft_easy", "checkpoints/adwa_v2_easy.pt", ("easy",)),
    ("ilft_modest", "checkpoints/adwa_v2_modest.pt", ("modest",)),
    ("ilft_hard", "checkpoints/adwa_v2_hard.pt", ("hard",)),
)


def load_policy(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    policy = RecurrentActorCritic(ck["observation_size"],
                                  memory_size=int(ck.get("memory_size", 16)))
    policy.load_state_dict(ck["model"])
    policy.to(device).eval()
    return policy, ck


def eval_teacher(env, n=N):
    out = {}
    for split in SPLITS:
        ok = 0
        geos, spls, walls = [], [], []
        for _ in range(n):
            env.reset(split=split)
            spawn = dict(env._spawn_info)
            geo = float(spawn["geo_m"])
            done = False
            info = {"reached": False, "steps": 0}
            while not done:
                _, _, done, info = env.step(env.expert_action())
            success = int(info["reached"])
            ok += success
            path_m = float(info.get("path_m", int(info["steps"]) * float(env.config.step_size_m)))
            spls.append(spl_score(success, geo, path_m))
            geos.append(geo)
            walls.append(int(spawn.get("walls", 0)))
        out[split] = {
            "success": ok / n,
            "spl": float(np.mean(spls)),
            "return": float("nan"),
            "geo_mean": float(np.mean(geos)),
            "walls_mean": float(np.mean(walls)),
        }
    return out


def write_csv(rows):
    lines = ["method,difficulty,split,success,spl,geo_m,walls"]
    for r in rows:
        lines.append(
            f"{r[0]},{r[1]},{r[2]},{r[3]:.4f},{r[4]:.4f},{r[5]:.3f},{r[6]:.2f}"
        )
    CSV.write_text("\n".join(lines) + "\n")


def write_md(rows):
    md = [
        "# ADWA v2 results (n=16 / cell)",
        "",
        "Splits: **train** 8 maps (seen) · **val_seen** Sands1+Sisters1 (overlap) · "
        "**val_unseen** Sands2+Scioto1 · **test** 7 maps (never in train/selection).",
        "",
        "Difficulty is disjoint: easy = LOS, 0 walls, 2.5–5.0 m; "
        "modest = NLOS, ≥1 wall, 5.0–8.0 m; hard = NLOS, ≥1 wall, 8.0–14.0 m, extra ≥ 2.5 m.",
        "",
        "Headline: **DAgger-only unseen success is low** on modest/hard "
        "(val_unseen + test). Teacher (map BFS) is the privileged ceiling.",
        "",
    ]
    methods = []
    for r in rows:
        if r[0] not in methods:
            methods.append(r[0])
    for method in methods:
        md.append(f"## {method}")
        md.append("| diff | metric | train | val_seen | val_unseen | test |")
        md.append("|---|---|---|---|---|---|")
        for d in ("easy", "modest", "hard"):
            cells = {s: next((r for r in rows if r[0] == method and r[1] == d and r[2] == s), None)
                     for s in SPLITS}
            if not any(cells.values()):
                continue
            succ = " | ".join(f"{cells[s][3]:.1%}" if cells[s] else "—" for s in SPLITS)
            spl = " | ".join(f"{cells[s][4]:.2f}" if cells[s] else "—" for s in SPLITS)
            md.append(f"| {d} | Success | {succ} |")
            md.append(f"| {d} | SPL | {spl} |")
        md.append("")
    (OUT / "RESULTS.md").write_text("\n".join(md) + "\n")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    env = None
    policy_cache = {}

    for tag, ckpt, diffs in JOBS:
        policy = None
        if ckpt is not None:
            if not Path(ckpt).exists():
                print(f"skip missing {ckpt}", flush=True)
                continue
            if ckpt not in policy_cache:
                policy_cache[ckpt] = load_policy(ckpt, device)[0]
            policy = policy_cache[ckpt]
        for d in diffs:
            cfg = stage_config(EnvConfig(), next(s for s in STAGES if s.difficulty == d))
            if env is None:
                env = ADWANavigationEnv(cfg, seed=21)
            else:
                env.apply_curriculum(cfg)
            print(f"=== {tag} / {d} ===", flush=True)
            if policy is None:
                block = eval_teacher(env)
            else:
                block = {}
                for split in SPLITS:
                    block[split] = evaluate_detailed(policy, env, device, N, split)
                    block[split]["walls_mean"] = float(np.mean([
                        float(ep["walls"]) for ep in block[split]["episodes"]
                    ]))
            for s in SPLITS:
                b = block[s]
                row = (tag, d, s, b["success"], float(b["spl"]),
                       float(b["geo_mean"]), float(b.get("walls_mean", 0.0)))
                rows.append(row)
                print(f"  {s:11s} success={b['success']:.1%} SPL={b['spl']:.2f} "
                      f"geo={b['geo_mean']:.1f}m walls={b.get('walls_mean', 0):.1f}",
                      flush=True)
            write_csv(rows)
            write_md(rows)

    print("wrote", CSV, "and", OUT / "RESULTS.md", flush=True)


if __name__ == "__main__":
    main()
