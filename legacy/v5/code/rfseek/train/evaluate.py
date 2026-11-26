from __future__ import annotations

import numpy as np
import torch

from adwa_env import ADWANavigationEnv
from rfseek.spec import STEP_M

EVAL_SPLITS = ("train", "val", "test")


def spl_score(success: int, geo_m: float, path_m: float, radius_m: float | None = None) -> float:
    """Anderson et al. 2018 SPL: S * ℓ / max(p, ℓ).

    ℓ = geodesic start→source (not the 1 m disc). p = realised travel in metres
    (TURN contributes 0). ``radius_m`` is ignored; kept so old callers don't break.
    """
    del radius_m
    if not success:
        return 0.0
    shortest = max(float(geo_m), 1e-6)
    return shortest / max(float(path_m), shortest)


def evaluate_detailed(policy, env: ADWANavigationEnv, device, episodes: int, split: str) -> dict:
    policy.eval()
    rows = []
    successes, reward_sum = 0, 0.0
    for _ in range(episodes):
        observation = env.reset(split=split)
        spawn = dict(getattr(env, "_spawn_info", {}))
        hidden = policy.blank_memory(device)
        episode_start = True
        done = False
        ret = 0.0
        collisions = 0
        info = {"reached": False, "stop": False, "steps": 0, "building": env.building_name}
        while not done:
            direction, hidden = policy.greedy_direction(
                torch.as_tensor(observation, device=device), hidden, episode_start)
            observation, reward, done, info = env.step(direction)
            ret += float(reward)
            collisions += int(bool(info.get("collision")))
            episode_start = False
        success = int(info.get("reached", False))
        successes += success
        reward_sum += ret
        geo_m = float(spawn.get("geo_m", 0.0))
        ep_steps = int(info.get("steps", 0))
        path_m = float(info.get("path_m", ep_steps * float(env.config.step_size_m or STEP_M)))
        spl = spl_score(success, geo_m, path_m)
        rows.append({
            "split": split,
            "difficulty": env.config.difficulty,
            "building": info.get("building", env.building_name),
            "geo_m": f"{geo_m:.4f}",
            "euc_m": f"{float(spawn.get('euc_m', 0.0)):.4f}",
            "detour_ratio": f"{float(spawn.get('detour_ratio', 0.0)):.4f}",
            "extra_m": f"{float(spawn.get('extra_m', 0.0)):.4f}",
            "los_blocked": int(bool(spawn.get("los_blocked"))),
            "walls": int(spawn.get("walls", 0)),
            "success": success,
            "stop": int(bool(info.get("stop"))),
            "return": f"{ret:.4f}",
            "ep_steps": ep_steps,
            "path_m": f"{path_m:.4f}",
            "collisions": collisions,
            "remaining_geo_m": f"{float(info.get('remaining_geo_m', 0.0)):.4f}",
            "spl": f"{spl:.4f}",
        })
    policy.train()
    geos = [float(row["geo_m"]) for row in rows]
    return {
        "success": successes / max(episodes, 1),
        "return": reward_sum / max(episodes, 1),
        "geo_mean": float(np.mean(geos)) if geos else 0.0,
        "los_frac": float(np.mean([float(row["los_blocked"]) for row in rows])) if rows else 0.0,
        "spl": float(np.mean([float(row["spl"]) for row in rows])) if rows else 0.0,
        "episodes": rows,
    }


def format_eval_block(by_split: dict, difficulty: str) -> str:
    lines = [f" difficulty={difficulty}"]
    for split in EVAL_SPLITS:
        result = by_split[split]
        buildings = ",".join(sorted({row["building"] for row in result["episodes"]}))
        lines.append(
            f"  {split:5s} success={result['success']:.1%} ret={result['return']:6.2f} "
            f"geo={result['geo_mean']:.1f}m LOS={result['los_frac']:.0%} "
            f"spl={result['spl']:.2f} maps={buildings}"
        )
    return "\n".join(lines)
