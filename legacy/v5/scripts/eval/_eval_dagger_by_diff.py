"""DAgger-only clone (easy IL ckpt) on easy / modest / hard × train/val/test."""

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from dataclasses import fields, replace
import numpy as np
import torch

from adwa_env import ADWANavigationEnv, DIFFICULTY_SPECS, EnvConfig
from rfseek.train.evaluate import spl_score
from train_adwa_ppo import RecurrentActorCritic

CKPT = "checkpoints/adwa_split_dagger_easy.pt"
N = 8
SPLITS = ("train", "val", "test")
DIFFS = ("easy", "modest", "hard")


def cfg_for(raw, difficulty):
    valid = {f.name for f in fields(EnvConfig)}
    cfg = EnvConfig(**{k: v for k, v in raw.items() if k in valid})
    spec = DIFFICULTY_SPECS[difficulty]
    return replace(
        cfg, difficulty=difficulty,
        min_start_source_distance_m=spec["min_m"],
        max_start_source_distance_m=spec["max_m"],
        require_detour=spec["require_detour"],
    )


def eval_split(policy, env, device, split, n):
    policy.eval()
    ok = 0
    spls, rets, geos, steps_l, coll_l = [], [], [], [], []
    for _ in range(n):
        obs = env.reset(split=split)
        spawn = dict(getattr(env, "_spawn_info", {}))
        hidden = policy.blank_memory(device)
        start = True
        done = False
        ret = 0.0
        coll = 0
        info = {"reached": False, "steps": 0}
        while not done:
            d, hidden = policy.greedy_direction(
                torch.as_tensor(obs, device=device), hidden, start)
            obs, r, done, info = env.step(d)
            ret += float(r)
            coll += int(bool(info.get("collision")))
            start = False
        hit = int(info.get("reached", False))
        ok += hit
        geo = float(spawn.get("geo_m", 0.0))
        path = float(info.get("path_m", int(info.get("steps", 0)) * float(env.config.step_size_m)))
        spl = spl_score(hit, geo, path)
        spls.append(spl); rets.append(ret); geos.append(geo)
        steps_l.append(int(info.get("steps", 0))); coll_l.append(coll)
    return {
        "succ": ok / n, "ok": ok, "n": n,
        "spl": float(np.mean(spls)), "ret": float(np.mean(rets)),
        "geo": float(np.mean(geos)), "steps": float(np.mean(steps_l)),
        "coll": float(np.mean(coll_l)),
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(CKPT, map_location=device, weights_only=False)
    policy = RecurrentActorCritic(ck["observation_size"],
                                  memory_size=int(ck.get("memory_size", 16)))
    policy.load_state_dict(ck["model"]); policy.to(device)
    print(f"ckpt={CKPT} phase={ck.get('phase')} val={ck.get('val_success')} n={N}")
    env = None
    print(f"{'diff':8s} {'split':6s} {'succ':>8s} {'spl':>7s} {'ret':>8s} {'geo':>6s} {'steps':>6s}")
    rows = []
    for d in DIFFS:
        if env is None:
            env = ADWANavigationEnv(cfg_for(ck.get("env_config", {}), d), seed=11)
        else:
            env.apply_curriculum(cfg_for(ck.get("env_config", {}), d))
        for split in SPLITS:
            r = eval_split(policy, env, device, split, N)
            rows.append((d, split, r))
            print(f"{d:8s} {split:6s} {r['succ']:7.1%} {r['spl']:7.3f} {r['ret']:8.2f} "
                  f"{r['geo']:6.1f} {r['steps']:6.1f}  {r['ok']}/{r['n']}")
    print("\nCSV")
    print("difficulty,split,success,spl,return,geo")
    for d, split, r in rows:
        print(f"{d},{split},{r['succ']:.4f},{r['spl']:.4f},{r['ret']:.4f},{r['geo']:.4f}")


if __name__ == "__main__":
    main()
