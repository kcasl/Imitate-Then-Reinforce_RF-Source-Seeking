"""Privileged DAgger teacher (map BFS + STOP@1m) on train / val / test."""

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from collections import defaultdict
from dataclasses import replace

import numpy as np

from adwa_env import ADWANavigationEnv, DIFFICULTY_SPECS, EnvConfig
from train_adwa_curriculum import stage_config, STAGES

N = 16
SPLITS = ("train", "val", "test")
SEED = 21


def run(env, split, n):
    ok = steps = 0
    geos = []
    by_building = defaultdict(lambda: [0, 0])
    fails = []
    for i in range(n):
        env.reset(split=split)
        spawn = dict(getattr(env, "_spawn_info", {}))
        done = False
        info = {"reached": False, "building": env.building_name, "steps": 0}
        while not done:
            _, _, done, info = env.step(env.expert_action())
        hit = int(info["reached"])
        ok += hit
        steps += int(info["steps"])
        geos.append(float(spawn.get("geo_m", 0.0)))
        b = info.get("building", env.building_name)
        by_building[b][0] += hit
        by_building[b][1] += 1
        if not hit:
            fails.append((b, spawn.get("geo_m"), info["steps"],
                          info.get("stop"), info.get("remaining_geo_m")))
    return {
        "success": ok / n,
        "n": n,
        "ok": ok,
        "mean_steps": steps / n,
        "geo": float(np.mean(geos)) if geos else 0.0,
        "buildings": {k: f"{v[0]}/{v[1]}" for k, v in sorted(by_building.items())},
        "fails": fails,
    }


def main():
    env = ADWANavigationEnv(stage_config(EnvConfig(), STAGES[0]), SEED)
    print("Teacher = privileged BFS + STOP inside 1 m (map used; not the RF clone)")
    print(f"episodes per cell = {N}  splits = {SPLITS}")
    print()
    rows = []
    for stage in STAGES:
        env.apply_curriculum(stage_config(EnvConfig(), stage))
        spec = DIFFICULTY_SPECS[stage.difficulty]
        print(f"=== {stage.name}  geo {spec['min_m']:.1f}–{spec['max_m']:.1f} m "
              f"LOS={spec['require_los_blocked']} extra≥{spec['min_extra_m']}m ===")
        for split in SPLITS:
            r = run(env, split, N)
            rows.append((stage.name, split, r))
            print(f"  {split:5s}  {r['ok']:2d}/{r['n']}  {r['success']:5.1%}  "
                  f"steps={r['mean_steps']:.1f}  geo={r['geo']:.1f}m  "
                  f"maps={r['buildings']}")
            if r["fails"]:
                print(f"         fails={r['fails'][:4]}{' ...' if len(r['fails'])>4 else ''}")
        print()
    print("TABLE  teacher success %")
    print(f"{'diff':8s} {'train':>8s} {'val':>8s} {'test':>8s}   unseen=(val+test)")
    by = {(d, s): r for d, s, r in rows}
    for d in ("easy", "modest", "hard"):
        tr, va, te = by[(d, "train")], by[(d, "val")], by[(d, "test")]
        unseen_ok = va["ok"] + te["ok"]
        unseen_n = va["n"] + te["n"]
        print(f"{d:8s} {tr['success']:7.1%} {va['success']:7.1%} {te['success']:7.1%}   "
              f"{unseen_ok}/{unseen_n} = {unseen_ok/unseen_n:.1%}")


if __name__ == "__main__":
    main()
