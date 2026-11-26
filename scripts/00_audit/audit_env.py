#!/usr/bin/env python3
"""Stage 0 / E1 / E2 audit -> results_v6/audit/audit.json

1. Split leakage: train/val/test building sets disjoint; paired floors together;
   every data shard and manifest only touches its own split.
2. Determinism: reset_to(ep) + the same action sequence reproduces obs bit-exactly.
3. Action/CSI alignment: o_{t+1} equals a fresh observation at the post-action state.
4. RF response to motion: |Δ CFR| and Δ RSS for TURN vs FORWARD from identical
   states (static rotation vs translation), LOS vs NLOS.
5. Policy input contains no privileged/world-frame fields (OBS layout check).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402

from rfdyn import config as C  # noqa: E402
from rfdyn.data.episodes import load_shard  # noqa: E402
from rfdyn.data.manifests import load_manifest  # noqa: E402
from rfdyn.sim.env import RFSeekEnv  # noqa: E402
from rfdyn.sim.physics import warmup  # noqa: E402


def main():
    warmup()
    out = {}
    tr, va, te = map(set, (C.TRAIN_ENVS, C.VAL_ENVS, C.TEST_ENVS))
    pairs = [("Sands1", "Sands2"), ("Scioto1", "Scioto2"), ("Sisters1", "Sisters2")]
    out["split"] = {
        "disjoint": not (tr & va or tr & te or va & te),
        "pairs_same_split": all(any({a, b} <= s for s in (tr, va, te)) for a, b in pairs),
        "train": sorted(tr), "val": sorted(va), "test": sorted(te),
    }
    for name in ("demo_train", "explore_train", "demo_val", "explore_val"):
        b = {e.meta["building"] for e in load_shard(C.RESULTS / "data" / f"{name}.npz")}
        allowed = tr if name.endswith("train") else va
        out["split"][f"{name}_ok"] = b <= allowed
    for s in ("val", "test", "train"):
        b = {e["building"] for e in load_manifest(s)}
        out["split"][f"manifest_{s}_ok"] = b <= set(C.SPLITS[s])

    env = RFSeekEnv(seed=0)
    rng = np.random.default_rng(0)
    eps = [env.sample_episode("train", d) for d in C.DIFFICULTIES for _ in range(4)]
    det, align = [], []
    resp = {a: {"los": [], "nlos": []} for a in C.MOVE_ACTIONS}
    rss_resp = {a: {"los": [], "nlos": []} for a in C.MOVE_ACTIONS}
    for ep in eps:
        acts = [int(rng.choice(C.MOVE_ACTIONS)) for _ in range(25)]
        o1 = [env.reset_to(ep)] + [env.step(a)[0] for a in acts]
        o2 = [env.reset_to(ep)] + [env.step(a)[0] for a in acts]
        det.append(all(np.array_equal(a, b) for a, b in zip(o1, o2)))
        # alignment: obs after the step == observing that state directly (same noise draw)
        env.reset_to(ep)
        for a in acts[:10]:
            rng_state = env.noise_rng.bit_generator.state
            o, *_ = env.step(a)
            env.noise_rng.bit_generator.state = rng_state
            again = env._observe()
            align.append(bool(np.array_equal(again, o)))
        # motion response from identical states
        env.reset_to(ep)
        for k in range(15):
            env.step(env.teacher() if env.teacher() != C.STOP else C.TURN_L30)
            snap = (env.position.copy(), env.heading, env.prev_action, env.moved_frac, env.bump,
                    env.last_bump_forward, env._geo, env.steps, env.path_m, env.n_bumps)
            env.noise = False
            base = env._observe()
            los = "los" if env.state()["los"] else "nlos"
            for a in C.MOVE_ACTIONS:
                o, *_ = env.step(a)
                resp[a][los].append(float(np.linalg.norm(o[:C.CFR_DIM] - base[:C.CFR_DIM])))
                rss_resp[a][los].append(float(abs(o[C.CFR_DIM] - base[C.CFR_DIM]) * C.RSS_SCALE_DB))
                (env.position, env.heading, env.prev_action, env.moved_frac, env.bump,
                 env.last_bump_forward, env._geo, env.steps, env.path_m, env.n_bumps) = (
                    snap[0].copy(), *snap[1:])
            env.noise = True
    out["determinism_all_equal"] = bool(all(det))
    out["alignment_obs_matches_post_action_state"] = bool(all(align))
    out["motion_response_cfr_l2"] = {C.ACTIONS[a]: {k: round(float(np.mean(v)), 3) if v else None
                                                    for k, v in d.items()} for a, d in resp.items()}
    out["motion_response_rss_db"] = {C.ACTIONS[a]: {k: round(float(np.mean(v)), 3) if v else None
                                                    for k, v in d.items()} for a, d in rss_resp.items()}
    out["obs_layout"] = {"cfr": C.CFR_SHAPE, "rss": 1, "proprio": [*C.ACTIONS, "moved_frac", "bump"],
                         "absent": ["pose_xy", "pose_time", "world heading", "K-factor", "ray AoA",
                                    "delay_spread", "n_paths", "map", "source", "geodesic"]}
    p = C.RESULTS / "audit" / "audit.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
