#!/usr/bin/env python3
"""Train one arm of rfdyn.methods for one seed, then run the locked evaluation.

  train.py --method P1 --seed 7          # IL (from dynamics pretrain)
  train.py --method B2 --seed 7          # PPO fine-tune of B1_s7/best_val.pt
  train.py --method P3 --seed 7          # DAgger from P1-cand_s7/best_val.pt
Expert labels: TRAIN envs only. Checkpoint + τ_stop: VAL only. Test: once, at the end.
Output: results_v6/runs/<method>[_rfonly]<tag>_s<seed>/
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch  # noqa: E402

from rfdyn import config as C  # noqa: E402
from rfdyn import methods  # noqa: E402
from rfdyn.data.episodes import EpisodeSet, load_shards  # noqa: E402
from rfdyn.eval.protocol import finalize  # noqa: E402
from rfdyn.models import Policy, RFEncoder, load_policy, n_params  # noqa: E402
from rfdyn.runlog import RunLog, device  # noqa: E402
from rfdyn.sim.workers import VecEnv, default_workers  # noqa: E402
from rfdyn.train.dagger import run_dagger  # noqa: E402
from rfdyn.train.il import ILTrainer  # noqa: E402
from rfdyn.train.ppo import train_ppo  # noqa: E402

RUNS = C.RESULTS / "runs"


def init_ckpt(m: methods.Method, seed: int) -> Path:
    return RUNS / methods.run_name(m.init, seed) / "best_val.pt"


def build_il_policy(m, seed, phi, dev, log):
    """Fresh policy; dynamics arms load encoder + g_ω (+ EMA target) from the pretrain run."""
    policy = Policy(phi=phi, dyn_mode=m.dyn_mode, conditioned=m.pretrain != "agnostic").to(dev)
    if not m.pretrain:
        return policy, None, []
    pdir = RUNS / f"pretrain_{m.pretrain}_{phi}_s{seed}"
    ck = torch.load(pdir / "dynamics.pt", map_location=dev)
    policy.encoder.load_state_dict(ck["encoder"])
    policy.dynamics.load_state_dict(ck["dynamics"])
    target = RFEncoder(phi).to(dev).requires_grad_(False)
    target.load_state_dict(ck["target"])
    log(f"loaded pretrain {pdir.name}")
    return policy, target, list(policy.encoder.parameters()) + list(policy.dynamics.parameters())


def load_init(m, seed, dev, log):
    """Policy (+ EMA target for dynamics arms) from the init arm's best_val.pt."""
    src = init_ckpt(m, seed)
    policy, ck = load_policy(src, dev)
    target = None
    if policy.dynamics is not None:
        target = RFEncoder(policy.cfg["phi"]).to(dev).requires_grad_(False)
        target.load_state_dict(ck["target"] if "target" in ck else policy.encoder.state_dict())
    log(f"init from {src} (step {ck.get('step')}, val {ck.get('val')})")
    return policy, target


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=sorted(methods.METHODS))
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--phi", default="cfr", help="CSI representation (IL arms)")
    ap.add_argument("--steps", type=int, default=6000, help="IL gradient steps")
    ap.add_argument("--iters", type=int, default=None, help="override PPO iterations")
    ap.add_argument("--reward", default="oracle", choices=("oracle", "rf_only"))
    ap.add_argument("--tag", default="")
    ap.add_argument("--hp", nargs="*", default=[], help="override method hp, e.g. rounds=2 iters=50")
    args = ap.parse_args()
    m = methods.get(args.method)
    suffix = (f"_{args.phi}" if args.phi != "cfr" else "") + ("_rfonly" if args.reward == "rf_only" else "") + args.tag
    run = RUNS / methods.run_name(m.name, args.seed, suffix)
    log = RunLog(run)
    torch.manual_seed(args.seed)
    dev = device()
    hp = dict(m.hp)
    for kv in args.hp:
        k, v = kv.split("=", 1)
        hp[k] = json.loads(v) if v[:1] in "[{0123456789-" or v in ("true", "false") else v
    workers = args.workers or hp.pop("workers", None) or default_workers()
    hp.pop("workers", None)
    prov = {"method": m.name, "label": m.label, "kind": m.kind, "seed": args.seed, "init": m.init,
            "pretrain": m.pretrain, "dyn_mode": m.dyn_mode, "workers": workers, "hp": hp,
            "label_envs": list(C.TRAIN_ENVS), "reward": args.reward}

    vec_seed = args.seed + (500 if m.kind == "ppo" else 0)
    with VecEnv(workers, seed=vec_seed, reward_mode=args.reward) as vec:
        if m.kind in ("il", "dagger"):
            demos = load_shards(["demo_train"], C.RESULTS / "data")
            val_demo = EpisodeSet(load_shards(["demo_val"], C.RESULTS / "data"), dev)
            if m.kind == "il":
                policy, target, pre = build_il_policy(m, args.seed, args.phi, dev, log)
                trainer = ILTrainer(policy, run, log, vec, dev, target=target, pretrained_params=pre,
                                    seed=args.seed)
                prov.update(params_total=n_params(policy), il_steps=args.steps,
                            demo_episodes=len(demos), demo_rows=int(sum(len(e.obs) for e in demos)),
                            params_dynamics=n_params(policy.dynamics) if policy.dynamics else 0)
                log.save_json("provenance.json", prov)
                trainer.fit(EpisodeSet(demos, dev), args.steps, val_demo=val_demo)
            else:
                policy, target = load_init(m, args.seed, dev, log)
                trainer = ILTrainer(policy, run, log, vec, dev, target=target, seed=args.seed)
                prov.update(params_total=n_params(policy), demo_episodes=len(demos))
                log.save_json("provenance.json", prov)
                hist = run_dagger(trainer, demos, val_demo=val_demo, seed=args.seed, **hp)
                prov["dagger_rounds"] = hist
                log.save_json("provenance.json", prov)
        else:
            if args.iters:
                hp["iters"] = args.iters
            target = None
            if m.init is None:
                actor, critic, anchor = Policy().to(dev), Policy().to(dev), None
            else:
                actor, target = load_init(m, args.seed, dev, log)
                anchor = copy.deepcopy(actor).requires_grad_(False).eval()
                critic = copy.deepcopy(actor)
                torch.nn.init.zeros_(critic.value_head.weight)
                torch.nn.init.zeros_(critic.value_head.bias)
            prov.update(params_actor=n_params(actor), params_critic=n_params(critic),
                        env_steps=hp["iters"] * 128 * workers,
                        trainable=("actor g_ω frozen" if hp.get("freeze_dyn") else
                                   "all actor + critic params (nothing frozen)"),
                        difficulty_sampling="uniform easy/modest/hard")
            log.save_json("provenance.json", prov)
            log(json.dumps(prov))
            train_ppo(actor, critic, vec, dev, run, log, anchor=anchor, seed=args.seed,
                      target=target, **hp)
        res = finalize(run, vec, dev, log)
    log("FINAL " + json.dumps(res))


if __name__ == "__main__":
    main()
