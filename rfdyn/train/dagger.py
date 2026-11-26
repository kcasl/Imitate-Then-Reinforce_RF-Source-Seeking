"""DAgger on TRAIN environments (plan B3/P3): learner-visited states, teacher labels.

Each round: roll out the current policy on fresh train spawns (difficulty-balanced),
executing the teacher's action w.p. beta, label every visited state with the
teacher, append to one aggregate set (demos + all rounds; provenance kept in
episode meta), then fine-tune. No test/val labels are ever collected; VAL is
used only for checkpoint selection, exactly as in plain IL.
"""
from __future__ import annotations

import numpy as np

from rfdyn import config as C
from rfdyn.data.episodes import Episode, EpisodeSet
from rfdyn.eval.rollout import drive


def collect_round(policy, vec, device, n_per_diff: int, beta: float, rng) -> tuple[list[Episode], dict]:
    jobs = [(None, "train", d) for d in C.DIFFICULTIES for _ in range(n_per_diff)]
    res = drive(policy, vec, jobs, device, beta=beta, rng=rng, record=True)
    eps = [r["episode"] for r in res]
    stats = {"episodes": len(eps), "rows": int(sum(len(e.obs) for e in eps)), "beta": beta}
    for d in C.DIFFICULTIES:
        sub = [e for e in eps if e.meta["difficulty"] == d]
        stats[f"sr_{d}"] = float(np.mean([e.meta["success"] for e in sub])) if sub else None
    return eps, stats


def run_dagger(trainer, demos: list[Episode], *, rounds: int, n_per_diff: int, betas,
               steps_per_round: int, lr_scale: float, val_demo=None, seed: int = 0) -> list[dict]:
    rng = np.random.default_rng(seed + 991)
    log = trainer.log
    trainer.validate(tag="init ")
    pool = list(demos)
    history = []
    for r in range(rounds):
        beta = betas[min(r, len(betas) - 1)]
        for e in demos if r == 0 else []:
            e.meta.setdefault("round", -1)
        new, stats = collect_round(trainer.policy, trainer.vec, trainer.device, n_per_diff, beta, rng)
        for e in new:
            e.meta["round"] = r
        pool += new
        stats.update(round=r, pool_episodes=len(pool), pool_rows=int(sum(len(e.obs) for e in pool)))
        log(f"DAgger round {r}: collected {stats}")
        log.event(kind="dagger_collect", **stats)
        history.append(stats)
        data = EpisodeSet(pool, trainer.device)
        trainer.fit(data, steps_per_round, val_demo=val_demo, lr_scale=lr_scale, tag=f"dagger{r} ")
        del data
    return history
