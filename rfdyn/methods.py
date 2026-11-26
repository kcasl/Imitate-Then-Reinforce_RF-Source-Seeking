"""Experiment arms. Training entry (scripts/03_train/train.py), the orchestrator
(scripts/run_all.py) and the report all read this registry.

kind
  'il'     BC on demos (optionally from a dynamics pretrain)
  'dagger' DAgger rounds starting from another arm's best_val.pt
  'ppo'    PPO from scratch (init=None) or fine-tuning another arm's best_val.pt
Run directory: results_v6/runs/<name>_s<seed>/
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Method:
    name: str
    label: str
    kind: str
    group: str                       # core | ablation | v6.1
    dyn_mode: str = "none"
    pretrain: str | None = None      # 'actcond' | 'agnostic'
    init: str | None = None          # arm whose best_val.pt initialises this one
    hp: dict = field(default_factory=dict)


PPO_SCRATCH = dict(iters=2000, workers=14, lr_actor=3e-4, ent_coef=0.03, kl_coef=0.0, critic_warmup=0)
PPO_FT = dict(iters=200, workers=14, lr_actor=1e-4, ent_coef=0.003, kl_coef=0.05, critic_warmup=10)
PPO_FT_LONG = dict(PPO_FT, iters=600)
DAGGER = dict(rounds=4, n_per_diff=200, betas=(0.5, 0.25, 0.1, 0.0), steps_per_round=1500, workers=12,
              lr_scale=0.5)

_ALL = [
    # ---- v6 core comparison (plan §5)
    Method("B0", "B0 Raw RL", "ppo", "core", hp=PPO_SCRATCH),
    Method("B1", "B1 IL (BC)", "il", "core"),
    Method("B2", "B2 IL+RL FT", "ppo", "core", init="B1", hp=PPO_FT),
    Method("P1", "P1 Dyn+IL (proposed, Var. A)", "il", "core", dyn_mode="response", pretrain="actcond"),
    # ---- mechanism ablations
    Method("P1-agnostic", "A2 agnostic-dyn+IL", "il", "ablation", dyn_mode="response", pretrain="agnostic"),
    Method("P1-cand", "P1-B Dyn+IL (Var. B, candidate)", "il", "ablation", dyn_mode="candidate", pretrain="actcond"),
    Method("P2", "P2 Dyn+IL+RL FT", "ppo", "ablation", init="P1", hp=PPO_FT),
    # ---- v6.1: covariate-shift fixes (DAgger on train envs) + longer FT, applied to both families
    Method("B3", "B3 IL+DAgger", "dagger", "v6.1", init="B1", hp=DAGGER),
    Method("B4", "B4 IL+DAgger+RL FT", "ppo", "v6.1", init="B3", hp=PPO_FT_LONG),
    Method("P3", "P3 Dyn(B)+IL+DAgger", "dagger", "v6.1", dyn_mode="candidate", pretrain="actcond",
           init="P1-cand", hp=DAGGER),
    Method("P4", "P4 Dyn(B)+IL+DAgger+RL FT", "ppo", "v6.1", dyn_mode="candidate", init="P3", hp=PPO_FT_LONG),
    # ---- v6.2: budget-matched control — BC init with the same 600-iter RL as B4 (separates
    #      the DAgger-init effect from the 3x RL budget in the B2 vs B4 comparison)
    Method("B2L", "B2L IL+RL FT (600)", "ppo", "v6.2", init="B1", hp=PPO_FT_LONG),
]
METHODS: dict[str, Method] = {m.name: m for m in _ALL}


def get(name: str) -> Method:
    return METHODS[name]


def run_name(method: str, seed: int, suffix: str = "") -> str:
    return f"{method}{suffix}_s{seed}"
