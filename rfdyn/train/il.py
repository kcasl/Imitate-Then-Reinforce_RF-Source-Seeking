"""Stage 3: imitation learning on teacher labels (train envs only).

Loss per padded episode batch:
  STOP  weighted BCE (pos x STOP_POS_WEIGHT); frames in STOP_IGNORE_BAND excluded
  move  5-way CE on non-STOP frames
  prog  smooth-L1 on log(1 + geodesic)   (aux, train-time label)
  dyn   (dynamics methods) 1-step latent prediction + VICReg, EMA target
Rows with act == -1 (final state of a non-STOP episode) carry no executed action
and are excluded from STOP/move losses.
"""
from __future__ import annotations

import json

import numpy as np
import torch
from torch.nn import functional as F

from rfdyn import config as C
from rfdyn.data.episodes import EpisodeSet
from rfdyn.eval.metrics import format_summary
from rfdyn.eval.protocol import evaluate_val, val_score
from rfdyn.models import Policy, save_policy, split_obs
from rfdyn.train.dynamics import W_COV, W_PRED, W_VAR, ema_update, vicreg_terms


def il_loss(policy: Policy, data: EpisodeSet, ep_idx, *, target_encoder=None,
            w_prog: float = 0.5, w_dyn: float = 1.0, stop_pos_weight: float = C.STOP_POS_WEIGHT):
    idx, mask = data.padded(ep_idx)
    obs = data.obs[idx]
    out, _ = policy.forward_seq(obs)
    teacher, act, geo = data.teacher[idx], data.act[idx], data.geo[idx]
    valid = mask & (act != -1)                       # final row of a non-STOP episode: unused
    is_stop = teacher == C.STOP
    band = (geo > C.STOP_IGNORE_BAND[0]) & (geo <= C.STOP_IGNORE_BAND[1]) & ~is_stop
    sm = (valid & ~band).float()
    w = torch.where(is_stop, torch.full_like(sm, stop_pos_weight), torch.ones_like(sm)) * sm
    stop = (F.binary_cross_entropy_with_logits(out["stop"], is_stop.float(), reduction="none") * w).sum() / w.sum().clamp_min(1)
    mm = valid & ~is_stop
    ce = F.cross_entropy(out["move"][mm], (teacher[mm] - 1).clamp_min(0))
    prog = F.smooth_l1_loss(out["prog"][mask], torch.log1p(geo[mask]))
    total = stop + ce + w_prog * prog
    parts = {"stop": float(stop.detach()), "move": float(ce.detach()), "prog": float(prog.detach())}
    with torch.no_grad():
        parts["move_acc"] = float((out["move"][mm].argmax(-1) + 1 == teacher[mm]).float().mean())
        pos = valid & is_stop
        neg = valid & ~is_stop & ~band
        ps = out["stop"] > 0
        parts["stop_recall"] = float(ps[pos].float().mean()) if pos.any() else 0.0
        parts["stop_fp"] = float(ps[neg].float().mean()) if neg.any() else 0.0
    if policy.dynamics is not None and target_encoder is not None and w_dyn > 0:
        # aux dynamics loss on in-batch transitions (keeps the pretrained geometry)
        trans = (valid[:, :-1] & (act[:, :-1] >= 1) & mask[:, 1:])
        if trans.any():
            z = out["z"][:, :-1][trans]
            _, _, pn = split_obs(obs[:, 1:][trans])
            zh = policy.dynamics(z, act[:, :-1][trans], pn[:, C.N_ACTIONS:C.N_ACTIONS + 2])
            with torch.no_grad():
                tgt = target_encoder(obs[:, 1:][trans])
            var, cov = vicreg_terms(z)
            dl = W_PRED * F.mse_loss(zh, tgt) + W_VAR * var + W_COV * cov
            total = total + w_dyn * dl / W_PRED
            parts["dyn"] = float(dl.detach())
    return total, parts


@torch.no_grad()
def il_eval_loss(policy, data: EpisodeSet, batch: int = 64) -> dict:
    policy.eval()
    agg = {}
    n = 0
    for s in range(0, len(data), batch):
        _, parts = il_loss(policy, data, np.arange(s, min(s + batch, len(data))))
        for k, v in parts.items():
            agg[k] = agg.get(k, 0.0) + v
        n += 1
    policy.train()
    return {k: v / n for k, v in agg.items()}


class ILTrainer:
    """Optimizer + EMA target + VAL-selected checkpointing, reusable across DAgger rounds.

    Checkpoints: run_dir/last.pt and run_dir/best_val.pt (VAL macro-SR, tie SPL).
    The EMA target encoder (dynamics methods) is stored inside the checkpoint.
    """

    def __init__(self, policy: Policy, run_dir, log, vec, device, *, target=None,
                 pretrained_params=(), lr: float = 3e-4, lr_pretrained: float = 1e-4,
                 batch: int = 32, eval_every: int = 500, seed: int = 0):
        self.policy, self.target, self.run_dir, self.log = policy, target, run_dir, log
        self.vec, self.device = vec, device
        self.batch, self.eval_every = batch, eval_every
        self.rng = np.random.default_rng(seed)
        pre = {id(p) for p in pretrained_params}
        groups = [{"params": [p for p in policy.parameters() if id(p) not in pre], "lr": lr}]
        if pre:
            groups.append({"params": list(pretrained_params), "lr": lr_pretrained})
        self.opt = torch.optim.AdamW(groups, weight_decay=1e-4)
        self.base_lrs = [g["lr"] for g in groups]
        self.step = 0
        self.best = None

    def _ckpt_extra(self, **kw) -> dict:
        kw["step"] = self.step
        if self.target is not None:
            kw["target"] = self.target.state_dict()
        return kw

    def fit(self, data: EpisodeSet, steps: int, *, val_demo: EpisodeSet | None = None,
            cosine: bool = True, lr_scale: float = 1.0, tag: str = "") -> None:
        for k in range(1, steps + 1):
            f = lr_scale * (0.5 * (1 + np.cos(np.pi * (k - 1) / steps)) if cosine else 1.0)
            for g, base in zip(self.opt.param_groups, self.base_lrs):
                g["lr"] = base * f
            ep_idx = self.rng.choice(len(data), min(self.batch, len(data)), replace=False)
            loss, parts = il_loss(self.policy, data, ep_idx, target_encoder=self.target)
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
            self.opt.step()
            if self.target is not None:
                ema_update(self.target, self.policy.encoder)
            self.step += 1
            if self.step % 100 == 0:
                self.log.event(kind="train", step=self.step, tag=tag, loss=float(loss),
                               grad_norm=float(gn), **parts)
            if k % self.eval_every == 0 or k == steps:
                self.validate(parts, val_demo, tag)

    def validate(self, parts: dict | None = None, val_demo: EpisodeSet | None = None, tag: str = ""):
        agg = evaluate_val(self.policy, self.vec, self.device)
        vl = il_eval_loss(self.policy, val_demo) if val_demo is not None else {}
        if parts:
            self.log(f"{tag}step {self.step} {json.dumps({k: round(v, 3) for k, v in parts.items()})}")
        if vl:
            self.log(f"  val-demo {json.dumps({k: round(v, 3) for k, v in vl.items()})}")
        self.log(f"  VAL {format_summary(agg)}")
        self.log.event(kind="val", step=self.step, tag=tag, macro_sr=agg["macro_sr"],
                       macro_spl=agg["macro_spl"], val_demo=vl)
        save_policy(self.run_dir / "last.pt", self.policy, self._ckpt_extra())
        score = val_score(agg)
        if self.best is None or score > self.best:
            self.best = score
            save_policy(self.run_dir / "best_val.pt", self.policy,
                        self._ckpt_extra(val=agg["macro_sr"], tag=tag))
            self.log(f"  new best_val {score} @ {self.step}")
        return agg
