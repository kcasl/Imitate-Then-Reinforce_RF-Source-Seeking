"""E3: self-supervised action-conditioned CSI dynamics.

ẑ_{t+1} = g(z_t, a_t, m_t);  target z̄_{t+1} = EMA target encoder(o_{t+1}).
L = 10·[MSE_1 + 0.5·(MSE_2 + MSE_3)] + 10·VICReg-variance + 1·VICReg-covariance.
Metrics are reported relative to the copy baseline ||z_{t+1} − z_t||² so that
"pred/copy < 1" means the predictor beats assuming the channel does not change.
"""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from rfdyn import config as C
from rfdyn.data.episodes import EpisodeSet
from rfdyn.models import Dynamics, RFEncoder, split_obs


def vicreg_terms(z: torch.Tensor):
    z = z - z.mean(0)
    std = torch.sqrt(z.var(0) + 1e-4)
    var = F.relu(1.0 - std).mean()
    cov = (z.T @ z) / max(len(z) - 1, 1)
    off = cov - torch.diag(torch.diag(cov))
    return var, off.pow(2).sum() / z.shape[1]


W_PRED, W_VAR, W_COV = 10.0, 10.0, 1.0


def dynamics_loss(encoder, target_encoder, dyn, data: EpisodeSet, rows: torch.Tensor,
                  horizon: int = 3, w_multi: float = 0.5):
    """rows: transition start indices (B,). Rolls ẑ forward `horizon` steps."""
    o0 = data.obs[rows]
    z = encoder(o0)
    var, cov = vicreg_terms(z)
    zh, pred = z, 0.0
    for k in range(horizon):
        a = data.act[rows + k]
        _, _, prop_next = split_obs(data.obs[rows + k + 1])
        m = prop_next[:, C.N_ACTIONS:C.N_ACTIONS + 2]
        zh = dyn(zh, a, m)
        with torch.no_grad():
            tgt = target_encoder(data.obs[rows + k + 1])
        pred = pred + (1.0 if k == 0 else w_multi) * F.mse_loss(zh, tgt)
    total = W_PRED * pred + W_VAR * var + W_COV * cov
    return total, {"pred": float(pred.detach()), "var": float(var), "cov": float(cov)}


@torch.no_grad()
def ema_update(target, online, tau: float = 0.99):
    for pt, po in zip(target.parameters(), online.parameters()):
        pt.mul_(tau).add_(po.detach(), alpha=1 - tau)


@torch.no_grad()
def dynamics_metrics(encoder, dyn, data: EpisodeSet, max_rows: int = 40000, seed: int = 0) -> dict:
    """1-step error relative to the copy baseline (||z_{t+1}-z_t||²), sliced."""
    encoder.eval(); dyn.eval()
    rows_np = data.transition_starts(1)
    rng = np.random.default_rng(seed)
    if len(rows_np) > max_rows:
        rows_np = rng.choice(rows_np, max_rows, replace=False)
    rows = torch.as_tensor(rows_np, device=data.device)
    errs, copies, shuf, acts, los = [], [], [], [], []
    for chunk in torch.split(rows, 4096):
        z0 = encoder(data.obs[chunk]); z1 = encoder(data.obs[chunk + 1])
        _, _, pn = split_obs(data.obs[chunk + 1])
        m = pn[:, C.N_ACTIONS:C.N_ACTIONS + 2]
        a = data.act[chunk]
        errs.append((dyn(z0, a, m) - z1).pow(2).mean(1))
        copies.append((z0 - z1).pow(2).mean(1))
        a_s = a[torch.randperm(len(a), device=a.device)]
        m_s = m[torch.randperm(len(m), device=m.device)]
        shuf.append((dyn(z0, a_s, m_s) - z1).pow(2).mean(1))
        acts.append(a); los.append(data.los[chunk + 1])
    err, copy_, shf = torch.cat(errs), torch.cat(copies), torch.cat(shuf)
    act, lo = torch.cat(acts), torch.cat(los)

    def ratio(mask):
        if mask.sum() == 0:
            return None
        return float(err[mask].mean() / copy_[mask].mean().clamp_min(1e-8))

    z = torch.cat([encoder(data.obs[c]) for c in torch.split(rows[:8192], 4096)])
    s = torch.linalg.svdvals(z - z.mean(0))
    p = s / s.sum()
    out = {
        "n": int(len(err)),
        "pred_over_copy": ratio(torch.ones_like(act, dtype=torch.bool)),
        "pred_over_copy_shuffled_action": float(shf.mean() / copy_.mean().clamp_min(1e-8)),
        "mse": float(err.mean()), "copy_mse": float(copy_.mean()),
        "latent_std_mean": float(z.std(0).mean()),
        "latent_eff_rank": float(torch.exp(-(p * torch.log(p + 1e-12)).sum())),
        "by_action": {C.ACTIONS[a]: ratio(act == a) for a in C.MOVE_ACTIONS},
        "los": ratio(lo), "nlos": ratio(~lo),
    }
    encoder.train(); dyn.train()
    return out


def pretrain_dynamics(train: EpisodeSet, val: EpisodeSet, out_dir: Path, *, phi: str,
                      conditioned: bool, steps: int, seed: int, batch: int = 512,
                      horizon: int = 3, lr: float = 3e-4, log=print) -> dict:
    torch.manual_seed(seed)
    dev = train.device
    enc = RFEncoder(phi).to(dev)
    dyn = Dynamics(enc.z_dim, conditioned).to(dev)
    tgt = copy.deepcopy(enc).requires_grad_(False)
    opt = torch.optim.AdamW(list(enc.parameters()) + list(dyn.parameters()), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    starts = torch.as_tensor(train.transition_starts(horizon), device=dev)
    gen = torch.Generator(device=dev).manual_seed(seed)
    hist, t0 = [], time.time()
    for it in range(1, steps + 1):
        rows = starts[torch.randint(len(starts), (batch,), device=dev, generator=gen)]
        loss, parts = dynamics_loss(enc, tgt, dyn, train, rows, horizon)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(enc.parameters()) + list(dyn.parameters()), 1.0)
        opt.step(); sched.step()
        ema_update(tgt, enc)
        if it % 1000 == 0 or it == steps:
            mv = dynamics_metrics(enc, dyn, val, max_rows=20000)
            rec = {"step": it, "loss": float(loss), **parts,
                   "val_pred_over_copy": mv["pred_over_copy"],
                   "val_shuffled": mv["pred_over_copy_shuffled_action"],
                   "val_std": mv["latent_std_mean"], "val_rank": mv["latent_eff_rank"],
                   "sec": round(time.time() - t0)}
            hist.append(rec)
            log(json.dumps(rec))
    metrics = {"train": dynamics_metrics(enc, dyn, train), "val_env": dynamics_metrics(enc, dyn, val),
               "history": hist, "transitions": int(len(starts)), "steps": steps, "batch": batch,
               "phi": phi, "conditioned": conditioned, "seed": seed}
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"encoder": enc.state_dict(), "dynamics": dyn.state_dict(),
                "target": tgt.state_dict(), "phi": phi, "conditioned": conditioned},
               out_dir / "dynamics.pt")
    (out_dir / "dynamics_metrics.json").write_text(json.dumps(metrics, indent=1))
    return metrics


