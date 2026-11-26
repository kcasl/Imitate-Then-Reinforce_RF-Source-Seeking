"""Recurrent PPO for B0 (RL from scratch) and B2/P2 (IL -> RL fine-tuning).

v5 failure modes addressed (HARD_DIAGNOSIS §6.2–6.5):
* nothing is frozen by default (v5: 259 trainable vs 484k frozen; STOP/GO frozen);
* actor and critic are separate networks with separate optimizers and
  separate grad clipping (v5: critic MSE 5–26 ate the shared 0.5 clip budget);
* returns are normalised by a running std; critic warm-up before actor updates;
* the policy is a 6-way categorical (STOP sampled too, no greedy GO/STOP);
* entropy, action histogram, KL to the IL anchor, grad norms before clipping,
  value loss and explained variance are logged every iteration;
* checkpoints: last.pt and best_val.pt only (no cross-stage restore).
"""
from __future__ import annotations

from collections import deque

import numpy as np
import torch
from torch.nn import functional as F

from rfdyn import config as C
from rfdyn.eval.metrics import format_summary
from rfdyn.eval.protocol import evaluate_val, val_score
from rfdyn.models import Policy, save_policy, split_obs
from rfdyn.train.dynamics import W_COV, W_PRED, W_VAR, ema_update, vicreg_terms


class RunningStd:
    def __init__(self):
        self.n, self.mean, self.m2 = 1e-4, 0.0, 1.0

    def update(self, x: np.ndarray):
        for v in x.ravel():
            self.n += 1
            d = v - self.mean
            self.mean += d / self.n
            self.m2 += d * (v - self.mean)

    @property
    def std(self):
        return float(np.sqrt(self.m2 / self.n) + 1e-6)


def _reset_all(vec, rng, dev):
    """Fresh train episodes on every worker (difficulty uniform)."""
    res = vec.call("reset_full", [(None, "train", C.DIFFICULTIES[int(rng.integers(3))])
                                  for _ in range(vec.n)])
    obs = torch.as_tensor(np.stack([r[0] for r in res]), device=dev)
    return obs, [r[3]["difficulty"] for r in res], torch.ones(vec.n, dtype=torch.bool, device=dev)


def _dist(out):
    return Policy.action_logprobs(out["stop"], out["move"])


def train_ppo(actor: Policy, critic: Policy, vec, dev, run_dir, log, *, iters: int,
              anchor: Policy | None = None, lr_actor=3e-4, lr_critic=3e-4, T=128, L=32,
              epochs=4, n_mb=4, gamma=0.99, lam=0.95, clip=0.2, ent_coef=0.01,
              kl_coef=0.05, critic_warmup=0, eval_every=None, seed=0,
              target=None, dyn_aux=0.0, freeze_dyn=False):
    """Recurrent PPO; returns the best VAL score (checkpoints: last.pt, best_val.pt).

    Dynamics arms only (v6.2 variants):
      dyn_aux > 0   keep the self-supervised latent-dynamics loss (same form as IL,
                    EMA `target` encoder) on the actor's rollout transitions;
      freeze_dyn    freeze the actor's transition model g_ω during RL.
    """
    if freeze_dyn and actor.dynamics is not None:
        actor.dynamics.requires_grad_(False)
    use_aux = dyn_aux > 0 and actor.dynamics is not None and target is not None
    eval_every = eval_every or max(10, iters // 40)
    N = vec.n
    rng = np.random.default_rng(seed)
    opt_a = torch.optim.Adam([p for p in actor.parameters() if p.requires_grad], lr=lr_actor, eps=1e-5)
    opt_c = torch.optim.Adam(critic.parameters(), lr=lr_critic, eps=1e-5)
    nets = [actor, critic] + ([anchor] if anchor is not None else [])
    states = [n.initial_state(N, dev) for n in nets]
    obs, diff, starts = _reset_all(vec, rng, dev)
    ret_std, disc_ret = RunningStd(), np.zeros(N)
    ep_ret, ep_hist = np.zeros(N), deque(maxlen=300)
    best = None
    for it in range(1, iters + 1):
        frac = 1 - (it - 1) / iters
        for g in opt_a.param_groups:
            g["lr"] = lr_actor * frac
        # ---------------------------------------------------------- rollout
        B_obs = torch.zeros(T, N, C.OBS_DIM, device=dev)
        B_start = torch.zeros(T, N, dtype=torch.bool, device=dev)
        B_act = torch.zeros(T, N, dtype=torch.long, device=dev)
        B_logp = torch.zeros(T, N, device=dev)
        B_val = torch.zeros(T, N, device=dev)
        B_rew = np.zeros((T, N), np.float32)
        B_done = np.zeros((T, N), np.float32)
        chunk_states = []
        act_hist = np.zeros(C.N_ACTIONS)
        actor.eval(); critic.eval()
        with torch.no_grad():
            for t in range(T):
                if t % L == 0:
                    chunk_states.append([(h.clone(), z.clone()) for h, z in states])
                outs = []
                for k, net in enumerate(nets):
                    o, states[k] = net.forward_seq(obs[:, None], states[k], starts[:, None])
                    outs.append(o)
                lp = _dist(outs[0])[:, 0]
                a = torch.distributions.Categorical(logits=lp).sample()
                B_obs[t], B_start[t], B_act[t] = obs, starts, a
                B_logp[t] = lp.gather(-1, a[:, None])[:, 0]
                B_val[t] = outs[1]["value"][:, 0]
                a_np = a.cpu().numpy()
                act_hist += np.bincount(a_np, minlength=C.N_ACTIONS)
                step = vec.call("step_full", [(int(x),) for x in a_np])
                new_obs, new_starts = [], []
                for i, (o, r, d, info, _, _) in enumerate(step):
                    B_rew[t, i], B_done[t, i] = r, float(d)
                    ep_ret[i] += r
                    if d:
                        ep_hist.append({"ret": ep_ret[i], "success": int(info["reached"]),
                                        "stop": int(info["stop"]), "diff": diff[i],
                                        "steps": info["steps"], "bumps": info["n_bumps"]})
                        ep_ret[i] = 0
                        d_new = C.DIFFICULTIES[int(rng.integers(3))]
                        o, _, _, ep = vec.call("reset_full", [(None, "train", d_new)], idx=[i])[0]
                        diff[i] = ep["difficulty"]
                    new_obs.append(o); new_starts.append(d)
                obs = torch.as_tensor(np.stack(new_obs), device=dev)
                starts = torch.as_tensor(new_starts, device=dev)
            boot = critic.forward_seq(obs[:, None], states[1], starts[:, None])[0]["value"][:, 0]
        # ------------------------------------------------- returns / GAE
        for t in range(T):
            disc_ret = disc_ret * gamma * (1 - (B_done[t - 1] if t else 0)) + B_rew[t]
            ret_std.update(disc_ret)
        scale = ret_std.std
        rew = torch.as_tensor(B_rew / scale, device=dev)
        done = torch.as_tensor(B_done, device=dev)
        adv = torch.zeros(T, N, device=dev)
        last = torch.zeros(N, device=dev)
        for t in reversed(range(T)):
            nv = boot if t == T - 1 else B_val[t + 1]
            delta = rew[t] + gamma * nv * (1 - done[t]) - B_val[t]
            last = delta + gamma * lam * (1 - done[t]) * last
            adv[t] = last
        ret = adv + B_val
        # --------------------------------------------------------- update
        actor.train(); critic.train()
        n_chunks = T // L
        seqs = [(c, i) for c in range(n_chunks) for i in range(N)]
        stats = {k: [] for k in ("pi", "v", "ent", "kl", "clipfrac", "kl_anchor", "gn_a", "gn_c", "dyn")}
        update_actor = it > critic_warmup
        for _ in range(epochs):
            order = rng.permutation(len(seqs))
            for mb in np.array_split(order, n_mb):
                cs = torch.as_tensor([seqs[j][0] for j in mb], device=dev)
                ii = torch.as_tensor([seqs[j][1] for j in mb], device=dev)
                tt = cs[:, None] * L + torch.arange(L, device=dev)[None]
                o = B_obs[tt, ii[:, None]]
                st = B_start[tt, ii[:, None]]

                def init(k):
                    hs = torch.stack([chunk_states[c][k][0][:, i] for c, i in
                                      zip(cs.tolist(), ii.tolist())], 1)
                    zs = torch.stack([chunk_states[c][k][1][i] for c, i in
                                      zip(cs.tolist(), ii.tolist())], 0)
                    return hs, zs
                out_c, _ = critic.forward_seq(o, init(1), st)
                v_loss = F.mse_loss(out_c["value"], ret[tt, ii[:, None]])
                opt_c.zero_grad(set_to_none=True)
                v_loss.backward()
                stats["gn_c"].append(float(torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)))
                opt_c.step()
                stats["v"].append(float(v_loss))
                if not update_actor:
                    continue
                out_a, _ = actor.forward_seq(o, init(0), st)
                lp_all = _dist(out_a)
                a = B_act[tt, ii[:, None]]
                lp = lp_all.gather(-1, a[..., None])[..., 0]
                old = B_logp[tt, ii[:, None]]
                A = adv[tt, ii[:, None]]
                A = (A - A.mean()) / (A.std() + 1e-8)
                ratio = torch.exp(lp - old)
                pi_loss = -torch.min(ratio * A, ratio.clamp(1 - clip, 1 + clip) * A).mean()
                ent = -(lp_all.exp() * lp_all).sum(-1).mean()
                loss = pi_loss - ent_coef * ent
                if anchor is not None and kl_coef > 0:
                    with torch.no_grad():
                        lp_anc = _dist(anchor.forward_seq(o, init(2), st)[0])
                    kl_a = (lp_anc.exp() * (lp_anc - lp_all)).sum(-1).mean()
                    loss = loss + kl_coef * kl_a
                    stats["kl_anchor"].append(float(kl_a))
                if use_aux:
                    # transitions (t -> t+1) inside the chunk: a move was executed, same episode
                    trans = (a[:, :-1] >= 1) & ~st[:, 1:]
                    if trans.any():
                        z = out_a["z"][:, :-1][trans]
                        _, _, pn = split_obs(o[:, 1:][trans])
                        zh = actor.dynamics(z, a[:, :-1][trans], pn[:, C.N_ACTIONS:C.N_ACTIONS + 2])
                        with torch.no_grad():
                            tgt = target(o[:, 1:][trans])
                        var, cov = vicreg_terms(z)
                        dl = W_PRED * F.mse_loss(zh, tgt) + W_VAR * var + W_COV * cov
                        loss = loss + dyn_aux * dl / W_PRED
                        stats["dyn"].append(float(dl.detach()))
                opt_a.zero_grad(set_to_none=True)
                loss.backward()
                stats["gn_a"].append(float(torch.nn.utils.clip_grad_norm_(actor.parameters(), 0.5)))
                opt_a.step()
                if use_aux:
                    ema_update(target, actor.encoder)
                stats["pi"].append(float(pi_loss)); stats["ent"].append(float(ent))
                stats["kl"].append(float((old - lp).mean()))
                stats["clipfrac"].append(float(((ratio - 1).abs() > clip).float().mean()))
        # -------------------------------------------------------- logging
        ev = 1 - float((ret - B_val).var() / ret.var().clamp_min(1e-8))
        recent = list(ep_hist)
        rec = {"iter": it, "env_steps": it * T * N, "actor_updates": update_actor,
               "ret_scale": round(scale, 3), "explained_var": round(ev, 3),
               **{k: (round(float(np.mean(v)), 4) if v else None) for k, v in stats.items()},
               "act_frac": {C.ACTIONS[k]: round(float(x), 3) for k, x in
                            enumerate(act_hist / act_hist.sum())}}
        if recent:
            rec["train_sr"] = round(float(np.mean([e["success"] for e in recent])), 3)
            rec["train_ret"] = round(float(np.mean([e["ret"] for e in recent])), 2)
            rec["train_sr_by_diff"] = {d: round(float(np.mean([e["success"] for e in recent
                                                               if e["diff"] == d] or [0])), 3)
                                       for d in C.DIFFICULTIES}
        log.event(kind="ppo", **rec)
        if it % 5 == 0:
            log(f"it {it} steps={rec['env_steps']} trainSR={rec.get('train_sr')} "
                f"ret={rec.get('train_ret')} ent={rec['ent']} kl={rec['kl']} "
                f"klA={rec['kl_anchor']} v={rec['v']} ev={rec['explained_var']} "
                f"gnA={rec['gn_a']} gnC={rec['gn_c']} acts={rec['act_frac']}")
        if it % eval_every == 0 or it == iters:
            agg = evaluate_val(actor, vec, dev)
            score = val_score(agg)
            log(f"  VAL it {it}: {format_summary(agg)}")
            log.event(kind="val", iter=it, env_steps=it * T * N, macro_sr=agg["macro_sr"],
                      macro_spl=agg["macro_spl"])
            save_policy(run_dir / "last.pt", actor, {"step": it, "env_steps": it * T * N})
            if best is None or score > best:
                best = score
                save_policy(run_dir / "best_val.pt", actor, {"step": it, "val": agg["macro_sr"]})
                log(f"  new best_val {score} @ it {it}")
            # evaluation consumed the workers: restart training episodes
            obs, diff, starts = _reset_all(vec, rng, dev)
            ep_ret[:] = 0
    return best

