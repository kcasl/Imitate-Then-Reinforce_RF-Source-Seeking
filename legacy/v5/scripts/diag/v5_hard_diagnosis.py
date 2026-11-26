#!/usr/bin/env python3
"""Hard diagnosis: obs channels, success vs fail, SMT use, IL vs FT, short live train."""
from __future__ import annotations

import csv
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/data/jw_workspace/MIMO/MIMOPathFinder")
sys.path.insert(0, str(ROOT))

from adwa_env import ADWANavigationEnv, EnvConfig, FEATURE_DIM
from rfseek.models.policy import RecurrentActorCritic, policy_from_checkpoint
from rfseek.train.collect import expert_theta_go_stop
from rfseek.train.config import Stage, stage_config
from rfseek.losses.imitation import imitation_loss, ILLossWeights

OUT = Path("/home/robust_lab/jw_workspace/SICM/paper/diagnostics_v5")
CKPT = ROOT / "checkpoints"
LOGS = ROOT / "outputs/v5_protocol"
SEEDS = (7, 11, 23, 29, 31)

# Observation layout matching adwa_env._feature / rf_physics
GROUPS = [
    ("amp", 0, 16),
    ("phase", 16, 32),
    ("svd", 32, 36),
    ("mean_power", 36, 37),
    ("k_factor", 37, 38),
    ("delay_spread", 38, 39),
    ("n_paths", 39, 40),
    ("aoa_peak", 40, 42),
    ("aoa_hist", 42, 50),
    ("collision", 50, 51),
    ("prev_action", 51, 54),
    ("pose_xy", 54, 56),
    ("pose_heading", 56, 58),
    ("pose_time", 58, 59),
]


def _stage(diff: str) -> Stage:
    return Stage(diff, diff, 1, 1, 1.01, 0, 1.0)


def make_env(diff: str, seed: int) -> ADWANavigationEnv:
    cfg = stage_config(EnvConfig(max_steps=300, difficulty=diff, rf_only_reward=True), _stage(diff))
    return ADWANavigationEnv(cfg, seed)


def load_policy(path: Path, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    pol = policy_from_checkpoint(ckpt).to(device)
    pol.eval()
    return pol, ckpt


def wrap_err(a, b):
    return abs(math.atan2(math.sin(a - b), math.cos(a - b)))


@torch.no_grad()
def greedy_step(policy, obs, hidden, start, device):
    obs_t = torch.as_tensor(obs, device=device)
    direction, hidden = policy.greedy_direction(obs_t, hidden, start)
    mem, mask = hidden
    fused = policy.encode_observation(obs_t)
    state, _, _ = policy._attend(fused, mem, mask)
    # recompute logits from the post-write memory would be 1 step late;
    # use current fused with pre-write memory copy instead
    return direction, hidden, fused, state


@torch.no_grad()
def logits_at(policy, obs, hidden, start, device):
    obs_t = torch.as_tensor(obs, device=device)
    mem, mask = policy._reset_if_needed(hidden[0], hidden[1], start)
    fused = policy.encode_observation(obs_t)
    # state BEFORE writing current into bank (matches act)
    state, mem2, mask2 = policy._attend(fused, mem, mask)
    mu = float(policy.actor_mu(state[0]).squeeze(-1))
    go = float(policy.actor_go(state[0]).squeeze(-1))
    st = float(policy.actor_stop(state[0]).squeeze(-1))
    return mu, go, st, fused, state, (mem2, mask2)


def rollout_traces(policy, env, device, n: int, split="test"):
    rows = []
    for ep in range(n):
        obs = env.reset(split=split)
        hidden = policy.blank_memory(device)
        start = True
        done = False
        spawn = dict(getattr(env, "_spawn_info", {}))
        steps = []
        info = {}
        while not done:
            mu, go_l, st_l, fused, state, hidden = logits_at(
                policy, obs, hidden, start, device)
            th_e, go_e, st_e = expert_theta_go_stop(env.expert_action())
            geo = float(env._remaining_distance) * env.resolution_m
            inten = float(getattr(env, "_intensity", 0.0))
            k = float(obs[37]) if obs.shape[0] >= 38 else 0.0
            col = float(obs[50]) if obs.shape[0] >= 51 else 0.0
            stop = 1.0 if st_l > 0.0 else 0.0
            go = 1.0 if (go_l > 0.0 and stop < 0.5) else 0.0
            direction = np.array([math.cos(mu), math.sin(mu), go, stop], dtype=np.float32)
            nxt, rew, done, info = env.step(direction)
            steps.append({
                "t": int(info.get("steps", 0)),
                "mu": mu, "go_logit": go_l, "stop_logit": st_l,
                "th_e": th_e, "go_e": go_e, "st_e": st_e,
                "head_err_deg": math.degrees(wrap_err(mu, th_e)),
                "geo_m": geo, "intensity": inten, "k_factor": k, "collision_feat": col,
                "go": go, "stop": stop, "rew": float(rew),
                "pose_xy": [float(obs[54]), float(obs[55])],
                "pose_t": float(obs[58]),
            })
            obs, start = nxt, False
        rows.append({
            "success": int(info.get("reached", False)),
            "stop": int(bool(info.get("stop", False))),
            "ep_steps": int(info.get("steps", 0)),
            "path_m": float(info.get("path_m", 0.0)),
            "remaining_geo_m": float(info.get("remaining_geo_m", 0.0)),
            "geo_m": float(spawn.get("geo_m", 0.0)),
            "building": info.get("building", env.building_name),
            "los_blocked": int(bool(spawn.get("los_blocked", False))),
            "steps": steps,
        })
    return rows


@torch.no_grad()
def smt_memory_effect(policy, env, device, n=12, split="test"):
    """||h(real mem) - h(empty mem)|| / ||h|| on greedy rollouts."""
    if not policy.use_memory:
        return {"mean_rel": 0.0, "p95_rel": 0.0, "n": 0}
    rels = []
    for _ in range(n):
        obs = env.reset(split=split)
        hidden = policy.blank_memory(device)
        start = True
        done = False
        t = 0
        while not done and t < 80:
            mu, go_l, st_l, fused, state, hidden = logits_at(
                policy, obs, hidden, start, device)
            blank = policy.blank_memory(device)
            state0, _, _ = policy._attend(fused, blank[0], blank[1])
            a = state[0].reshape(-1)
            b = state0[0].reshape(-1)
            rel = float(torch.norm(a - b) / (torch.norm(a) + 1e-8))
            rels.append(rel)
            stop = 1.0 if st_l > 0 else 0.0
            go = 1.0 if (go_l > 0 and stop < 0.5) else 0.0
            direction = np.array([math.cos(mu), math.sin(mu), go, stop], np.float32)
            obs, _, done, _ = env.step(direction)
            start = False
            t += 1
    rels = np.array(rels) if rels else np.zeros(1)
    return {"mean_rel": float(rels.mean()), "p95_rel": float(np.percentile(rels, 95)),
            "n": int(len(rels))}


@torch.no_grad()
def collect_expert_batch(env, n_ep, split="train", max_steps=400):
    obs, th, go, st, starts = [], [], [], [], []
    for _ in range(n_ep):
        o = env.reset(split=split)
        done = False
        first = True
        while not done:
            e = env.expert_action()
            te, ge, se = expert_theta_go_stop(e)
            obs.append(np.asarray(o, np.float32))
            th.append(te); go.append(ge); st.append(se)
            starts.append(1.0 if first else 0.0)
            o, _, done, _ = env.step(e)
            first = False
            if len(obs) >= max_steps:
                break
        if len(obs) >= max_steps:
            break
    return (np.stack(obs), np.array(th, np.float32), np.array(go, np.float32),
            np.array(st, np.float32), np.array(starts, np.float32))


@torch.no_grad()
def ablation_nll(policy, obs, th, go, st, starts, device):
    out = {}
    w = ILLossWeights()
    obs_t = torch.as_tensor(obs, device=device)
    th_t = torch.as_tensor(th, device=device)
    go_t = torch.as_tensor(go, device=device)
    st_t = torch.as_tensor(st, device=device)
    sta = torch.as_tensor(starts, device=device)
    base, h, g, s = imitation_loss(policy, obs_t, th_t, go_t, st_t, sta, w)
    out["base"] = {"total": float(base), "h": float(h), "g": float(g), "s": float(s)}
    rng = np.random.default_rng(0)
    for name, a, b in GROUPS:
        corrupted = obs.copy()
        # shuffle that slice across time (destroys alignment, keeps marginal)
        perm = rng.permutation(len(obs))
        corrupted[:, a:b] = obs[perm, a:b]
        tot, hh, gg, ss = imitation_loss(
            policy, torch.as_tensor(corrupted, device=device), th_t, go_t, st_t, sta, w)
        out[name] = {"total": float(tot), "h": float(hh), "g": float(gg), "s": float(ss),
                     "dH": float(hh - h), "dG": float(gg - g), "dS": float(ss - s)}
    # also zero
    zeros = {}
    for name, a, b in GROUPS:
        corrupted = obs.copy()
        corrupted[:, a:b] = 0.0
        tot, hh, gg, ss = imitation_loss(
            policy, torch.as_tensor(corrupted, device=device), th_t, go_t, st_t, sta, w)
        zeros[name] = {"dH": float(hh - h), "dG": float(gg - g), "dS": float(ss - s)}
    out["zero"] = zeros
    return out


def channel_stats(obs, th, go, st):
    """std and |corr| of each dim with expert heading (cos/sin), go, stop."""
    x = obs.astype(np.float64)
    std = x.std(axis=0)
    cth = np.cos(th); sth = np.sin(th)
    def corr(a, b):
        if a.std() < 1e-12 or b.std() < 1e-12:
            return 0.0
        return float(np.corrcoef(a, b)[0, 1])
    rows = []
    for i in range(x.shape[1]):
        rows.append({
            "dim": i,
            "std": float(std[i]),
            "mean": float(x[:, i].mean()),
            "corr_cos_th": corr(x[:, i], cth),
            "corr_sin_th": corr(x[:, i], sth),
            "corr_go": corr(x[:, i], go),
            "corr_stop": corr(x[:, i], st),
        })
    return rows


def parse_kappa_entropy():
    """Did PPO move kappa/entropy?"""
    pat = re.compile(
        r"phase=(?P<phase>\S+).*?(?:loss=(?P<loss>[0-9.]+)\s+entropy=(?P<ent>[0-9.]+))?"
        r".*?kappa=(?P<kappa>[0-9.]+)"
    )
    out = defaultdict(list)
    for arch in ("smt", "nomem"):
        for seed in SEEDS:
            log = LOGS / f"{arch}_s{seed}" / "train.log"
            if not log.is_file():
                continue
            for line in log.read_text().splitlines():
                m = pat.search(line)
                if not m:
                    continue
                rec = {"arch": arch, "seed": seed, "phase": m.group("phase"),
                       "kappa": float(m.group("kappa"))}
                if m.group("ent"):
                    rec["entropy"] = float(m.group("ent"))
                    rec["loss"] = float(m.group("loss"))
                out[f"{arch}_s{seed}"].append(rec)
    # summarize kappa drift IL vs PPO per stage
    summary = []
    for key, recs in out.items():
        by = defaultdict(list)
        for r in recs:
            stage = r["phase"].split("/")[1] if "/" in r["phase"] else "?"
            kind = r["phase"].split("/")[0]
            by[(stage, kind)].append(r)
        for (stage, kind), rs in by.items():
            kappas = [r["kappa"] for r in rs]
            ents = [r["entropy"] for r in rs if "entropy" in r]
            summary.append({
                "run": key, "stage": stage, "kind": kind,
                "kappa0": kappas[0], "kappa1": kappas[-1],
                "dkappa": kappas[-1] - kappas[0],
                "ent0": ents[0] if ents else None,
                "ent1": ents[-1] if ents else None,
            })
    return summary


def summarize_traces(traces):
    suc = [t for t in traces if t["success"]]
    fail = [t for t in traces if not t["success"]]
    def agg(group):
        if not group:
            return {}
        last = [g["steps"][-1] for g in group if g["steps"]]
        alls = [s for g in group for s in g["steps"]]
        return {
            "n": len(group),
            "steps": float(np.mean([g["ep_steps"] for g in group])),
            "path_m": float(np.mean([g["path_m"] for g in group])),
            "rem_geo": float(np.mean([g["remaining_geo_m"] for g in group])),
            "last_stop_logit": float(np.mean([s["stop_logit"] for s in last])),
            "last_geo": float(np.mean([s["geo_m"] for s in last])),
            "mean_head_err": float(np.mean([s["head_err_deg"] for s in alls])),
            "mean_k": float(np.mean([s["k_factor"] for s in alls])),
            "mean_intensity": float(np.mean([s["intensity"] for s in alls])),
            "stop_rate": float(np.mean([g["stop"] for g in group])),
            "first_stop_logit_pos": float(np.mean([
                next((i for i, s in enumerate(g["steps"]) if s["stop_logit"] > 0), len(g["steps"]))
                for g in group
            ])),
        }
    return {"success": agg(suc), "fail": agg(fail), "n": len(traces),
            "sr": len(suc) / max(len(traces), 1)}


def short_live_train(device, out_dir: Path):
    """One easy DAgger aggregation from scratch; log NLL split and kappa."""
    from rfseek.train.buffer import DaggerBuffer
    from rfseek.train.collect import collect_dagger_episodes, train_dagger
    env = make_env("easy", 101)
    policy = RecurrentActorCritic(FEATURE_DIM, use_memory=False).to(device)
    opt = torch.optim.Adam(policy.parameters(), lr=1e-3)
    buf = DaggerBuffer()
    rng = np.random.default_rng(101)
    mix, n_steps, reached = collect_dagger_episodes(
        policy, env, device, rng, beta=1.0, n_episodes=16, buffer=buf, stop_dwell=4)
    # expert batch stats
    obs = np.concatenate([e[0] for e in buf.episodes], 0)
    th = np.concatenate([e[1] for e in buf.episodes], 0)
    go = np.concatenate([e[2] for e in buf.episodes], 0)
    st = np.concatenate([e[3] for e in buf.episodes], 0)
    ch = channel_stats(obs, th, go, st)
    fit = train_dagger(policy, opt, buf, rng, device, max_steps=400,
                       weights=ILLossWeights(), batch_steps=128, patience=80)
    k0 = float(policy.concentration().detach())
    # eval greedy
    env2 = make_env("easy", 202)
    traces = rollout_traces(policy, env2, device, n=12, split="test")
    return {
        "mix_success": mix, "n_steps": n_steps, "reached": reached,
        "fit": fit, "kappa": k0,
        "channel_corr": [
            c for c in ch if abs(c["corr_cos_th"]) > 0.15 or abs(c["corr_go"]) > 0.15
            or abs(c["corr_stop"]) > 0.15 or c["std"] < 1e-4
        ],
        "channel_dead": [c for c in ch if c["std"] < 1e-4],
        "eval": summarize_traces(traces),
        "group_mean_abs_corr_stop": _group_corr(ch, "corr_stop"),
        "group_mean_abs_corr_go": _group_corr(ch, "corr_go"),
        "group_mean_abs_corr_th": _group_corr(ch, "corr_cos_th"),
        "all_channel_stats": ch,
    }


def _group_corr(ch, key):
    out = {}
    for name, a, b in GROUPS:
        sl = ch[a:b]
        out[name] = float(np.mean([abs(c[key]) for c in sl])) if sl else 0.0
        out[name + "_std"] = float(np.mean([c["std"] for c in sl])) if sl else 0.0
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    report = {"device": str(device), "obs_dim": FEATURE_DIM, "groups": GROUPS}

    report["kappa_entropy"] = parse_kappa_entropy()

    jobs = []
    wanted = [
        ("smt", 7, "easy", "daggerbest"),
        ("smt", 7, "easy", "ftbest"),
        ("nomem", 7, "easy", "daggerbest"),
        ("nomem", 7, "easy", "ftbest"),
        ("smt", 7, "modest", "daggerbest"),
        ("nomem", 7, "modest", "daggerbest"),
        ("smt", 7, "hard", "daggerbest"),
        ("smt", 7, "hard", "ftbest"),
        ("nomem", 7, "hard", "daggerbest"),
        ("smt", 11, "hard", "daggerbest"),  # stuck seed
        ("smt", 31, "hard", "daggerbest"),  # relatively best hard
    ]
    for arch, seed, diff, kind in wanted:
        p = CKPT / f"adwa_v5_{arch}_s{seed}_{kind}_{diff}.pt"
        if p.is_file():
            jobs.append((arch, seed, diff, kind, p))
        else:
            print("missing", p.name)

    ablations = []
    traces_sum = []
    mem_fx = []
    for arch, seed, diff, kind, path in jobs:
        print(f"== {path.name}", flush=True)
        try:
            pol, _ = load_policy(path, device)
        except Exception as e:
            print("  load fail", e)
            continue
        env = make_env(diff, 9000 + seed)
        traces = rollout_traces(pol, env, device, n=12, split="test")
        summ = summarize_traces(traces)
        summ.update(arch=arch, seed=seed, diff=diff, kind=kind, ckpt=path.name)
        traces_sum.append(summ)
        # dump one success and one fail step table
        suc = next((t for t in traces if t["success"]), None)
        fail = next((t for t in traces if not t["success"]), None)
        slim = {
            "ckpt": path.name, "success_ep": None, "fail_ep": None,
        }
        if suc:
            slim["success_ep"] = {k: suc[k] for k in suc if k != "steps"}
            slim["success_ep"]["tail"] = suc["steps"][-8:]
            slim["success_ep"]["head"] = suc["steps"][:4]
        if fail:
            slim["fail_ep"] = {k: fail[k] for k in fail if k != "steps"}
            slim["fail_ep"]["tail"] = fail["steps"][-8:]
            slim["fail_ep"]["head"] = fail["steps"][:4]
            slim["fail_ep"]["stop_logit_vs_geo"] = [
                {"t": s["t"], "geo": s["geo_m"], "stop_logit": s["stop_logit"],
                 "head_err": s["head_err_deg"]}
                for s in fail["steps"][:: max(1, len(fail["steps"]) // 12)]
            ]
        (OUT / f"trace_{path.stem}.json").write_text(json.dumps(slim, indent=2))

        env_b = make_env(diff, 8000 + seed)
        batch = collect_expert_batch(env_b, n_ep=8, split="train", max_steps=350)
        abl = ablation_nll(pol, *batch, device)
        abl.update(arch=arch, seed=seed, diff=diff, kind=kind)
        ablations.append(abl)

        if pol.use_memory:
            fx = smt_memory_effect(pol, make_env(diff, 7000 + seed), device, n=8)
            fx.update(arch=arch, seed=seed, diff=diff, kind=kind)
            mem_fx.append(fx)
        del pol
        torch.cuda.empty_cache() if device.type == "cuda" else None

    report["rollouts"] = traces_sum
    report["ablation"] = ablations
    report["smt_memory_effect"] = mem_fx

    print("short live train...", flush=True)
    report["live_train"] = short_live_train(device, OUT)

    (OUT / "hard_diagnosis.json").write_text(json.dumps(report, indent=2, default=str))
    print("wrote", OUT / "hard_diagnosis.json")


if __name__ == "__main__":
    main()
