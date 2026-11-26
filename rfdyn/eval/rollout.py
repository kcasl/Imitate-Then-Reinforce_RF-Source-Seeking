"""Batched closed-loop driving of a recurrent policy over VecEnv workers.

``drive`` is the single rollout primitive used by evaluation, DAgger data
collection and visualisation. Each job is ``(episode_dict | None, split, difficulty)``
(None = sample a fresh spawn). Greedy action: STOP iff σ(stop) > tau_stop for
``persist`` consecutive steps, else argmax move. With ``beta`` > 0 the teacher's
action is executed instead w.p. beta per step (DAgger mixing); the label stored
is always the teacher's.
"""
from __future__ import annotations

import numpy as np
import torch

from rfdyn import config as C
from rfdyn.data.episodes import Episode
from rfdyn.eval.metrics import summarize


@torch.no_grad()
def drive(policy, vec, jobs, device, *, tau_stop: float = 0.5, persist: int = 1,
          beta: float = 0.0, rng: np.random.Generator | None = None,
          record: bool = False, keep_traces: bool = False) -> list[dict]:
    was_training = policy.training
    policy.eval()
    rng = rng or np.random.default_rng(0)
    n = vec.n
    queue = list(range(len(jobs)))[::-1]
    h, zp = policy.initial_state(n, device)
    starts = torch.ones(n, 1, dtype=torch.bool, device=device)
    obs = torch.zeros(n, 1, C.OBS_DIM, device=device)
    cur: list[int | None] = [None] * n
    tr: list[dict | None] = [None] * n
    results: list[dict | None] = [None] * len(jobs)

    def assign(i: int) -> None:
        if not queue:
            cur[i] = None
            return
        k = queue.pop()
        o, st, teach, ep = vec.call("reset_full", [jobs[k]], idx=[i])[0]
        cur[i] = k
        tr[i] = {"ep": ep, "obs": [o], "act": [], "teacher": [teach], "geo": [st["geo_m"]],
                 "los": [st["los"]], "xy": [(st["x"], st["y"], st["heading"])],
                 "p_stop": [], "bump_t": [], "stop_run": 0}
        obs[i, 0] = torch.as_tensor(o, device=device)
        starts[i, 0] = True

    for i in range(n):
        assign(i)
    while any(c is not None for c in cur):
        active = [i for i in range(n) if cur[i] is not None]
        out, (h, zp) = policy.forward_seq(obs, (h, zp), starts)
        starts[:] = False
        p_stop = torch.sigmoid(out["stop"][:, 0]).cpu().numpy()
        move = (out["move"][:, 0].argmax(-1) + 1).cpu().numpy()
        acts = []
        for i in active:
            t = tr[i]
            t["stop_run"] = t["stop_run"] + 1 if p_stop[i] > tau_stop else 0
            a = C.STOP if t["stop_run"] >= persist else int(move[i])
            if beta > 0 and rng.random() < beta:
                a = int(t["teacher"][-1])
            t["p_stop"].append(float(p_stop[i]))
            acts.append(a)
        res = vec.call("step_full", [(a,) for a in acts], idx=active)
        for i, a, (o, _, done, info, st, teach) in zip(active, acts, res):
            t = tr[i]
            t["act"].append(a)
            if info["collision"]:
                t["bump_t"].append(len(t["act"]))
            if a != C.STOP:
                t["obs"].append(o); t["teacher"].append(teach)
                t["geo"].append(st["geo_m"]); t["los"].append(st["los"])
            t["xy"].append((st["x"], st["y"], st["heading"]))
            obs[i, 0] = torch.as_tensor(o, device=device)
            if done:
                results[cur[i]] = _finish(t, info, record, keep_traces)
                assign(i)
    policy.train(was_training)
    return results


def _finish(t: dict, info: dict, record: bool, keep_traces: bool) -> dict:
    out = {"info": info, "ep": t["ep"]}
    geo_series = np.asarray(t["geo"] + ([info["geo_m"]] if info["stop"] else []))
    if "episode_id" in t["ep"]:
        n = len(t["act"])
        agree = float(np.mean([t["act"][k] == t["teacher"][k] for k in range(min(n, len(t["teacher"])))])) if n else 0.0
        out["row"] = summarize(t["ep"], t["act"], geo_series, t["bump_t"], info, agree)
    if record:
        act = t["act"] + ([-1] if len(t["act"]) < len(t["obs"]) else [])
        meta = {"building": t["ep"]["building"], "difficulty": t["ep"]["difficulty"],
                "split": t["ep"]["split"], "mode": "policy", "success": bool(info["reached"]),
                "geo0": float(t["ep"]["geo_m"]), "los_blocked": bool(t["ep"]["los_blocked"])}
        out["episode"] = Episode(np.asarray(t["obs"], np.float32), np.asarray(act, np.int8),
                                 np.asarray(t["teacher"], np.int8), np.asarray(t["geo"], np.float32),
                                 np.asarray(t["los"], bool), meta)
    if keep_traces:
        out["trace"] = {"xy": t["xy"], "act": t["act"], "geo": geo_series.tolist(),
                        "p_stop": t["p_stop"]}
    return out


def run_manifest(policy, vec, episodes: list[dict], device, tau_stop: float = 0.5,
                 persist: int = 1) -> list[dict]:
    """Greedy evaluation on fixed manifest episodes -> per-episode summary rows."""
    res = drive(policy, vec, [(e,) for e in episodes], device, tau_stop=tau_stop, persist=persist)
    return [r["row"] for r in res]
