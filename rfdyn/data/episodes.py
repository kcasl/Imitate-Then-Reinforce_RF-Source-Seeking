"""Episode container, on-disk shards, and the GPU-resident training set.

One row per visited state; episodes are concatenated.
  obs [N, OBS_DIM] f32   policy input o_t
  act [N] i8             executed a_t (-1 on the final row of a non-STOP episode)
  teacher [N] i8         privileged label at o_t
  geo [N] f32            geodesic to source (labels / diagnostics only)
  los [N] bool           clear line to source (diagnostics only)
Each episode keeps its final o_T, so (o_t, a_t, o_{t+1}) transitions are explicit.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch


class Episode(NamedTuple):
    obs: np.ndarray
    act: np.ndarray
    teacher: np.ndarray
    geo: np.ndarray
    los: np.ndarray
    meta: dict


def save_shard(episodes: list[Episode], path: Path) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    lens = np.array([len(e.obs) for e in episodes], np.int64)
    np.savez(path,
             obs=np.concatenate([e.obs for e in episodes]),
             act=np.concatenate([e.act for e in episodes]),
             teacher=np.concatenate([e.teacher for e in episodes]),
             geo=np.concatenate([e.geo for e in episodes]),
             los=np.concatenate([e.los for e in episodes]),
             ep_start=np.concatenate(([0], np.cumsum(lens)[:-1])), ep_len=lens,
             ep_meta=np.array(json.dumps([e.meta for e in episodes])))
    return shard_stats(episodes)


def shard_stats(episodes: list[Episode]) -> dict:
    return {"episodes": len(episodes), "rows": int(sum(len(e.obs) for e in episodes)),
            "transitions": int(sum((e.act >= 1).sum() for e in episodes)),
            "success_rate": float(np.mean([e.meta.get("success", False) for e in episodes])),
            "buildings": sorted({e.meta["building"] for e in episodes})}


def load_shard(path: Path) -> list[Episode]:
    with np.load(path, allow_pickle=False) as z:     # NpzFile re-reads on every key access
        cols = {k: z[k] for k in ("obs", "act", "teacher", "geo", "los", "ep_start", "ep_len")}
        meta = json.loads(str(z["ep_meta"]))
    out = []
    for s, n, m in zip(cols["ep_start"], cols["ep_len"], meta):
        sl = slice(int(s), int(s + n))
        out.append(Episode(*(cols[k][sl] for k in ("obs", "act", "teacher", "geo", "los")), m))
    return out


def load_shards(names, root: Path) -> list[Episode]:
    eps = []
    for n in names:
        eps += load_shard(root / f"{n}.npz")
    return eps


class EpisodeSet:
    """All rows on the GPU + episode offsets, for padded-episode and transition batches."""

    def __init__(self, episodes: list[Episode], device):
        self.episodes = list(episodes)
        self.device = device
        self.obs = torch.as_tensor(np.concatenate([e.obs for e in self.episodes]), device=device)
        self.act = torch.as_tensor(np.concatenate([e.act for e in self.episodes]).astype(np.int64), device=device)
        self.teacher = torch.as_tensor(np.concatenate([e.teacher for e in self.episodes]).astype(np.int64), device=device)
        self.geo = torch.as_tensor(np.concatenate([e.geo for e in self.episodes]), device=device)
        self.los = torch.as_tensor(np.concatenate([e.los for e in self.episodes]), device=device)
        self.ep_len = np.array([len(e.obs) for e in self.episodes], np.int64)
        self.ep_start = np.concatenate(([0], np.cumsum(self.ep_len)[:-1]))
        self.meta = [e.meta for e in self.episodes]
        self._is_move = self.act.cpu().numpy() >= 1

    def __len__(self) -> int:
        return len(self.ep_len)

    def transition_starts(self, horizon: int) -> np.ndarray:
        """Rows i with act[i..i+H-1] all moves (hence rows i+1..i+H exist in-episode)."""
        ok = self._is_move.copy()
        for k in range(1, horizon):
            ok[:-k] &= self._is_move[k:]
            ok[-k:] = False
        return np.flatnonzero(ok)

    def padded(self, ep_idx):
        """Row-index matrix (B, Tmax) and validity mask for a batch of episodes."""
        lens = self.ep_len[ep_idx]
        T = int(lens.max())
        base = torch.as_tensor(self.ep_start[ep_idx], device=self.device).unsqueeze(1)
        ar = torch.arange(T, device=self.device).unsqueeze(0)
        mask = ar < torch.as_tensor(lens, device=self.device).unsqueeze(1)
        idx = torch.where(mask, (base + ar).clamp(max=len(self.act) - 1), base)
        return idx, mask
