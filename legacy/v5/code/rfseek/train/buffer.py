from __future__ import annotations

from collections import deque

import numpy as np


class DaggerBuffer:
    """Episode-wise DAgger aggregate. Labels are expert (θ, go, stop)."""

    def __init__(self, max_episodes: int = 500):
        self.episodes: deque[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = deque(
            maxlen=max_episodes)

    def add(self, observations, thetas, goes, stops) -> None:
        if len(observations) == 0:
            return
        self.episodes.append((
            np.asarray(observations, dtype=np.float32),
            np.asarray(thetas, dtype=np.float32),
            np.asarray(goes, dtype=np.float32),
            np.asarray(stops, dtype=np.float32),
        ))

    def __len__(self) -> int:
        return len(self.episodes)

    def sample_episodes(self, rng: np.random.Generator, max_steps: int = 512, start_at: int = 0):
        if not self.episodes:
            raise RuntimeError("DAgger buffer is empty")
        order = rng.permutation(len(self.episodes))
        obs, thetas, goes, stops, starts = [], [], [], [], []
        total = 0
        n = len(order)
        for k in range(n):
            idx = int(order[(start_at + k) % n])
            o, t, g, s = self.episodes[idx]
            starts.append(np.concatenate(([1.0], np.zeros(len(o) - 1, dtype=np.float32))))
            obs.append(o)
            thetas.append(t)
            goes.append(g)
            stops.append(s)
            total += len(o)
            if total >= max_steps:
                break
        return (
            np.concatenate(obs),
            np.concatenate(thetas),
            np.concatenate(goes),
            np.concatenate(stops),
            np.concatenate(starts),
        )
