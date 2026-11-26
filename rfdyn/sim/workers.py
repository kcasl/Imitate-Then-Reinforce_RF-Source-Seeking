"""Fork-based parallelism around RFSeekEnv.

Maps and numba kernels are loaded once in the parent and shared copy-on-write.

* ``VecEnv``  — N persistent workers driven step-by-step (policy rollouts).
* ``pool_map`` — embarrassingly parallel ``fn(env, *args)`` jobs (scripted data, manifests).
"""
from __future__ import annotations

import multiprocessing as mp
import os

_ENV = None


def prepare_parent() -> None:
    from adwa_env import _get_map_pool
    from rfdyn.sim.physics import warmup
    _get_map_pool()
    warmup()


def default_workers() -> int:
    return max(4, min(24, (os.cpu_count() or 8) - 6))


# --------------------------------------------------------------------- VecEnv
def _serve(conn, seed: int, reward_mode: str) -> None:
    from rfdyn.sim.env import RFSeekEnv
    env = RFSeekEnv(seed=seed, reward_mode=reward_mode)
    while True:
        cmd, args = conn.recv()
        if cmd == "close":
            conn.close()
            return
        try:
            conn.send(("ok", getattr(env, cmd)(*args)))
        except Exception as e:  # surface worker errors in the parent
            conn.send(("err", repr(e)))


class VecEnv:
    """``call(cmd, args_list, idx)`` runs ``env.<cmd>(*args)`` on the selected workers."""

    def __init__(self, n: int, seed: int = 0, reward_mode: str = "oracle"):
        prepare_parent()
        ctx = mp.get_context("fork")
        self.n = n
        self.conns, self.procs = [], []
        for i in range(n):
            a, b = ctx.Pipe()
            p = ctx.Process(target=_serve, args=(b, seed * 1000 + i, reward_mode), daemon=True)
            p.start()
            self.conns.append(a)
            self.procs.append(p)

    def call(self, cmd: str, args_list, idx=None) -> list:
        idx = list(range(self.n) if idx is None else idx)
        for i, args in zip(idx, args_list):
            self.conns[i].send((cmd, tuple(args)))
        out = []
        for i in idx:
            status, val = self.conns[i].recv()
            if status == "err":
                raise RuntimeError(f"worker {i}: {val}")
            out.append(val)
        return out

    def close(self) -> None:
        for c in self.conns:
            try:
                c.send(("close", ()))
            except (BrokenPipeError, OSError):
                pass
        for p in self.procs:
            p.join(timeout=5)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


# ------------------------------------------------------------------- pool_map
def _pool_init(seed_base: int) -> None:
    global _ENV
    from rfdyn.sim.env import RFSeekEnv
    _ENV = RFSeekEnv(seed=seed_base + os.getpid())


def _pool_call(task):
    fn, args = task
    return fn(_ENV, *args)


def pool_map(fn, args_list, workers: int, seed_base: int = 0, chunksize: int = 1) -> list:
    """Ordered ``[fn(env, *args) for args in args_list]`` over a forked pool."""
    prepare_parent()
    with mp.get_context("fork").Pool(workers, initializer=_pool_init, initargs=(seed_base,)) as pool:
        return pool.map(_pool_call, [(fn, a) for a in args_list], chunksize=chunksize)
