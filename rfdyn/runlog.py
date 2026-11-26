"""Run directory logging: human-readable train.log + machine-readable events.jsonl."""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch


class RunLog:
    def __init__(self, run_dir: Path):
        self.dir = run_dir
        run_dir.mkdir(parents=True, exist_ok=True)
        self._log = open(run_dir / "train.log", "a")
        self._events = open(run_dir / "events.jsonl", "a")
        self.t0 = time.time()

    def __call__(self, msg: str) -> None:
        line = f"[{time.time() - self.t0:7.0f}s] {msg}"
        print(line, flush=True)
        self._log.write(line + "\n")
        self._log.flush()

    def event(self, **kw) -> None:
        kw["sec"] = round(time.time() - self.t0, 1)
        self._events.write(json.dumps(kw) + "\n")
        self._events.flush()

    def save_json(self, name: str, obj) -> None:
        (self.dir / name).write_text(json.dumps(obj, indent=1, default=str))


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
