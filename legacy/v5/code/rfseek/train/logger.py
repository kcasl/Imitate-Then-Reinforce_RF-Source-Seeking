from __future__ import annotations

import csv
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from adwa_env import ADWANavigationEnv, DIFFICULTY_SPECS
from rfseek.spec import REPORT_SEEDS

EPISODE_CSV_FIELDS = (
    "ts", "steps", "phase", "split", "difficulty", "building",
    "geo_m", "euc_m", "detour_ratio", "extra_m", "los_blocked", "walls",
    "success", "stop", "return", "ep_steps", "path_m", "collisions",
    "remaining_geo_m", "spl",
)
SUMMARY_CSV_FIELDS = (
    "ts", "steps", "phase", "difficulty",
    "train_success", "train_return", "train_geo_m", "train_los_frac", "train_spl",
    "val_success", "val_return", "val_geo_m", "val_los_frac", "val_spl",
    "test_success", "test_return", "test_geo_m", "test_los_frac", "test_spl",
)


def jsonable(value):
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.integer, np.bool_)):
        return int(value) if not isinstance(value, np.bool_) else bool(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    return value


class RunLogger:
    def __init__(self, directory: Path):
        directory.mkdir(parents=True, exist_ok=True)
        self.dir = directory
        self.jsonl = (directory / "events.jsonl").open("w", buffering=1)
        self.episode_csv = (directory / "eval_episodes.csv").open("w", newline="", buffering=1)
        self.summary_csv = (directory / "eval_summary.csv").open("w", newline="", buffering=1)
        self.episode_writer = csv.DictWriter(self.episode_csv, fieldnames=EPISODE_CSV_FIELDS)
        self.summary_writer = csv.DictWriter(self.summary_csv, fieldnames=SUMMARY_CSV_FIELDS)
        self.episode_writer.writeheader()
        self.summary_writer.writeheader()

    def close(self) -> None:
        for handle in (self.jsonl, self.episode_csv, self.summary_csv):
            handle.close()

    def event(self, kind: str, **fields) -> None:
        record = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "event": kind}
        record.update({key: jsonable(value) for key, value in fields.items()})
        self.jsonl.write(json.dumps(record) + "\n")

    def write_protocol(self, env: ADWANavigationEnv, args, stages) -> None:
        lines = [
            f"ADWA {args.protocol} split curriculum protocol",
            f"started {time.strftime('%Y-%m-%d %H:%M:%S')}",
            f"seed={args.seed}  report_seeds={list(REPORT_SEEDS)}  timesteps={args.timesteps}",
            "Spec: pddl/source_seeking.pddl",
            "",
            f"  train ({len(env.train_buildings)}): {', '.join(env.train_buildings)}",
            f"  val seen ({len(env.val_seen_buildings)}): {', '.join(env.val_seen_buildings)}",
            f"  val unseen ({len(env.val_unseen_buildings)}): {', '.join(env.val_unseen_buildings)}",
            f"  test ({len(env.test_buildings)}): {', '.join(env.test_buildings)}",
            "",
        ]
        for name, spec in DIFFICULTY_SPECS.items():
            lines.append(
                f"  {name}: geo {spec['min_m']:.1f}–{spec['max_m']:.1f} m "
                f"LOS-blocked={spec['require_los_blocked']} open={spec.get('require_los_open')} "
                f"walls {spec.get('min_walls')}–{spec.get('max_walls')}"
            )
        lines += [
            "",
            "Action: (theta, go, stop). L_IL = masked VM(theta) + masked BCE(go) + weighted BCE(stop).",
            f"memory={'smt' if args.use_memory else 'off'}  rf_only_reward={args.rf_only_reward}",
            "PPO: freeze encoder+GO+STOP; heading+critic; RF-only R; BC = λ L_IL.",
            f"PPO lr={args.ppo_lr:g}  restore_stage_best={args.restore_stage_best}",
        ]
        for stage in stages:
            lines.append(
                f"  {stage.name}: dagger={stage.aggregations}x{stage.collect_episodes}ep "
                f"ppo={stage.ppo_steps} bc={stage.bc_coef}"
            )
        text = "\n".join(lines) + "\n"
        (self.dir / "protocol.txt").write_text(text)
        print(text, end="", flush=True)
        self.event("protocol", stages=[asdict(s) for s in stages], seed=args.seed)

    def log_eval(self, *, steps: int, phase: str, difficulty: str, by_split: dict) -> None:
        ts = time.strftime("%Y-%m-%dT%H:%M:%S")
        for split, result in by_split.items():
            for row in result["episodes"]:
                self.episode_writer.writerow({"ts": ts, "steps": steps, "phase": phase, **row})
        summary = {"ts": ts, "steps": steps, "phase": phase, "difficulty": difficulty}
        compact = {}
        for split, result in by_split.items():
            summary[f"{split}_success"] = f"{result['success']:.6f}"
            summary[f"{split}_return"] = f"{result['return']:.4f}"
            summary[f"{split}_geo_m"] = f"{result['geo_mean']:.4f}"
            summary[f"{split}_los_frac"] = f"{result['los_frac']:.4f}"
            summary[f"{split}_spl"] = f"{result['spl']:.4f}"
            compact[split] = {
                "success": result["success"], "return": result["return"],
                "spl": result["spl"], "n": len(result["episodes"]),
            }
        self.summary_writer.writerow(summary)
        self.event("eval", steps=steps, phase=phase, difficulty=difficulty, splits=compact)
