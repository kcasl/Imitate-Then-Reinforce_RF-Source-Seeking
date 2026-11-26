# legacy/v5 — archived (do not extend)

v2–v5 code and artefacts, frozen as of 2026-11-24 when v6 replaced them.
Diagnosis of why this protocol failed: `paper/diagnostics_v5/HARD_DIAGNOSIS.md`.

- `MASTER_PLAN_v3_DEPRECATED.md` — the discarded master plan (superseded by `/PLAN_v6.md`).
- `code/` — rfseek (v5 IL+PPO), coopseek, encoders.py (SMT), train_adwa_*.py, pddl spec, tests.
- `scripts/` — v2–v5 eval / viz / report / diag scripts (were `scripts/{eval,viz,report,diag,legacy}`).
- `outputs/`, `checkpoints/` — v2–v5 run logs, eval CSVs, GIFs, .pt files.

The simulator core (`adwa_env.py`, `adwa_maps.py`, `rf_physics.py`) stays at the repo root
and is unchanged. To run v5 code: `PYTHONPATH=legacy/v5/code:. python legacy/v5/scripts/train.py ...`.
Relative output paths inside those scripts still point at `outputs/` and `checkpoints/`.
