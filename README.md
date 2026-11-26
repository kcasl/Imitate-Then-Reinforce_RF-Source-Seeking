# MIMOPathFinder — v6: Action-Conditioned MIMO CSI Dynamics for RF Source Seeking

An agent must reach a hidden RF transmitter inside an unseen building
(ADWA IROS-2020 floorplans, 1 cm/px) using **only** a wideband 4×4 MIMO
channel measurement and its own ego-motion. It never sees the map, its pose,
the source, or the geodesic. v6 asks whether learning **how the channel
responds to the agent's own actions** generalizes to unseen buildings better
than learning from instantaneous CSI.

- Plan (master): [`PLAN_v6.md`](PLAN_v6.md). Every v5 failure from
  `paper/diagnostics_v5/HARD_DIAGNOSIS.md` is mapped to a concrete code change there.
- Results: [`results_v6/RESULTS.md`](results_v6/RESULTS.md), auto-generated.
  Everything v6 produces is under `results_v6/`.

## Layout

```
adwa_maps.py, rf_physics.py, adwa_env.py   simulator core (maps, reference ray tracer, spawn bands) — shared with legacy
rfdyn/                                     v6 package
  config.py        split, action space, labels, rewards, paths — the only place constants live
  methods.py       registry of experiment arms (B0–B4, P1–P4, ablations): kind, init, hyper-parameters
  runlog.py        run directory logging (train.log, events.jsonl), device
  sim/
    physics.py     numba ray tracer / BFS / wideband CFR (bit-equal to rf_physics, ~40x faster)
    env.py         RFSeekEnv: ego actions, CFR+RSS+proprio obs, AWGN, privileged teacher
    workers.py     VecEnv (step-wise workers) and pool_map (parallel scripted jobs)
  data/
    episodes.py    Episode, .npz shards, EpisodeSet (GPU training set, padded batches)
    manifests.py   E1 fixed evaluation episodes
    scripted.py    E2 DART demos + random-walk exploration
  models/
    csi.py         Φ(H): cfr / cir / aoa / angle-delay
    policy.py      RFEncoder, Dynamics g_ω, Policy (Variants A/B), save/load
  train/
    dynamics.py    E3 action-conditioned latent dynamics (EMA target + VICReg), metrics
    il.py          IL loss + ILTrainer (VAL-selected checkpoints)
    dagger.py      DAgger rounds on train envs
    ppo.py         recurrent PPO (separate actor/critic, full logging)
  eval/
    rollout.py     drive(): batched closed-loop rollouts (eval, DAgger collection, traces)
    metrics.py     per-episode summary, failure taxonomy, aggregation
    protocol.py    VAL selection, τ_stop calibration, locked TEST + SEEN evaluation
scripts/
  00_audit/audit_env.py              split leakage, determinism, action/CSI alignment
  01_data/make_data.py               manifests + demo/explore shards
  02_pretrain/pretrain_dynamics.py   E3 (action-conditioned / --agnostic)
  03_train/train.py                  any arm of rfdyn.methods (IL / DAgger / PPO) + locked eval
  04_eval/shortcut_diag.py           H2 feature shuffle/zero ΔNLL
  04_eval/render_episode_gif.py      replay one manifest episode -> GIF
  05_report/make_report.py           RESULTS.md, tables/, figs/
  run_all.py                         dependency-aware matrix runner (resumable, multi-GPU)
results_v6/   manifests/ data/ runs/<method>_s<seed>/ logs/ audit/ diagnostics/ tables/ figs/ RESULTS.md
paper/diagnostics_v5/   v5 diagnosis + v6 research plan (inputs to this revision)
legacy/v5/    archived v5 code, scripts, outputs, checkpoints, deprecated MASTER_PLAN
simple_2D/    phase-1 toy grid world
```

## Reproduce

```bash
PY=/home/robust_lab/anaconda3/envs/MIMO/bin/python      # torch, numpy, matplotlib, numba
$PY scripts/01_data/make_data.py                         # ~1 min (manifests + 0.35M rows)
$PY scripts/00_audit/audit_env.py
$PY scripts/run_all.py --gpus 0,1                        # pretrain -> IL -> DAgger -> PPO, 5 seeds; resumable
$PY scripts/04_eval/shortcut_diag.py
$PY scripts/05_report/make_report.py
```

Single run: `scripts/03_train/train.py --method P3 --seed 7` (any name in `rfdyn/methods.py`);
override hyper-parameters with `--hp rounds=2 iters=50`. Ablations: `--phi {cfr,cir,aoa,ad,cfr+ad}`,
`--reward rf_only`, `pretrain_dynamics.py --agnostic`.

## Interface (v6)

| | |
|---|---|
| Actions | STOP, FORWARD 0.3 m, TURN ±30°, TURN ±90°. All are ego-frame; no world angle anywhere |
| Observation (521) | CFR 2×4×4×16 (160 MHz, unit power, common phase removed) · RSS dB · one-hot a_{t−1} · moved fraction · bump |
| Success | STOP with geodesic ≤ 1 m, max 300 steps; SPL per Anderson et al. |
| Privileged (labels/eval only) | geodesic, BFS teacher, LOS, pose |
