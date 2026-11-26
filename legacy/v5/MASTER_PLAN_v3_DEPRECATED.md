# MASTER PLAN — ADWA RF source seeking v3

Reference: `20261028_김종원.pptx.pdf` was **not on this Linux host** (`c:\Users\sadd2\Downloads\...`). Protocol below is the 10-28 briefing as requested. Copy the PDF into `SICM/paper/` to cross-check.

Exclude exception cases at spawn (no relaxed fallback, no unsolvable teacher, no overlapping difficulty bands).

## 1. Map split (17 ADWA, 1 cm/px)

Previous: train 10 / val 2 / test 5.

| Role | Buildings | Gradients? | Notes |
|---|---|---|---|
| **train (8)** | Cantwell, Edgemere, Eudora, Greigsville, Pablo, Ribera, Sands1, Sisters1 | yes | DAgger + PPO |
| **val seen (2)** | Sands1, Sisters1 | no | overlap train → seen-map report |
| **val unseen (2)** | Sands2, Scioto1 | no | paired-floor holdout |
| **val (4)** | seen ∪ unseen | no | checkpoint selection |
| **test (7)** | Eastville, Mosquito, Scioto2, Sisters2, Swormville, Denmark, Elmira | never | +2 maps from old train |

## 2. Difficulty (disjoint; no exceptions)

| | geo | LOS | walls | extra geo−euc | detour geo/euc | teacher |
|---|---|---|---|---|---|---|
| **easy** | 2.5–5.0 m | open | **0** | ≤ 0.6 m | ≤ 1.20 | must finish |
| **modest** | 5.0–8.0 m | blocked | **≥ 1** | 1.0–3.0 m | 1.15–1.50 | must finish |
| **hard** | 8.0–14.0 m | blocked | **≥ 1** | **≥ 2.5 m** | ≥ 1.40 | must finish |

## 3. Method (v3 robustness vs v2)

v2 (done): DAgger every stage but **early gate** cut easy to 2/3 aggs and hard to 2×16 ep. PPO lr=1e-4, BC=0.5/0.4/0.3. IL+FT did **not** beat DAgger-only.

v3 (this run):

1. DAgger **no early gate** (gate=101%): easy 4×24, modest 4×24, hard **5×24**.
2. PPO: freeze encoder+STOP; heading-only; greedy STOP; **BC=1.0**; **lr=3e-5**.
3. **Val-selected checkpoint per difficulty** (`daggerbest_*`, `ftbest_*`). Next stage restores the stage best.
4. **Seeds 7, 11, 23**.
5. SPL = (geo − 1 m) / path, clipped to [0, 1] (success disc, not the source cell).

## 4. Visualization

Metre axes, 5 m scale bar, RSS (FSPL + 18 dB/wall), −90 dBm contour, teacher GIFs, **policy GIFs** (DAgger vs IL+FT, same unseen spawn).

## 5. Report

n=32 / cell, Wilson 95% CI. Teacher ceiling. DAgger-only unseen (expect low). IL+FT vs DAgger. Seen vs unseen.

## 6. Execution

1. ~~v2 train + n=16 eval~~ done.
2. SPL fix (no retrain).
3. v3 3-seed train (`outputs/v3_protocol/seed{7,11,23}`).
4. n=32 eval teacher + v2 + v3 → `outputs/v3_protocol/RESULTS.md`.
5. Policy GIFs + PPT update.
