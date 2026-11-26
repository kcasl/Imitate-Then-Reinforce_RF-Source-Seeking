# ADWA RF source seeking — v3 results

Success % with Wilson 95% CI in brackets; `±` = std across seeds. SPL uses the shortest path to the 1 m success disc (geo − 1 m), so SPL ≤ 1.
Splits: train 8 maps · val_seen = Sands1+Sisters1 (also in train) · val_unseen = Sands2+Scioto1 · test = 7 never-seen maps · **unseen = val_unseen ∪ test**.

## easy

| method | n/cell | train | val_seen | val_unseen | test | **unseen** | SPL unseen |
|---|---|---|---|---|---|---|---|
| Teacher (map BFS, privileged) | 32 | 96.9 [84–99] | 100.0 [89–100] | 96.9 [84–99] | 93.8 [80–98] | 95.3 [87–98] | 0.83 ±0.05 |
| v2 DAgger-only (per-difficulty) | 32 | 71.9 [55–84] | 53.1 [36–69] | 62.5 [45–77] | 46.9 [31–64] | 54.7 [43–66] | 0.35 ±0.08 |
| v2 DAgger+PPO (IL+FT) | 32 | 81.2 [65–91] | 65.6 [48–80] | 65.6 [48–80] | 46.9 [31–64] | 56.2 [44–68] | 0.40 ±0.09 |

## modest

| method | n/cell | train | val_seen | val_unseen | test | **unseen** | SPL unseen |
|---|---|---|---|---|---|---|---|
| Teacher (map BFS, privileged) | 32 | 75.0 [58–87] | 71.9 [55–84] | 90.6 [76–97] | 75.0 [58–87] | 82.8 [72–90] | 0.78 ±0.09 |
| v2 DAgger-only (per-difficulty) | 32 | 25.0 [13–42] | 25.0 [13–42] | 37.5 [23–55] | 21.9 [11–39] | 29.7 [20–42] | 0.14 ±0.07 |
| v2 DAgger+PPO (IL+FT) | 32 | 31.2 [18–49] | 40.6 [26–58] | 25.0 [13–42] | 21.9 [11–39] | 23.4 [15–35] | 0.11 ±0.06 |

## hard

| method | n/cell | train | val_seen | val_unseen | test | **unseen** | SPL unseen |
|---|---|---|---|---|---|---|---|
| Teacher (map BFS, privileged) | 32 | 84.4 [68–93] | 90.6 [76–97] | 71.9 [55–84] | 65.6 [48–80] | 68.8 [57–79] | 0.66 ±0.11 |
| v2 DAgger-only (per-difficulty) | 32 | 9.4 [3–24] | 25.0 [13–42] | 12.5 [5–28] | 18.8 [9–35] | 15.6 [9–26] | 0.07 ±0.05 |
| v2 DAgger+PPO (IL+FT) | 32 | 6.2 [2–20] | 21.9 [11–39] | 28.1 [16–45] | 25.0 [13–42] | 26.6 [17–38] | 0.12 ±0.06 |

## test only, strict success (n=32)

Success now requires STOP **and** Euclidean ≤ 1 m **and** geodesic ≤ 1 m **and** a clear ray to the source.
Teacher is unchanged (already approached in LOS). Policy numbers drop where the old Euclidean-only STOP was a through-wall false success.

| method | easy test | modest test | hard test |
|---|---|---|---|
| Teacher | 93.8 [80–98] | 75.0 [58–87] | 65.6 [48–80] |
| v2 DAgger-only | 37.5 [23–55] (was 46.9) | 21.9 [11–39] | 18.8 [9–35] |
| v2 IL+FT | 43.8 [28–61] (was 46.9) | 18.8 [9–35] (was 21.9) | 15.6 [7–32] (was 25.0) |

GIFs (no P_rx contour): `outputs/v3_protocol/viz/policy_v2_{easy,modest,hard}_test.gif`

