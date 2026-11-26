# ADWA v2 results (n=16 / cell)

Splits: **train** 8 maps (seen) · **val_seen** Sands1+Sisters1 (overlap) · **val_unseen** Sands2+Scioto1 · **test** 7 maps (never in train/selection).

Difficulty is disjoint: easy = LOS, 0 walls, 2.5–5.0 m; modest = NLOS, ≥1 wall, 5.0–8.0 m; hard = NLOS, ≥1 wall, 8.0–14.0 m, extra ≥ 2.5 m.

Headline: **DAgger-only unseen success is low** on modest/hard (val_unseen + test). Teacher (map BFS) is the privileged ceiling.

## teacher
| diff | metric | train | val_seen | val_unseen | test |
|---|---|---|---|---|---|
| easy | Success | 87.5% | 100.0% | 100.0% | 93.8% |
| easy | SPL | 1.09 | 1.26 | 1.28 | 1.20 |
| modest | Success | 87.5% | 93.8% | 100.0% | 62.5% |
| modest | SPL | 0.98 | 1.06 | 1.12 | 0.72 |
| hard | Success | 87.5% | 87.5% | 75.0% | 62.5% |
| hard | SPL | 0.92 | 0.94 | 0.80 | 0.67 |

## dagger_easy
| diff | metric | train | val_seen | val_unseen | test |
|---|---|---|---|---|---|
| easy | Success | 62.5% | 50.0% | 50.0% | 43.8% |
| easy | SPL | 0.67 | 0.41 | 0.46 | 0.42 |
| modest | Success | 12.5% | 0.0% | 25.0% | 18.8% |
| modest | SPL | 0.07 | 0.00 | 0.29 | 0.13 |
| hard | Success | 0.0% | 0.0% | 6.2% | 6.2% |
| hard | SPL | 0.00 | 0.00 | 0.02 | 0.07 |

## dagger_modest
| diff | metric | train | val_seen | val_unseen | test |
|---|---|---|---|---|---|
| modest | Success | 37.5% | 25.0% | 31.2% | 25.0% |
| modest | SPL | 0.22 | 0.19 | 0.34 | 0.19 |

## dagger_hard
| diff | metric | train | val_seen | val_unseen | test |
|---|---|---|---|---|---|
| hard | Success | 6.2% | 12.5% | 6.2% | 25.0% |
| hard | SPL | 0.03 | 0.07 | 0.03 | 0.15 |

## ilft_easy
| diff | metric | train | val_seen | val_unseen | test |
|---|---|---|---|---|---|
| easy | Success | 62.5% | 56.2% | 37.5% | 31.2% |
| easy | SPL | 0.45 | 0.60 | 0.31 | 0.24 |

## ilft_modest
| diff | metric | train | val_seen | val_unseen | test |
|---|---|---|---|---|---|
| modest | Success | 31.2% | 18.8% | 25.0% | 31.2% |
| modest | SPL | 0.31 | 0.09 | 0.09 | 0.18 |

## ilft_hard
| diff | metric | train | val_seen | val_unseen | test |
|---|---|---|---|---|---|
| hard | Success | 0.0% | 18.8% | 18.8% | 6.2% |
| hard | SPL | 0.00 | 0.08 | 0.13 | 0.07 |

