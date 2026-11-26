#!/usr/bin/env python3
"""Aggregate every finished run into results_v6/RESULTS.md + tables/ + figs/.

Reporting rules (PLAN_v6 §6): test = locked unseen envs; checkpoint = best_val
(VAL macro-SR); τ_stop tuned on VAL; mean ± std over seeds with seed-level
values; paired comparisons on identical manifest episodes.
"""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from rfdyn import config as C  # noqa: E402
from rfdyn.methods import METHODS  # noqa: E402

RUNS = C.RESULTS / "runs"
TAB = C.RESULTS / "tables"
FIG = C.RESULTS / "figs"
_group = lambda g: tuple(n for n, m in METHODS.items() if m.group == g)  # noqa: E731
CORE, ABL, V61 = _group("core"), _group("ablation"), _group("v6.1")
ALL = CORE + ABL + V61
LABEL = {n: m.label for n, m in METHODS.items()}
# reference categorical palette; slots assigned in each figure's fixed method order
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
CATS = ("success", "early_stop", "jam", "turn_loop", "wander")
SPL_PAIRS = (("P1", "B1"), ("P2", "B2"), ("P3", "B3"), ("P4", "B4"))


def read_csv(p):
    with open(p) as f:
        return list(csv.DictReader(f))


def load():
    runs = defaultdict(dict)
    for d in sorted(RUNS.glob("*_s*")):
        if not (d / "final.json").exists():
            continue
        method, seed = d.name.rsplit("_s", 1)
        fin = json.loads((d / "final.json").read_text())
        runs[method][int(seed)] = {
            "final": fin, "dir": d,
            "test": read_csv(d / "eval" / "test_episodes.csv"),
            "seen": read_csv(d / "eval" / "seen_episodes.csv"),
            "test_sum": json.loads((d / "eval" / "test_summary.json").read_text()),
            "prov": json.loads((d / "provenance.json").read_text()),
        }
    return runs


def ms(x):
    x = np.asarray(x, float)
    return f"{x.mean():.3f} ± {x.std(ddof=1) if len(x) > 1 else 0:.3f}"


def ci95(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return (float(x.mean()), float(x.mean()))
    t = {2: 12.71, 3: 4.30, 4: 3.18, 5: 2.78, 6: 2.57}.get(len(x), 2.0)
    h = t * x.std(ddof=1) / np.sqrt(len(x))
    return (float(x.mean() - h), float(x.mean() + h))


def sr(rows, **filt):
    rs = [r for r in rows if all(str(r[k]) == str(v) for k, v in filt.items())]
    return np.mean([int(r["success"]) for r in rs]) if rs else np.nan


def macro(rows, key="success"):
    return np.nanmean([np.mean([float(r[key]) for r in rows if r["difficulty"] == d])
                       for d in C.DIFFICULTIES])


def main_table(runs, methods):
    lines = ["| Method | seeds | test macro-SR | easy | modest | hard | macro-SPL | progress | "
             "seen macro-SR | Δgen (seen−test) | τ_stop | per-seed test macro-SR |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    data = {}
    for m in methods:
        if m not in runs:
            continue
        seeds = sorted(runs[m])
        t = [macro(runs[m][s]["test"]) for s in seeds]
        se = [macro(runs[m][s]["seen"]) for s in seeds]
        by = {d: [sr(runs[m][s]["test"], difficulty=d) for s in seeds] for d in C.DIFFICULTIES}
        spl = [macro(runs[m][s]["test"], "spl") for s in seeds]
        prog = [macro(runs[m][s]["test"], "progress") for s in seeds]
        taus = [runs[m][s]["final"]["tau_stop"] for s in seeds]
        data[m] = {"test": t, "seen": se, "by": by, "spl": spl, "prog": prog, "seeds": seeds}
        lo, hi = ci95(t)
        lines.append(f"| {LABEL.get(m, m)} | {len(seeds)} | **{ms(t)}** [{lo:.2f}, {hi:.2f}] | "
                     f"{ms(by['easy'])} | {ms(by['modest'])} | {ms(by['hard'])} | {ms(spl)} | "
                     f"{ms(prog)} | {ms(se)} | {ms(np.array(se) - np.array(t))} | "
                     f"{','.join(str(x) for x in taus)} | {', '.join(f'{x:.3f}' for x in t)} |")
    return "\n".join(lines), data


def paired(runs, a, b, key="success"):
    """Episode-level paired difference on identical manifest episodes (seed-matched)."""
    seeds = sorted(set(runs.get(a, {})) & set(runs.get(b, {})))
    if not seeds:
        return None
    diffs = [macro(runs[a][s]["test"], key) - macro(runs[b][s]["test"], key) for s in seeds]
    # bootstrap over episodes: per-episode success averaged over seeds
    ids = [r["episode_id"] for r in runs[a][seeds[0]]["test"]]
    def per_ep(m):
        acc = defaultdict(list)
        for s in seeds:
            for r in runs[m][s]["test"]:
                acc[r["episode_id"]].append(float(r[key]))
        return np.array([np.mean(acc[i]) for i in ids])
    d = per_ep(a) - per_ep(b)
    rng = np.random.default_rng(0)
    boots = [d[rng.integers(len(d), size=len(d))].mean() for _ in range(2000)]
    return {"seeds": seeds, "per_seed_diff": diffs, "wins": int(sum(x > 0 for x in diffs)),
            "pooled_diff": float(d.mean()), "boot_ci": (float(np.percentile(boots, 2.5)),
                                                       float(np.percentile(boots, 97.5)))}


def failure_table(runs, methods):
    lines = ["| Method | " + " | ".join(CATS) + " | early-STOP remaining geo (median m) | "
             "collisions/ep | recovery after collision |",
             "|---|" + "---|" * (len(CATS) + 3)]
    frac = {}
    for m in methods:
        if m not in runs:
            continue
        rows = [r for s in runs[m] for r in runs[m][s]["test"]]
        n = len(rows)
        f = {c: sum(r["category"] == c for r in rows) / n for c in CATS}
        frac[m] = f
        es = [float(r["stop_remaining_m"]) for r in rows if r["category"] == "early_stop"]
        rec = [float(r["recovery_rate"]) for r in rows if r["recovery_rate"] not in ("", None)]
        lines.append(f"| {LABEL.get(m, m)} | " + " | ".join(f"{f[c]:.3f}" for c in CATS)
                     + f" | {np.median(es) if es else float('nan'):.2f} | "
                     f"{np.mean([int(r['collisions']) for r in rows]):.1f} | "
                     f"{np.mean(rec) if rec else float('nan'):.2f} |")
    return "\n".join(lines), frac


def breakdown_table(runs, methods, key, values):
    head = "| Method | " + " | ".join(str(v) for v in values) + " |"
    lines = [head, "|---|" + "---|" * len(values)]
    for m in methods:
        if m not in runs:
            continue
        cells = []
        for v in values:
            x = [sr(runs[m][s]["test"], **{key: v}) for s in runs[m]]
            cells.append(f"{np.nanmean(x):.2f}")
        lines.append(f"| {LABEL.get(m, m)} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def dynamics_table():
    lines = ["| Pretrain | seeds | val-env pred/copy ↓ | val shuffled-action pred/copy | "
             "train pred/copy | latent std | eff. rank | FORWARD | TURN30 | TURN90 | LOS | NLOS |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for cond in ("actcond", "agnostic"):
        ms_ = [json.loads(p.read_text()) for p in sorted(RUNS.glob(f"pretrain_{cond}_cfr_s*/dynamics_metrics.json"))]
        if not ms_:
            continue
        g = lambda f: ms([f(m) for m in ms_])  # noqa: E731
        lines.append(
            f"| {cond} | {len(ms_)} | {g(lambda m: m['val_env']['pred_over_copy'])} | "
            f"{g(lambda m: m['val_env']['pred_over_copy_shuffled_action'])} | "
            f"{g(lambda m: m['train']['pred_over_copy'])} | {g(lambda m: m['val_env']['latent_std_mean'])} | "
            f"{g(lambda m: m['val_env']['latent_eff_rank'])} | "
            f"{g(lambda m: m['val_env']['by_action']['FORWARD'])} | "
            f"{g(lambda m: (m['val_env']['by_action']['TURN_L30'] + m['val_env']['by_action']['TURN_R30']) / 2)} | "
            f"{g(lambda m: (m['val_env']['by_action']['TURN_L90'] + m['val_env']['by_action']['TURN_R90']) / 2)} | "
            f"{g(lambda m: m['val_env']['los'])} | {g(lambda m: m['val_env']['nlos'])} |")
    return "\n".join(lines)


def shortcut_table():
    p = C.RESULTS / "diagnostics" / "shortcut.json"
    if not p.exists():
        return "_not run_"
    s = json.loads(p.read_text())["summary"]
    lines = ["| Method | seeds | move NLL | Δmove shuffle cfr | Δmove shuffle prev_action | "
             "Δmove shuffle motion | Δstop shuffle cfr | Δstop shuffle rss | Δstop zero rss |",
             "|---|---|---|---|---|---|---|---|---|"]
    for m in ALL:
        if m not in s:
            continue
        r = s[m]
        f = lambda k: f"{r[k][0]:+.3f}"  # noqa: E731
        lines.append(f"| {LABEL.get(m, m)} | {r['n_seeds']} | {r['move_nll'][0]:.3f} | "
                     f"{f('shuffle_cfr_dmove')} | {f('shuffle_prev_action_dmove')} | "
                     f"{f('shuffle_motion_dmove')} | {f('shuffle_cfr_dstop')} | "
                     f"{f('shuffle_rss_dstop')} | {f('zero_rss_dstop')} |")
    return "\n".join(lines)


def ppo_table(runs):
    lines = ["| Run | env steps | final entropy | KL to IL anchor | actor grad-norm (pre-clip) | "
             "critic grad-norm | explained var | final train SR |", "|---|---|---|---|---|---|---|---|"]
    for m in [n for n in ALL if METHODS[n].kind == "ppo"]:
        for s in sorted(runs.get(m, {})):
            ev = [json.loads(l) for l in open(runs[m][s]["dir"] / "events.jsonl") if '"ppo"' in l]
            if not ev:
                continue
            last = ev[-10:]
            g = lambda k: np.nanmean([e[k] for e in last if e.get(k) is not None] or [np.nan])  # noqa: E731
            lines.append(f"| {m}_s{s} | {ev[-1]['env_steps']:,} | {g('ent'):.3f} | {g('kl_anchor'):.3f} | "
                         f"{g('gn_a'):.3f} | {g('gn_c'):.3f} | {g('explained_var'):.3f} | {g('train_sr'):.3f} |")
    return "\n".join(lines)


# ------------------------------------------------------------------- figures
def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def fig_sr(data, methods, path):
    ms_ = [m for m in methods if m in data]
    groups = list(C.DIFFICULTIES) + ["macro"]
    fig, ax = plt.subplots(figsize=(8.5, 4.2), dpi=160)
    w = 0.8 / max(len(ms_), 1)
    for i, m in enumerate(ms_):
        vals = [data[m]["by"][d] for d in C.DIFFICULTIES] + [data[m]["test"]]
        mean = [np.mean(v) for v in vals]
        sd = [np.std(v, ddof=1) if len(v) > 1 else 0 for v in vals]
        x = np.arange(len(groups)) + (i - (len(ms_) - 1) / 2) * w
        ax.bar(x, mean, w * 0.92, color=PALETTE[i], label=LABEL[m], zorder=2)
        ax.errorbar(x, mean, yerr=sd, fmt="none", ecolor=INK2, elinewidth=1, capsize=2, zorder=3)
        if groups[-1] == "macro":
            ax.text(x[-1], mean[-1] + sd[-1] + 0.02, f"{mean[-1]:.2f}", ha="center",
                    fontsize=8, color=INK)
    ax.set_xticks(np.arange(len(groups)), ["easy", "modest", "hard", "macro"])
    ax.set_ylabel("Test success rate (unseen envs)", color=INK2, fontsize=9)
    ax.set_ylim(0, 1)
    ax.set_title("Unseen-environment success, mean ± std over seeds", color=INK, fontsize=11, loc="left")
    _style(ax)
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_failures(frac, methods, path):
    ms_ = [m for m in methods if m in frac]
    cat_color = {"success": "#2a78d6", "early_stop": "#eb6834", "jam": "#e87ba4",
                 "turn_loop": "#eda100", "wander": "#6250d6"}
    fig, ax = plt.subplots(figsize=(8.5, 0.6 * len(ms_) + 1.4), dpi=160)
    for i, m in enumerate(ms_):
        left = 0
        for c in CATS:
            v = frac[m][c]
            ax.barh(i, v, left=left, color=cat_color[c], edgecolor="white", linewidth=2,
                    label=c if i == 0 else None)
            if v > 0.06:
                ax.text(left + v / 2, i, f"{v:.2f}", ha="center", va="center", fontsize=8, color="white")
            left += v
    ax.set_yticks(range(len(ms_)), [LABEL[m] for m in ms_], fontsize=9, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("Fraction of test episodes", color=INK2, fontsize=9)
    ax.set_title("Outcome taxonomy on unseen envs (all seeds pooled)", color=INK, fontsize=11, loc="left")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.25))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_curves(runs, methods, path):
    fig, ax = plt.subplots(figsize=(8.5, 3.8), dpi=160)
    for i, m in enumerate(methods):
        if m not in runs or METHODS[m].kind != "il":
            continue
        curves = []
        for s in runs[m]:
            ev = [json.loads(l) for l in open(runs[m][s]["dir"] / "events.jsonl") if '"val"' in l]
            curves.append([(e["step"], e["macro_sr"]) for e in ev])
        L = min(len(c) for c in curves)
        x = [c[0] for c in curves[0][:L]]
        y = np.array([[c[1] for c in cv[:L]] for cv in curves])
        ax.plot(x, y.mean(0), color=PALETTE[i], lw=2, label=LABEL[m])
        ax.fill_between(x, y.min(0), y.max(0), color=PALETTE[i], alpha=0.15, lw=0)
        ax.text(x[-1], y.mean(0)[-1], f" {LABEL[m].split()[0]}", color=INK, fontsize=8, va="center")
    ax.set_xlabel("IL gradient steps", color=INK2, fontsize=9)
    ax.set_ylabel("VAL macro-SR (closed loop)", color=INK2, fontsize=9)
    ax.set_ylim(0, 1)
    ax.set_title("IL learning curves on validation envs (mean, min–max over seeds)", color=INK,
                 fontsize=11, loc="left")
    _style(ax)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    TAB.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    runs = load()
    core_md, data = main_table(runs, CORE)
    abl_md, data_abl = main_table(runs, ("P1",) + ABL + ("B1",))
    v61_md, data_v61 = main_table(runs, ("B1", "B3", "B4", "P1-cand", "P3", "P4"))
    fail_md, frac = failure_table(runs, ALL)
    diff_md = breakdown_table(runs, ALL, "difficulty", C.DIFFICULTIES)
    los_md = breakdown_table(runs, ALL, "los_blocked", (0, 1))
    bld_md = breakdown_table(runs, ALL, "building", C.TEST_ENVS)
    pairs = {f"{a} vs {b}": paired(runs, a, b) for a, b in
             (("P1", "B1"), ("P1", "B2"), ("P1", "B0"), ("B2", "B1"), ("P1", "P1-agnostic"),
              ("P1-cand", "P1"), ("P2", "P1"), ("B3", "B1"), ("P3", "P1-cand"), ("P3", "B3"),
              ("P4", "B4"), ("P4", "P2"), ("P4", "P3"), ("B4", "B3"), ("B4", "B2"))}
    spl_pairs = {f"{a} vs {b}": paired(runs, a, b, "spl") for a, b in SPL_PAIRS}

    def _pair_table(pp, metric):
        out = [f"| Comparison | seeds | per-seed Δ macro-{metric} | wins | pooled episode Δ {metric} | 95% bootstrap CI |",
               "|---|---|---|---|---|---|"]
        for k, v in pp.items():
            if v:
                out.append(f"| {k} | {len(v['seeds'])} | {', '.join(f'{x:+.3f}' for x in v['per_seed_diff'])} | "
                           f"{v['wins']}/{len(v['seeds'])} | {v['pooled_diff']:+.3f} | "
                           f"[{v['boot_ci'][0]:+.3f}, {v['boot_ci'][1]:+.3f}] |")
        return out
    pair_lines = _pair_table(pairs, "SR")
    spl_lines = _pair_table(spl_pairs, "SPL")
    fig_sr(data, CORE, FIG / "fig1_test_sr_core.png")
    fig_sr({**data_abl}, ("B1", "P1") + ABL, FIG / "fig2_test_sr_ablations.png")
    fig_failures(frac, ALL, FIG / "fig3_failure_taxonomy.png")
    if data_v61:
        fig_sr(data_v61, ("B1", "B3", "B4", "P1-cand", "P3", "P4"), FIG / "fig5_test_sr_v61.png")
    fig_curves(runs, ("B1", "P1", "P1-agnostic", "P1-cand"), FIG / "fig4_il_val_curves.png")
    audit = json.loads((C.RESULTS / "audit" / "audit.json").read_text()) if (C.RESULTS / "audit" / "audit.json").exists() else {}
    prov = json.loads((C.RESULTS / "data" / "provenance.json").read_text())
    params = {m: runs[m][min(runs[m])]["prov"].get("params_total") or runs[m][min(runs[m])]["prov"].get("params_actor")
              for m in runs}
    sections = {
        "core": core_md, "ablation": abl_md, "v61": v61_md, "paired": "\n".join(pair_lines), "failures": fail_md,
        "difficulty": diff_md, "los": los_md, "building": bld_md, "dynamics": dynamics_table(),
        "shortcut": shortcut_table(), "ppo": ppo_table(runs),
    }
    for k, v in sections.items():
        (TAB / f"{k}.md").write_text(v + "\n")
    (TAB / "paired.json").write_text(json.dumps(pairs, indent=1))
    (TAB / "paired_spl.md").write_text("\n".join(spl_lines) + "\n")
    (TAB / "paired_spl.json").write_text(json.dumps(spl_pairs, indent=1))
    md = f"""# v6 Results — Action-Conditioned CSI Dynamics + IL

_Auto-generated by `scripts/05_report/make_report.py`. Do not edit by hand._

**Protocol.** Env-level split (train {len(C.TRAIN_ENVS)} / val {len(C.VAL_ENVS)} / test {len(C.TEST_ENVS)} buildings,
paired floors kept together; audit: {audit.get('split', {}).get('disjoint')}/{audit.get('split', {}).get('pairs_same_split')}).
Test = {prov.get('manifest_test')} fixed episodes (50 per building×difficulty) on **unseen** buildings, identical
for every method/seed; seen = {prov.get('manifest_train')} fresh spawns on training buildings.
Checkpoint = best closed-loop VAL macro-SR ({prov.get('manifest_val')} episodes); τ_stop tuned on VAL only.
Expert labels: training buildings only ({prov['demo_train']['episodes']} DART demos, {prov['demo_train']['rows']:,} rows).
Dynamics pretraining (P1/A2 only): + {prov['explore_train']['episodes']} unlabeled exploration episodes on training buildings.
macro-SR = mean of easy/modest/hard SR. Parameters: {json.dumps(params)}.

## 1. Core comparison (test, unseen environments)
{core_md}

![core](figs/fig1_test_sr_core.png)

## 2. Paired comparisons (same episodes, seed-matched)
{chr(10).join(pair_lines)}

### 2b. Paired SPL (path efficiency; SPL = 0 on failed episodes)
{chr(10).join(spl_lines)}

## 3. Mechanism ablations
{abl_md}

![abl](figs/fig2_test_sr_ablations.png)

## 3b. v6.1 — DAgger (train envs) and longer RL FT, applied to both families
{v61_md}

![v61](figs/fig5_test_sr_v61.png)

## 4. Failure taxonomy (test)
{fail_md}

![fail](figs/fig3_failure_taxonomy.png)

### SR by difficulty
{diff_md}

### SR by spawn LOS (0 = clear LOS, 1 = blocked)
{los_md}

### SR by test building
{bld_md}

## 5. Dynamics pretraining (E3) — latent 1-step error ÷ copy-baseline error, unseen val envs
{dynamics_table()}

## 6. Shortcut audit (H2) — Δ NLL on val-env demos when a feature group is shuffled
{sections['shortcut']}

v5 reference: shuffling `prev_action` raised heading NLL by +3.35 while CSI ≈ 0.

## 7. RL diagnostics (last 10 PPO iterations)
{sections['ppo']}

![curves](figs/fig4_il_val_curves.png)
"""
    (C.RESULTS / "RESULTS.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
