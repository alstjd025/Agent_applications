#!/usr/bin/env python3
"""Paper figure (candidate, ATC '27 revision): Llama-3.1-70B x 4 (TP=2), the mixed one-hour trace
(`shift`, about 98,000 scored arrivals): admitted SLO attainment and rejection rate per system.

  70b_admitted_rejection.pdf   3.335 x 1.90 in, `figure`, width=\\columnwidth
  70b_admitted_rejection.csv   exactly the values drawn

For each system two adjacent bars in the system's colour: admitted SLO attainment (solid; ladder95,
rejected requests excluded from the denominator) and rejection rate (hatched; share of all arrivals
rejected). Bar height = mean over repeats, error bar = min..max; a system with one run has no bar.

Runs (all recorded; nothing re-run for this figure), scored with the dashboard's ladder95 worker at the
standard budgets (swe per-token: TTFT 7 s, 75 ms/token) by /home/nxclab/scratch/fig70b/score70.py:
  Llumnix SLO (incumbent gate, slot75inc)  EXP-168  261119_1929_exp168hr1_slot75inc_shift, 261119_2042_exp168hr2_slot75inc_shift
  PolyServe (polyservept75)                EXP-175  261122_0648_exp175hr1_polyservept75_shift, 261122_1040_exp175hr2_polyservept75_shift
  llm-d (paper version, p90)               EXP-167  261119_0834_exp167r1_llmdslot75_shift, 261119_1436_exp167r2_llmdslot75_shift
  FluidServe v0.62 (fsxdual62)             EXP-181  261212_0047_exp181hr1_fsxdual62_shift (one run)
  vLLM router (vllmcachet75)               EXP-109 (paper era, 2026-08-31/09-01, 2 runs), no revision-period run. Its run
      directories are not on this server; the per-request ladder95 verdicts of both repeats are
      (/NHNHOME/share/yhcho/nxclab_backup_1024/figure1_data/verdicts/). Author's decision 2026-12-15: requests
      still running at the end (about 52 % of arrivals) count as admitted and failed: met / (arrivals - rejected)
      over all arrivals of the run (Figure 1 of the paper used the first 59.25 min, which gives 24.3 / 24.2).
The runs come from different sessions (2026-11-19, 11-22, 12-12); the caption must say so.

    python3 paper_figures/fig_70b_admitted_rejection.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paper_style as ps  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SCORES = "/home/nxclab/scratch/fig70b/scores"
VERDICTS = "/NHNHOME/share/yhcho/nxclab_backup_1024/figure1_data/verdicts"


def load_score(run):
    """Revision runs: the rescored dashboard JSON. EXP-109 (paper era): computed from its per-request verdicts,
    unfinished requests counted as admitted and failed."""
    if "exp109" not in run:
        d = json.load(open(f"{SCORES}/{run}/score.json"))
        n_all = sum(v["n_all"] for v in d["per_class"].values())
        d["req_goodput_rps"] = d["all_arrivals"] / 100.0 * n_all / d["window_s"]
        return d
    v = pd.read_csv(f"{VERDICTS}/{run}.csv")
    n = len(v); rej = int(v.rejected.sum())
    met = int((v.ladder_ok & ~v.rejected & ~v.errored & ~v.cutoff).sum())
    # token goodput exactly as deadline_ladder_attainment.score_run: on-time tokens of every row / (rel max - rel min)
    good = float((v.n_tokens - v.n_late).sum()) / float(v.rel.max() - v.rel.min())
    span = float(v.rel.max() - v.rel.min())
    return {"admitted": 100.0 * met / (n - rej), "rejected_pct": 100.0 * rej / n, "goodput_tok_s": good,
            "req_goodput_rps": met / span}
OUT = os.path.join(HERE, "70b_admitted_rejection")

SYSTEMS = [  # label, colour key, runs
    ("Llumnix SLO", "slo", ["261119_1929_exp168hr1_slot75inc_shift", "261119_2042_exp168hr2_slot75inc_shift"]),
    ("PolyServe", "polyserve", ["261122_0648_exp175hr1_polyservept75_shift", "261122_1040_exp175hr2_polyservept75_shift"]),
    ("llm-d", "llmd", ["261119_0834_exp167r1_llmdslot75_shift", "261119_1436_exp167r2_llmdslot75_shift"]),
    ("vLLM", "vllmrouter", ["260901_2137_exp109r1_vllmcachet75_shift", "260901_2010_exp109r2_vllmcachet75_shift"]),
    ("FluidServe", "fluidserve", ["261212_0047_exp181hr1_fsxdual62_shift"]),
]


def main():
    rows = []
    for label, ck, runs in SYSTEMS:
        sc = [load_score(r) for r in runs]
        for metric, key in (("admitted_slo_pct", "admitted"), ("rejection_pct", "rejected_pct"),
                            ("goodput_tok_s", "goodput_tok_s"), ("req_goodput_rps", "req_goodput_rps")):
            v = np.array([s[key] for s in sc]) if sc else np.array([])
            rows.append(dict(system=label, metric=metric,
                             value=round(float(v.mean()), 2) if len(v) else np.nan,
                             value_min=round(float(v.min()), 2) if len(v) else np.nan,
                             value_max=round(float(v.max()), 2) if len(v) else np.nan,
                             n_repeats=len(v), rule="ladder95, standard budgets, swe per-token 7 s / 75 ms",
                             runs=" ".join(runs)))
    df = pd.DataFrame(rows)
    df.to_csv(OUT + ".csv", index=False)

    plt.rcParams.update(ps.STYLE); plt.rcParams.update(ps.SANS)
    fig, ax = plt.subplots(figsize=(ps.COL_W, 1.9))
    x = np.arange(len(SYSTEMS)); w = 0.36
    for i, (label, ck, runs) in enumerate(SYSTEMS):
        col = ps.ARM_COLOR[ck]
        if not runs:
            ax.text(i, 4, "n/a", ha="center", va="bottom", fontsize=6.5, color="#666")
            continue
        for j, (metric, hatch, fc) in enumerate((("admitted_slo_pct", None, col), ("rejection_pct", "////", "white"))):
            r = df[(df.system == label) & (df.metric == metric)].iloc[0]
            xi = i + (j - 0.5) * w
            yerr = None if r.n_repeats < 2 else [[r.value - r.value_min], [r.value_max - r.value]]
            ax.bar(xi, r.value, w, color=fc, edgecolor=col, hatch=hatch, linewidth=0.7, zorder=2)
            if yerr is not None:
                ax.errorbar(xi, r.value, yerr=yerr, fmt="none", ecolor="#222", elinewidth=0.6, capsize=1.5, zorder=3)
            ax.text(xi, r.value + 2, f"{r.value:.0f}", ha="center", va="bottom", fontsize=5.5, zorder=4)
    ax.set_xticks(x); ax.set_xticklabels([s[0].replace("Llumnix SLO", "Llumnix\nSLO") for s in SYSTEMS])
    ax.set_ylim(0, 112); ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Percent (%)")
    ax.grid(True, axis="y", **ps.GRID); ax.set_axisbelow(True)
    key = [Patch(facecolor="#777", edgecolor="#777", label="Admitted SLO attainment"),
           Patch(facecolor="white", edgecolor="#777", hatch="////", label="Rejection rate")]
    ax.legend(handles=key, loc="upper center", bbox_to_anchor=(0.5, 1.17), ncol=2, fontsize=ps.KEY_FS,
              handler_map=ps.square_handler(key), **ps.KEY_SQUARE)
    fig.tight_layout(rect=(0, 0, 1, 0.95), pad=0.2)
    fig.savefig(OUT + ".png", dpi=300)
    ps.save(fig, OUT + ".pdf")


if __name__ == "__main__":
    main()
