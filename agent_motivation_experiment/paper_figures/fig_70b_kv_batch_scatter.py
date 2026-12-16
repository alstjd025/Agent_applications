#!/usr/bin/env python3
"""Paper figure (candidate, ATC '27 revision): cluster KV-cache occupancy P50 vs cluster batch size P50.

  70b_kv_batch_scatter.pdf   3.335 x 1.92 in, one column, no scaling
  70b_kv_batch_scatter.csv   one row per run, plus the per-system mean that is drawn

Llama-3.1-70B x 4 (TP=2), the mixed one-hour trace, the runs of 70b_admitted_rejection.pdf.
One point per system at the mean over its repeats (thin bars span the repeats).

PROCESSING: the same as the paper's Figure 16 (fig_kv_batch_attain.py, whose engine_samples() is
imported here, so the two cannot drift apart):
  - each engine's `vllm:kv_cache_usage_perc` and `vllm:num_requests_running` (1 s scrapes in
    server_metrics/engine_<port>.jsonl), put on whole seconds (last value in each second); a second
    enters only when all four engines reported in it;
  - per second, cluster KV = mean of the four percentages (equal pools: used blocks over total
    capacity), cluster batch = the four engines' running requests added;
  - the median over the seconds of the analysis window: 60 s after the first arrival to 20 s
    before the last.

vLLM is not drawn: its only 70B runs (the paper's EXP-109) have no run directory on this server,
so no engine gauges.

    python3 paper_figures/fig_70b_kv_batch_scatter.py
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import paper_style as ps  # noqa: E402
from fig_kv_batch_attain import engine_samples, PORTS, WARMUP_S, DRAIN_S  # noqa: E402

OUT = os.path.join(HERE, "70b_kv_batch_scatter")
# Figure 1's colours; star for FluidServe
SYSTEMS = [
    ("Llumnix SLO", "#a1dab4", ["261119_1929_exp168hr1_slot75inc_shift", "261119_2042_exp168hr2_slot75inc_shift"]),
    ("PolyServe", "#41b6c4", ["261122_0648_exp175hr1_polyservept75_shift", "261122_1040_exp175hr2_polyservept75_shift"]),
    ("llm-d", "#b3a2c9", ["261119_0834_exp167r1_llmdslot75_shift", "261119_1436_exp167r2_llmdslot75_shift"]),
    ("FluidServe", "#253494", ["261212_0047_exp181hr1_fsxdual62_shift"]),
]
LABEL_AT = {  # offset (points), alignment
    "Llumnix SLO": (0, -9, "center", "top"),
    "PolyServe": (7, 0, "left", "center"),
    "llm-d": (7, 0, "left", "center"),
    "FluidServe": (-9, 0, "right", "center"),
}


def fleet_p50(run):
    rd = os.path.join(ROOT, "results", run)
    m = pd.read_csv(os.path.join(rd, "metrics.csv"), usecols=["agent", "start_time"], low_memory=False)
    m = m[m["agent"] != "job_summary"]
    st = pd.to_numeric(m["start_time"], errors="coerce").dropna()
    lo, hi = st.min() + WARMUP_S, st.max() - DRAIN_S
    kv_s, rq_s = [], []
    for p in PORTS:
        kv, rq, sec = engine_samples(rd, p, lo, hi)
        d = pd.DataFrame({"s": sec.astype(int), "kv": kv, "rq": rq}).groupby("s").last()
        kv_s.append(d["kv"].rename(p)); rq_s.append(d["rq"].rename(p))
    kvm = pd.concat(kv_s, axis=1, join="inner"); rqm = pd.concat(rq_s, axis=1, join="inner")
    kv_all = kvm.sum(axis=1).to_numpy() / len(PORTS)
    run_all = rqm.sum(axis=1).to_numpy()
    return dict(run=run, kv_p50=float(np.median(kv_all)), batch_p50=float(np.median(run_all)),
                seconds=int(len(kv_all)), window_s=float(hi - lo))


def main():
    rows = []
    for lab, col, runs in SYSTEMS:
        for r in runs:
            rows.append(dict(system=lab, **fleet_p50(r)))
    per_run = pd.DataFrame(rows)
    agg = per_run.groupby("system", sort=False).agg(kv_p50=("kv_p50", "mean"), kv_min=("kv_p50", "min"),
                                                     kv_max=("kv_p50", "max"), batch_p50=("batch_p50", "mean"),
                                                     batch_min=("batch_p50", "min"), batch_max=("batch_p50", "max"),
                                                     n_repeats=("run", "count")).reset_index()
    pd.concat([per_run.assign(row="run"), agg.assign(row="system mean (drawn)")], ignore_index=True) \
        .round(3).to_csv(OUT + ".csv", index=False)
    print(per_run.round(2).to_string(index=False)); print(agg.round(2).to_string(index=False))

    st = dict(ps.STYLE); st.update(ps.SANS)
    for k in ("font.size", "axes.labelsize", "xtick.labelsize", "ytick.labelsize"):
        st[k] = ps.STYLE[k] - 1.5
    with plt.rc_context(st):
        fig, ax = plt.subplots(figsize=(ps.COL_W, 1.92))
        fig.subplots_adjust(left=0.2, right=0.9, top=0.96, bottom=0.215)
        for lab, col, runs in SYSTEMS:
            a = agg[agg.system == lab].iloc[0]
            star = lab == "FluidServe"
            if a.n_repeats > 1:
                ax.plot([a.kv_min, a.kv_max], [a.batch_p50] * 2, color="#555", lw=0.6, zorder=2)
                ax.plot([a.kv_p50] * 2, [a.batch_min, a.batch_max], color="#555", lw=0.6, zorder=2)
            ax.scatter([a.kv_p50], [a.batch_p50], marker="*" if star else "o", s=95 * 1.44 if star else 34 * 1.44,
                       facecolor=col, edgecolor="black", linewidths=0.7, zorder=3)
            dx, dy, ha, va = LABEL_AT[lab]
            ax.annotate(lab, (a.kv_p50, a.batch_p50), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va,
                        fontsize=6.5, fontweight="bold" if star else "normal", zorder=4)
        ax.set_xlim(0, 100)
        ax.set_ylim(0, max(800, float(agg.batch_max.max()) * 1.15))
        ax.set_xlabel("Cluster KV-cache occupancy P50 (%)", labelpad=1.5)
        ax.set_ylabel("Cluster batch size P50\n(running requests)", labelpad=2, linespacing=1.15)
        for side in ("left", "bottom", "top", "right"):
            ax.spines[side].set_visible(True)
        ax.grid(**ps.GRID); ax.set_axisbelow(True)
        fig.savefig(OUT + ".png", dpi=300)
        ps.save(fig, OUT + ".pdf")


if __name__ == "__main__":
    main()
