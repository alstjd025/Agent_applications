#!/usr/bin/env python3
"""PPT (author 2026-12-17): the two middle panels of SIM-06's sim06_scaling_4panel.pdf -- request goodput
(requests that met the SLO in the hour) and SLO attainment of admitted requests -- against the number of
instances, in the PPT style (sans-serif type, the system colours of the PPT bar figures).

SIMULATION (BLIS, deterministic, n = 1 per point), Llama-3.1-70B TP=2, 4 instances per user population.
Rule: ladder95 (swe 7 s + 75 ms/token). FluidServe is v0.62; PolyServe has swe budget 75 ms.

INPUT: results/aggregate_analysis/sim06/sim06_scaling_4panel.csv, written by
analysis_scripts/sim/fig_sim06_scaling.py. This script recomputes nothing.

    python3 paper_figures/fig_sim06_scaling_ppt.py
"""
import os
import sys

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import paper_style as ps  # noqa: E402

SRC = os.path.join(HERE, "..", "results", "aggregate_analysis", "sim06", "sim06_scaling_4panel.csv")
OUT = os.path.join(HERE, "sim06_scaling_2panel_ppt")
SIZES = [4, 8, 16, 32, 64, 128]
# same colours as fig_admitted_rejection_1x3.COLOR
COLOR = {"PolyServe": "#41b6c4", "FluidServe": "#fc9272"}
MARK = {"PolyServe": "o", "FluidServe": "s"}
PANELS = [("goodput_requests", "Goodput (req/hour)", True), ("admitted_pct", "Admitted SLO (%)", False)]


def main():
    d = pd.read_csv(SRC)
    d = d[d.plotted.astype(str) == "True"]
    st = dict(ps.STYLE); st.update(ps.SANS)
    with plt.rc_context(st):
        fig, axes = plt.subplots(1, 2, figsize=(4.2, 1.75))
        for ax, (col, ylab, kfmt) in zip(axes, PANELS):
            for pol in ("PolyServe", "FluidServe"):
                q = d[d.policy == pol].sort_values("instances")
                ax.plot(q.instances, q[col], color=COLOR[pol], lw=1.6, marker=MARK[pol], ms=4.5,
                        mec="black", mew=0.5, label=pol, zorder=3)
            ax.set_xscale("log", base=2)
            ax.set_xticks(SIZES); ax.set_xticklabels([str(s) for s in SIZES]); ax.minorticks_off()
            ax.set_xlim(3.3, 155)
            ax.set_ylabel(ylab)
            for side in ("left", "bottom", "top", "right"):
                ax.spines[side].set_visible(True)
            ax.grid(axis="y", **ps.GRID); ax.set_axisbelow(True)
            if kfmt:
                ax.set_ylim(0, 2.2e6); ax.set_yticks([0, 0.5e6, 1e6, 1.5e6, 2e6])
                ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: "0" if v == 0 else f"{v / 1e6:g}M"))
            else:
                ax.set_ylim(0, 105); ax.set_yticks([0, 25, 50, 75, 100])
        fig.text(0.54, 0.01, "Number of instances (Llama-3.1-70B, TP=2)", ha="center", va="bottom")
        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h[::-1], l[::-1], loc="upper center", ncol=2, fontsize=ps.KEY_FS, bbox_to_anchor=(0.5, 1.0),
                   frameon=False)
        fig.subplots_adjust(left=0.12, right=0.985, bottom=0.23, top=0.84, wspace=0.42)
        d[["policy", "instances", "goodput_requests", "admitted_pct", "rule", "source", "note"]].to_csv(
            OUT + ".csv", index=False, float_format="%.3f")
        fig.savefig(OUT + ".png", dpi=300)
        ps.save(fig, OUT + ".pdf")


if __name__ == "__main__":
    main()
