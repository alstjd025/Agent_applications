#!/usr/bin/env python3
"""Paper figure (candidate, ATC '27 revision): Figure 1's scatter with rejection on the x axis.

  70b_rejection_vs_attainment.pdf   3.335 x 1.92 in, one column, no scaling
  70b_rejection_vs_attainment.csv   exactly the values drawn

One point per scheduler, Llama-3.1-70B x 4, the mixed one-hour trace:
  x = SLO attainment of the admitted requests: met / (arrivals - rejected), ladder95 (%)
  y = rejection rate: share of all arrivals the scheduler rejected (%)
  (axes swapped at the author's request, 2026-12-15)
The point is the mean over the repeats; the min..max of the repeats is drawn as thin bars when it
is wider than the marker. Lower right is the good corner: the admitted requests meet their SLO and
few are rejected.

Style follows Figure 1 (figure1_scripts/scatter/fig_goodput_vs_attainment.py): the paper's five-step
colour ramp, a star for FluidServe and circles for the baselines, name next to the marker, closed frame
and dotted grid.

DATA: the values of 70b_admitted_rejection.csv (written by fig_70b_admitted_rejection.py; same runs,
same scoring; vLLM from the paper's EXP-109 with unfinished requests counted as failed).

    python3 paper_figures/fig_70b_rejection_vs_attainment.py
"""
import os
import sys

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paper_style as ps  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "70b_admitted_rejection.csv")
OUT = os.path.join(HERE, "70b_rejection_vs_attainment")

# Figure 1's colours (its ARMS table) and label side
ARMS = [  # label in the source CSV, label drawn, colour, label to the left?
    ("vLLM", "vLLM", "#ffffcc", False),
    ("Llumnix SLO", "Llumnix SLO", "#a1dab4", False),
    ("PolyServe", "PolyServe", "#41b6c4", False),
    ("llm-d", "llm-d", "#b3a2c9", True),  # x near 100: label on the left
    ("FluidServe", "FluidServe", "#253494", True),
]


# label offset (points) and alignment per arm, chosen so no two labels overlap
LABEL_AT = {
    "FluidServe": (0, -9, "center", "top"),
    "llm-d": (-8, 0, "right", "center"),
    "Llumnix SLO": (-8, 0, "right", "center"),
    "PolyServe": (0, 8, "center", "bottom"),
}


def main():
    d = pd.read_csv(SRC)
    rows = []
    for src, lab, col, left in ARMS:
        a = d[(d.system == src) & (d.metric == "admitted_slo_pct")].iloc[0]
        r = d[(d.system == src) & (d.metric == "rejection_pct")].iloc[0]
        rows.append(dict(system=lab, rejection_pct=r.value, rejection_min=r.value_min, rejection_max=r.value_max,
                         admitted_slo_pct=a.value, admitted_min=a.value_min, admitted_max=a.value_max,
                         n_repeats=int(a.n_repeats), rule=a.rule, runs=a.runs))
    df = pd.DataFrame(rows)
    df.to_csv(OUT + ".csv", index=False)

    st = dict(ps.STYLE); st.update(ps.SANS)
    for k in ("font.size", "axes.labelsize", "xtick.labelsize", "ytick.labelsize"):
        st[k] = ps.STYLE[k] - 1.5
    with plt.rc_context(st):
        fig, ax = plt.subplots(figsize=(ps.COL_W, 1.92))
        fig.subplots_adjust(left=0.25, right=0.88, top=0.96, bottom=0.215)
        for (src, lab, col, left), (_, p) in zip(ARMS, df.iterrows()):
            star = lab == "FluidServe"
            if p.n_repeats > 1:
                ax.plot([p.admitted_min, p.admitted_max], [p.rejection_pct] * 2, color="#555", lw=0.6, zorder=2)
                ax.plot([p.admitted_slo_pct] * 2, [p.rejection_min, p.rejection_max], color="#555", lw=0.6, zorder=2)
            ax.scatter([p.admitted_slo_pct], [p.rejection_pct], marker="*" if star else "o",
                       s=95 * 1.44 if star else 34 * 1.44, facecolor=col, edgecolor="black", linewidths=0.7, zorder=3)
            dx, dy, ha, va = LABEL_AT.get(lab, (7, 0, "left", "center"))
            ax.annotate(lab, (p.admitted_slo_pct, p.rejection_pct), xytext=(dx, dy), textcoords="offset points",
                        ha=ha, va=va, fontsize=6.5,
                        fontweight="bold" if star else "normal", zorder=4)
        ax.set_xlim(0, 112)
        ax.set_ylim(-3, 55)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_yticks([0, 10, 20, 30, 40, 50])
        ax.set_xlabel("SLO attainment of admitted requests (%)", labelpad=1.5)
        ax.set_ylabel("Rejection rate (%)", labelpad=2)
        for side in ("left", "bottom", "top", "right"):
            ax.spines[side].set_visible(True)
        ax.grid(**ps.GRID)
        ax.set_axisbelow(True)
        fig.savefig(OUT + ".png", dpi=300)
        ps.save(fig, OUT + ".pdf")


if __name__ == "__main__":
    main()
