#!/usr/bin/env python3
"""PPT/paper candidate: goodput normalised to FluidServe in each environment vs rejection rate,
70B x 4, 8B x 8 standard budget and 8B x 8 half budget on one plot.

  combined_norm_token_goodput_vs_rejection.{pdf,png}
  combined_norm_request_goodput_vs_rejection.{pdf,png}
  combined_norm_goodput.csv

y = goodput / FluidServe's goodput in the same environment (FluidServe = 1 by construction); x = rejection
rate (%), both axes from 0 at the lower left. Token goodput = on-time output tokens per second (ladder95);
request goodput = requests that met their SLO per second, both over the scored arrival span. Shape =
system, colour = environment, hollow = simulation (as in combined_rejection_vs_attainment).

Why normalised: the two fleets differ about sevenfold in absolute goodput, and attainment is capped at
100 %, so neither shows how far below FluidServe a baseline sits. The normalisation is the author's
choice (2026-12-15); the absolute values are in the CSV.

    python3 paper_figures/fig_combined_normalized_goodput.py
"""
import os
import sys

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import paper_style as ps  # noqa: E402
import fig_8b_admitted_rejection as f8  # noqa: E402
from fig_combined_rejection_vs_attainment import MARKER, SIZE, ENV  # noqa: E402


def points():
    rows = []
    d = pd.read_csv(os.path.join(HERE, "70b_admitted_rejection.csv"))
    pick = lambda t, lab, m: t[(t.system == lab) & (t.metric == m)]
    for lab in MARKER:
        a = pick(d, lab, "rejection_pct")
        if len(a) and a.n_repeats.iloc[0] > 0:
            rows.append(dict(env=ENV[0][0], system=lab, source="measured", rejection=a.value.iloc[0],
                             tok=pick(d, lab, "goodput_tok_s").value.iloc[0],
                             req=pick(d, lab, "req_goodput_rps").value.iloc[0], n=int(a.n_repeats.iloc[0])))
    for env, b in ((ENV[1][0], "std"), (ENV[2][0], "half")):
        t = f8.table(b)
        for lab in MARKER:
            a = pick(t, lab, "rejection_pct").iloc[0]
            if a.n_repeats > 0:
                rows.append(dict(env=env, system=lab, source=a.source, rejection=a.value,
                                 tok=pick(t, lab, "goodput_tok_s").value.iloc[0],
                                 req=pick(t, lab, "req_goodput_rps").value.iloc[0], n=int(a.n_repeats)))
    df = pd.DataFrame(rows)
    for c in ("tok", "req"):
        ref = df[df.system == "FluidServe"].set_index("env")[c]
        df[c + "_norm"] = df.apply(lambda r: r[c] / ref[r.env], axis=1)
    return df


def draw(df, col_norm, out, ylabel, swap=False):
    col = dict(ENV)
    st = dict(ps.STYLE); st.update(ps.SANS)
    for k in ("font.size", "axes.labelsize", "xtick.labelsize", "ytick.labelsize"):
        st[k] = ps.STYLE[k] - 1.5
    with plt.rc_context(st):
        fig, ax = plt.subplots(figsize=(ps.COL_W, 2.3))
        fig.subplots_adjust(left=0.14, right=0.97, top=0.97, bottom=0.32)
        (ax.axvline if swap else ax.axhline)(1.0, color="#999", lw=0.6, ls="--", zorder=1)
        for _, p in df.iterrows():
            mk = MARKER[p.system]; c = col[p.env]; sim = p.source == "sim"
            xy = ([p[col_norm]], [p.rejection]) if swap else ([p.rejection], [p[col_norm]])
            ax.scatter(*xy, marker=mk, s=SIZE[mk], zorder=3,
                       facecolor="white" if sim else c, edgecolor=c if sim else "black",
                       linewidths=1.1 if sim else 0.5)
        if swap:  # x = normalised goodput, y = rejection rate (author 2026-12-15)
            ax.set_xlim(0, 1.12); ax.set_ylim(-3, 78)
            ax.set_xlabel(ylabel.replace("\n", " "), labelpad=1.5)
            ax.set_ylabel("Rejection rate (%)", labelpad=2)
        else:
            ax.set_xlim(-3, 78); ax.set_ylim(0, 1.12)
            ax.set_xlabel("Rejection rate (%)", labelpad=1.5)
            ax.set_ylabel(ylabel, labelpad=2, linespacing=1.15)
        for side in ("left", "bottom", "top", "right"):
            ax.spines[side].set_visible(True)
        ax.grid(**ps.GRID); ax.set_axisbelow(True)
        sys_keys = [Line2D([], [], marker=MARKER[s], ls="", color="#555", markeredgecolor="black",
                           markersize=6.5 if MARKER[s] == "*" else 4.5, label=s) for s in MARKER]
        env_keys = [Line2D([], [], marker="s", ls="", color=c, markersize=4.5, label=e) for e, c in ENV]
        env_keys.append(Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor="#555",
                               markersize=4.5, label="hollow = simulation"))
        fig.legend(handles=sys_keys, loc="lower left", bbox_to_anchor=(0.02, 0.0), ncol=3, fontsize=6,
                   frameon=False, handletextpad=0.2, columnspacing=0.8)
        fig.legend(handles=env_keys, loc="lower right", bbox_to_anchor=(0.99, 0.0), ncol=1, fontsize=6,
                   frameon=False, handletextpad=0.2, labelspacing=0.25)
        fig.savefig(out + ".png", dpi=300)
        ps.save(fig, out + ".pdf")


def main():
    df = points()
    df.round(4).to_csv(os.path.join(HERE, "combined_norm_goodput.csv"), index=False)
    print(df.round(3).to_string(index=False))
    draw(df, "tok_norm", os.path.join(HERE, "combined_norm_token_goodput_vs_rejection"),
         "Token goodput\n(normalised to FluidServe)")
    draw(df, "req_norm", os.path.join(HERE, "combined_norm_request_goodput_vs_rejection"),
         "Request goodput\n(normalised to FluidServe)")
    draw(df, "req_norm", os.path.join(HERE, "combined_rejection_vs_norm_request_goodput"),
         "Request goodput\n(normalised to FluidServe)", swap=True)


if __name__ == "__main__":
    main()
