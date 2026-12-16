#!/usr/bin/env python3
"""Paper/PPT figures (candidate): Llama-3.1-8B x 8 (TP=1), the 6.2x mixed hour trace (shift62),
standard and half budgets: admitted SLO attainment and rejection rate per system, as bars (same
layout as 70b_admitted_rejection) and as the Figure 1-style scatter (x admitted, y rejection).

  8b_{std,half}_admitted_rejection.{pdf,png,csv}
  8b_{std,half}_rejection_vs_attainment.{pdf,png,csv}

Sources (ladder95; standard: swe per-token 7 s / 75 ms; half: chat 2.5 s / 25 ms, deepresearch
5 s / 50 ms, swe 3.5 s / 38 ms). A system without data is drawn as n/a.
  measured runs  scored by /home/nxclab/scratch/exp176/score.py -> /home/nxclab/scratch/exp176/scores/<run>/score.json
  simulations    SIM-19 (deterministic, one run), scored by the same dashboard worker at the budgets
                 (/home/nxclab/scratch/fig70b/score_any.py) -> /home/nxclab/scratch/simreplay/sim19/dash_*/score.json
  Llumnix SLO is simulation at both budgets (author's decision 2026-12-15: the measured 8B run was invalid,
  the scheduler averaged 899 ms per decision). llm-d half budget is measured (EXP-183d, one run).
  FluidServe is v0.61 (no v0.62 run on 8B; v0.62 differs only in resetting an empty instance's threshold).
  vLLM standard: EXP-183c r3 (one run), client-side connection failures counted as failed requests; half pending.

    python3 paper_figures/fig_8b_admitted_rejection.py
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

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import paper_style as ps  # noqa: E402

SC = "/home/nxclab/scratch/exp176/scores"
SIM = "/home/nxclab/scratch/simreplay/sim19"
M = lambda r: ("measured", f"{SC}/{r}/score.json")
S = lambda f: ("sim", f"{SIM}/{f}/score.json")

CONFIG = {
    "std": [
        ("Llumnix SLO", "slo", [S("dash_slot_std")]),
        ("PolyServe", "polyserve", [M("261121_2246_exp174hr1_polyservept75_shift62"), M("261122_0242_exp174hr2_polyservept75_shift62")]),
        ("llm-d", "llmd", [M("261215_0023_exp183r1_llmdslot75_shift62")]),
        # EXP-183c r3; 58.7 % of arrivals ended as client connection exhausted (no admission control, the queue
        # grew from minute 20); counted as failed, as the author decided for the 70B vLLM's unfinished requests
        ("vLLM", "vllmrouter", [M("261215_0426_exp183r3_vllmcachet75_shift62")]),
        ("FluidServe", "fluidserve", [M("261123_1907_exp178hr1_fsxdual_shift62"), M("261123_2017_exp178hr2_fsxdual_shift62")]),
    ],
    "half": [
        ("Llumnix SLO", "slo", [S("dash_slot_half")]),
        ("PolyServe", "polyserve", [M("261122_1804_exp176hr1_polyservept75_shift62h"), M("261122_2150_exp176hr2_polyservept75_shift62h")]),
        ("llm-d", "llmd", [M("261215_0716_exp183r1_llmdslot75_shift62h")]),  # EXP-183d, measured once
        # EXP-183d r3; 59.6 % client connection exhausted (counted as failed), and 53,986 requests placed by
        # the gateway's round-robin fallback because the scheduler call failed (no restart)
        ("vLLM", "vllmrouter", [M("261215_0551_exp183r3_vllmcachet75_shift62h")]),
        ("FluidServe", "fluidserve", [M("261123_1510_exp177bhr1_fsxdual_shift62h")]),
    ],
}
SCATTER_COLOR = {"Llumnix SLO": "#a1dab4", "PolyServe": "#41b6c4", "llm-d": "#b3a2c9", "vLLM": "#ffffcc",
                 "FluidServe": "#253494"}


def load(kind, path):
    if not os.path.exists(path):
        return None
    d = json.load(open(path))
    # request goodput: requests that met their SLO (all-arrivals numerator) per second of the scored span
    n_all = sum(v["n_all"] for v in d["per_class"].values())
    d["req_goodput_rps"] = d["all_arrivals"] / 100.0 * n_all / d["window_s"]
    return d


def table(budget):
    rows = []
    for lab, ck, srcs in CONFIG[budget]:
        sc = [(k, load(k, p)) for k, p in srcs]
        sc = [(k, d) for k, d in sc if d]
        kinds = sorted({k for k, _ in sc})
        for metric, key in (("admitted_slo_pct", "admitted"), ("rejection_pct", "rejected_pct"),
                            ("all_arrivals_pct", "all_arrivals"), ("goodput_tok_s", "goodput_tok_s"),
                            ("req_goodput_rps", "req_goodput_rps")):
            v = np.array([d[key] for _, d in sc]) if sc else np.array([])
            rows.append(dict(budget=budget, system=lab, colour_key=ck, metric=metric,
                             value=float(v.mean()) if len(v) else np.nan,
                             value_min=float(v.min()) if len(v) else np.nan,
                             value_max=float(v.max()) if len(v) else np.nan,
                             n_repeats=len(v), source="+".join(kinds) or "none",
                             files=" ".join(p for _, p in srcs)))
    return pd.DataFrame(rows)


def bars(df, budget):
    plt.rcParams.update(ps.STYLE); plt.rcParams.update(ps.SANS)
    fig, ax = plt.subplots(figsize=(ps.COL_W, 1.9))
    systems = list(dict.fromkeys(df.system))
    w = 0.36
    for i, lab in enumerate(systems):
        sub = df[df.system == lab]
        col = ps.ARM_COLOR[sub.colour_key.iloc[0]]
        a = sub[sub.metric == "admitted_slo_pct"].iloc[0]
        if a.n_repeats == 0:
            ax.text(i, 4, "n/a", ha="center", va="bottom", fontsize=6.5, color="#666")
            continue
        for j, (metric, hatch, fc) in enumerate((("admitted_slo_pct", None, col), ("rejection_pct", "////", "white"))):
            r = sub[sub.metric == metric].iloc[0]
            xi = i + (j - 0.5) * w
            ax.bar(xi, r.value, w, color=fc, edgecolor=col, hatch=hatch, linewidth=0.7, zorder=2)
            if r.n_repeats > 1:
                ax.errorbar(xi, r.value, yerr=[[r.value - r.value_min], [r.value_max - r.value]], fmt="none",
                            ecolor="#222", elinewidth=0.6, capsize=1.5, zorder=3)
            ax.text(xi, r.value + 2, f"{r.value:.0f}", ha="center", va="bottom", fontsize=5.5, zorder=4)
    labels = []
    for lab in systems:
        src = df[(df.system == lab)].source.iloc[0]
        labels.append(lab.replace("Llumnix SLO", "Llumnix\nSLO") + ("\n(sim)" if src == "sim" else ""))
    ax.set_xticks(range(len(systems))); ax.set_xticklabels(labels, fontsize=6.5)
    ax.set_ylim(0, 112); ax.set_yticks([0, 25, 50, 75, 100]); ax.set_ylabel("Percent (%)")
    ax.grid(True, axis="y", **ps.GRID); ax.set_axisbelow(True)
    key = [Patch(facecolor="#777", edgecolor="#777", label="Admitted SLO attainment"),
           Patch(facecolor="white", edgecolor="#777", hatch="////", label="Rejection rate")]
    ax.legend(handles=key, loc="upper center", bbox_to_anchor=(0.5, 1.17), ncol=2, fontsize=ps.KEY_FS,
              handler_map=ps.square_handler(key), **ps.KEY_SQUARE)
    fig.tight_layout(rect=(0, 0, 1, 0.95), pad=0.2)
    out = os.path.join(HERE, f"8b_{budget}_admitted_rejection")
    df.round(3).to_csv(out + ".csv", index=False)
    fig.savefig(out + ".png", dpi=300); ps.save(fig, out + ".pdf")


def scatter(df, budget):
    st = dict(ps.STYLE); st.update(ps.SANS)
    for k in ("font.size", "axes.labelsize", "xtick.labelsize", "ytick.labelsize"):
        st[k] = ps.STYLE[k] - 1.5
    rows = []
    with plt.rc_context(st):
        fig, ax = plt.subplots(figsize=(ps.COL_W, 1.92))
        fig.subplots_adjust(left=0.25, right=0.88, top=0.96, bottom=0.215)
        for lab in dict.fromkeys(df.system):
            sub = df[df.system == lab]
            a = sub[sub.metric == "admitted_slo_pct"].iloc[0]; r = sub[sub.metric == "rejection_pct"].iloc[0]
            if a.n_repeats == 0:
                continue
            star = lab == "FluidServe"
            if a.n_repeats > 1:
                ax.plot([a.value_min, a.value_max], [r.value] * 2, color="#555", lw=0.6, zorder=2)
                ax.plot([a.value] * 2, [r.value_min, r.value_max], color="#555", lw=0.6, zorder=2)
            ax.scatter([a.value], [r.value], marker="*" if star else "o", s=95 * 1.44 if star else 34 * 1.44,
                       facecolor=SCATTER_COLOR[lab], edgecolor="black", linewidths=0.7, zorder=3)
            name = lab + (" (sim)" if a.source == "sim" else "")
            dx, dy, ha, va = (0, 9, "center", "bottom") if (budget, lab) == ("half", "PolyServe") else (-8, 0, "right", "center")
            ax.annotate(name, (a.value, r.value), xytext=(dx, dy), textcoords="offset points", ha=ha,
                        va=va, fontsize=6.5, fontweight="bold" if star else "normal", zorder=4)
            rows.append(dict(budget=budget, system=lab, source=a.source, admitted_slo_pct=a.value,
                             rejection_pct=r.value, n_repeats=int(a.n_repeats)))
        ax.set_xlim(0, 112); ax.set_ylim(-3, 80)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xlabel("SLO attainment of admitted requests (%)", labelpad=1.5)
        ax.set_ylabel("Rejection rate (%)", labelpad=2)
        for side in ("left", "bottom", "top", "right"):
            ax.spines[side].set_visible(True)
        ax.grid(**ps.GRID); ax.set_axisbelow(True)
        out = os.path.join(HERE, f"8b_{budget}_rejection_vs_attainment")
        pd.DataFrame(rows).round(3).to_csv(out + ".csv", index=False)
        fig.savefig(out + ".png", dpi=300); ps.save(fig, out + ".pdf")


def main():
    for b in ("std", "half"):
        df = table(b)
        print(df[df.metric.isin(["all_arrivals_pct", "admitted_slo_pct", "rejection_pct", "goodput_tok_s"])]
              .pivot_table(index=["system", "source", "n_repeats"], columns="metric", values="value").round(2).to_string())
        bars(df, b); scatter(df, b)


if __name__ == "__main__":
    main()
