#!/usr/bin/env python3
"""SIM-06 fleet scaling, paper style: four panels against the number of instances (SIMULATION, not measured).

Panels: token goodput (on-time output tokens/s), request goodput (requests that met the SLO in the hour), SLO attainment on
the admitted denominator, SLO attainment on all arrivals. Rule: ladder95 (swe 7 s + 75 ms/token), from score_sim.py.
Each point is one deterministic simulation (n = 1, no band). Instances 4..128 on a log2 axis; a size whose simulation has
not finished is left on the axis without a point (the CSV says which).

Request goodput = n * offered / 100: n is the requests whose outcome is known (cut off at the run end excluded), offered the
share of them that met the ladder and were not rejected or errored -- the same requests all_arrivals counts.

usage: python fig_sim06_scaling.py [--plot-sizes 4,8,16,32] [--out DIR]
"""
import argparse
import csv
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "paper_figures"))
import paper_style as ps  # noqa: E402

LOGS = "/home/nxclab/scratch/simreplay/logs"
SIZES = [4, 8, 16, 32, 64, 128]
# instances -> user populations k (4 instances per population), and the score file per policy
ARMS = [
    ("FluidServe", "fluidserve", "score_Pv62_sim06_k{k}.json", "v0.62, simhost-v062"),
    ("PolyServe", "polyserve", "score_Pv6s75_sim06_k{k}poly.json", "swe budget 75 ms"),
]
PANELS = [
    ("goodput_tok_s", "Goodput (tok/s)", True),
    ("goodput_requests", "Goodput (req/hour)", True),
    ("admitted_pct", "Admitted SLO (%)", False),
    ("all_arrivals_pct", "Total SLO (%)", False),
]


def load(plot_sizes):
    rows = []
    for label, key, pat, note in ARMS:
        for n in SIZES:
            p = os.path.join(LOGS, pat.format(k=n // 4))
            row = dict(policy=label, instances=n, populations=n // 4, plotted=False, score_file=os.path.basename(p),
                       rule="ladder95 (swe 7 s + 75 ms/token)", source="SIMULATION, deterministic, n=1", note=note)
            if n in plot_sizes and os.path.exists(p):
                s = json.load(open(p))
                row.update(plotted=True, goodput_tok_s=s["goodput_tok_s"], goodput_requests=s["n"] * s["offered"] / 100,
                           admitted_pct=s["admitted"], all_arrivals_pct=s["all_arrivals"], rejected_pct=s["rejected_pct"],
                           n_requests_known=s["n"])
            rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot-sizes", default="4,8,16,32")
    ap.add_argument("--out", default=os.path.join(HERE, "..", "..", "results", "aggregate_analysis", "sim06"))
    a = ap.parse_args()
    plot_sizes = {int(x) for x in a.plot_sizes.split(",")}
    os.makedirs(a.out, exist_ok=True)
    rows = load(plot_sizes)
    base = os.path.join(a.out, "sim06_scaling_4panel")

    plt.rcParams.update(ps.STYLE)
    fig, axes = plt.subplots(1, 4, figsize=(ps.TEXT_W, 1.45))
    for ax, (col, ylab, kfmt) in zip(axes, PANELS):
        for label, key, _, _ in ARMS:
            pts = [(r["instances"], r[col]) for r in rows if r["policy"] == label and r["plotted"]]
            if pts:
                ax.plot(*zip(*pts), color=ps.ARM_COLOR[key], marker=ps.ARM_MARKER[key], label=label)
        ax.set_xscale("log", base=2)
        ax.set_xticks(SIZES)
        ax.set_xticklabels([str(s) for s in SIZES])
        ax.minorticks_off()
        ax.set_xlim(3.3, 155)
        ax.set_ylabel(ylab)
        ax.grid(axis="y", **ps.GRID)
        if kfmt:
            ax.set_ylim(bottom=0)
            ax.yaxis.set_major_formatter(ps.kfmt())
        else:
            ax.set_ylim(0, 105)
    fig.text(0.53, 0.01, "Number of instances (Llama-3.1-70B, TP=2)", ha="center", va="bottom")
    h, l = ps.legend_items(*axes[0].get_legend_handles_labels())
    fig.legend(h, l, loc="upper center", ncol=len(l), fontsize=ps.KEY_FS, bbox_to_anchor=(0.5, 1.0))
    # fixed margins rather than tight_layout, which left a band of empty space above the shared x label
    fig.subplots_adjust(left=0.065, right=0.995, bottom=0.24, top=0.85, wspace=0.42)
    ps.save(fig, base + ".pdf")

    cols = ["policy", "instances", "populations", "plotted", "goodput_tok_s", "goodput_requests", "admitted_pct",
            "all_arrivals_pct", "rejected_pct", "n_requests_known", "rule", "source", "note", "score_file"]
    with open(base + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    for r in rows:
        print(r["policy"], r["instances"], "plotted" if r["plotted"] else "axis only",
              *(f"{r[c]:.2f}" for c in ("goodput_tok_s", "goodput_requests", "admitted_pct", "all_arrivals_pct") if r["plotted"]))


if __name__ == "__main__":
    main()
