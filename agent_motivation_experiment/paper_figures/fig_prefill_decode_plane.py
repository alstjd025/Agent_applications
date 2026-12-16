#!/usr/bin/env python3
"""Paper figure (candidate, ATC '27 revision): workloads on an input-length vs output-length plane.

  prefill_decode_plane.pdf   3.335 x 3.55 in, `figure`, width=\\columnwidth
  prefill_decode_plane.csv   exactly the values drawn

WHAT IS DRAWN. One marker per workload at the ARITHMETIC MEAN of input tokens
(x, prefill load) and output tokens (y, decode load) per sample, on log axes.
The shaded ellipse around it spans +-SPREAD standard deviations of log10(tokens)
on each axis, i.e. the mean multiplied and divided by 10^(SPREAD * std); a linear
+-1 std cannot be drawn on log axes because 8 of the 9 trace workloads have a
standard deviation larger than the mean on at least one axis. SPREAD = 0.5 (the
author asked for smaller radii than the exploratory figure's 1.0, 2026-12-14).

The two axes cross at the centre of the plot, at CROSS_IN input and CROSS_OUT
output tokens. These are PROVISIONAL quadrant lines (the author has not chosen
them); the axis limits are set symmetric around them in log space so that the
crossing is the geometric centre.

Colour = data source, marker shape = what one sample is (a request of a serving
trace, one LLM call of an agent session, one whole deep-research task, one
example of a training dataset). Within a source, the application is written
next to the marker.

INPUT. `traces/plots/prefill_decode_plane.csv`, written by
`traces/plot_prefill_decode_plane.py` from the raw traces (see that file for
sources, sampling and tokenisation). This script does not recompute anything.

    python3 paper_figures/fig_prefill_decode_plane.py
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paper_style as ps  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "traces", "plots", "prefill_decode_plane.csv")
OUT = os.path.join(HERE, "prefill_decode_plane")

SPREAD = 0.5          # ellipse half-axis in standard deviations of log10(tokens)
CROSS_IN = 1000.0     # provisional quadrant line, input tokens (both axes 10..1e5, author 2026-12-14)
CROSS_OUT = 1000.0    # provisional quadrant line, output tokens
HALF_X = 2.0          # decades from the crossing to each x edge
HALF_Y = 2.0          # decades from the crossing to each y edge

# ColorBrewer Dark2: distinct from the policy colours in paper_style.ARM_COLOR,
# so no colour here reads as a scheduling policy.
SOURCE_COLOR = {
    "Azure LLM 2023": "#1b9e77",
    "BurstGPT (ChatGPT)": "#d95f02",
    "Mooncake (Kimi)": "#7570b3",
    "Copilot coding agent": "#e7298a",
    "DeepResearch Bench": "#66a61e",
    "LongWriter-6k": "#a6761d",
    "OpenThoughts3": "#666666",
    "Open-SWE-Traces (OpenHands)": "#17becf",
    "DocBlocks (translation)": "#e6ab02",
    "Chutes (Qwen3-VL-235B-Thinking)": "#b2182b",
}
# workload name in the CSV -> (source, application label, marker, label offset in points)
ROWS = {  # every point carries its application name (author 2026-12-16); colour = source in the key
    "Azure LLM 2023 code": ("Azure LLM 2023", "code", "o", (5, -7)),
    "Azure LLM 2023 conversation": ("Azure LLM 2023", "conversation", "o", (5, 2)),
    "BurstGPT ChatGPT (API)": ("BurstGPT (ChatGPT)", "chat (API)", "o", (-5, -7)),
    "BurstGPT ChatGPT (conversation)": ("BurstGPT (ChatGPT)", "chat (web)", "o", (-5, 3)),
    "Mooncake conversation": ("Mooncake (Kimi)", "chat", "o", (5, 2)),
    "Mooncake tool & agent": ("Mooncake (Kimi)", "tool & agent", "o", (5, -7)),
    "Copilot coding agent": ("Copilot coding agent", "coding agent", "s", ("abs", 9.3e4, 190, "right")),
    "DeepResearch Bench": ("DeepResearch Bench", "deep research", "D", (-6, -7)),
    "LongWriter-6k": ("LongWriter-6k", "long-form writing", "^", (5, -6)),
    "OpenThoughts3 math": ("OpenThoughts3", "math reasoning", "^", (-4, 6)),
    "OpenThoughts3 code": ("OpenThoughts3", "code reasoning", "^", (5, 3)),
    "OpenThoughts3 science": ("OpenThoughts3", "science reasoning", "^", (-6, -3)),
    # the two reasoning-effort runs are one application; one label for the pair (author: effort is not an application)
    "Open-SWE-Traces OpenHands medium": ("Open-SWE-Traces (OpenHands)", "coding agent", "s", ("abs", 2.3e4, 105, "left")),
    "Open-SWE-Traces OpenHands xhigh": ("Open-SWE-Traces (OpenHands)", "", "s", (0, 0)),
    "DocBlocks translation": ("DocBlocks (translation)", "translation", "^", (-6, -7)),
    "Chutes Qwen3-VL-235B-Thinking": ("Chutes (Qwen3-VL-235B-Thinking)", "reasoning (VL model)", "o", (0, 10)),
}
UNIT_MARKER = [("o", "request (serving trace)"), ("s", "LLM call of an agent"),
               ("D", "whole deep-research task"), ("^", "training-set example")]


def main():
    d = pd.read_csv(SRC)
    d = d[d.workload.isin(ROWS)].copy()
    plt.rcParams.update(ps.STYLE); plt.rcParams.update(ps.SANS)
    fig, ax = plt.subplots(figsize=(4.9, 3.0))  # wider: the key sits to the right of the plot (author 2026-12-16)
    ax.set_xscale("log"); ax.set_yscale("log")
    cx0, cy0 = np.log10(CROSS_IN), np.log10(CROSS_OUT)
    ax.set_xlim(10 ** (cx0 - HALF_X), 10 ** (cx0 + HALF_X))
    ax.set_ylim(10 ** (cy0 - HALF_Y), 10 ** (cy0 + HALF_Y))

    t = np.linspace(0, 2 * np.pi, 200)
    drawn = []
    for _, r in d.iterrows():
        src, app, mk, off = ROWS[r.workload]
        dx, dy = (0, 0) if off[0] == "abs" else (off[0], off[1])
        ha_over = off[2] if (len(off) == 3) else None
        col = SOURCE_COLOR[src]
        cx, cy = np.log10(r.in_mean), np.log10(r.out_mean)
        ax.fill(10 ** (cx + SPREAD * r.in_log10_std * np.cos(t)),
                10 ** (cy + SPREAD * r.out_log10_std * np.sin(t)),
                color=col, alpha=0.18, lw=0, zorder=1)
        ax.plot(r.in_mean, r.out_mean, "o", color=col, ms=4.2, mec="white", mew=0.4, zorder=3)
        if app and off[0] == "abs":  # label placed in free space with a thin leader line
            ax.annotate(app, (r.in_mean, r.out_mean), xytext=(off[1], off[2]), textcoords="data", fontsize=5.5,
                        color=col, ha=off[3], va="center", zorder=4,
                        arrowprops=dict(arrowstyle="-", color=col, lw=0.5, shrinkA=1, shrinkB=3))
        elif app:
            ax.annotate(app, (r.in_mean, r.out_mean), xytext=(dx, dy), textcoords="offset points",
                        fontsize=5.5, color=col, ha=ha_over or ("center" if dx == 0 else ("left" if dx > 0 else "right")),
                        va="bottom" if (dx == 0 and dy > 0) else "baseline", zorder=4)
        drawn.append(dict(workload=r.workload, source=src, application=app or src, unit=r.unit, n=int(r.n),
                          in_mean_tok=r.in_mean, out_mean_tok=r.out_mean,
                          in_log10_std=r.in_log10_std, out_log10_std=r.out_log10_std,
                          ellipse_spread_std=SPREAD))

    # axes through the centre
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_position(("data", CROSS_IN))
    ax.spines["bottom"].set_position(("data", CROSS_OUT))
    ax.tick_params(axis="both", labelsize=6, pad=1.5)
    # the two 10^3 labels sit on top of each other at the crossing; write it once, below-left
    from matplotlib.ticker import FuncFormatter, LogFormatterSciNotation
    base = LogFormatterSciNotation()
    edges = {ax.xaxis: ax.get_xlim(), ax.yaxis: ax.get_ylim()}
    for axis, c in ((ax.xaxis, CROSS_IN), (ax.yaxis, CROSS_OUT)):
        lo, hi = edges[axis]  # labels at the frame edges are drawn below, pulled inside the frame
        axis.set_major_formatter(FuncFormatter(lambda v, pos, c=c, lo=lo, hi=hi: "" if (abs(v - c) < 1e-6 * c or
                                               abs(v - lo) < 1e-6 * lo or abs(v - hi) < 1e-6 * hi) else base(v, pos)))
    # 10^1 and 10^5 at both ends of both axes, aligned inward so they do not sit on the frame (author 2026-12-16)
    (x0, x1), (y0, y1) = edges[ax.xaxis], edges[ax.yaxis]
    for xy, off, ha, va in (((x0, CROSS_OUT), (2, -3.5), "left", "top"), ((x1, CROSS_OUT), (-2, -3.5), "right", "top"),
                            ((CROSS_IN, y0), (-3.5, 2), "right", "bottom"), ((CROSS_IN, y1), (-3.5, -2), "right", "top")):
        v = xy[0] if xy[1] == CROSS_OUT else xy[1]
        ax.annotate(base(v, None), xy, xytext=off, textcoords="offset points", ha=ha, va=va, fontsize=6)
    ax.text(CROSS_IN / 1.12, CROSS_OUT / 1.12, base(CROSS_IN, None), ha="right", va="top", fontsize=6)
    ax.grid(True, which="major", **ps.GRID); ax.set_axisbelow(True)
    xl, yl = ax.get_xlim(), ax.get_ylim()
    ax.text(xl[1], CROSS_OUT * 1.15, "input tokens\n(prefill) →", ha="right", va="bottom", fontsize=6.5)
    ax.text(CROSS_IN * 1.2, yl[1], "output tokens (decode) ↑", ha="left", va="top", fontsize=6.5)

    src_keys = [Line2D([], [], marker="s", ls="", color=c, ms=4, label=s) for s, c in SOURCE_COLOR.items()]
    unit_keys = [Line2D([], [], marker=m, ls="", color="#444", ms=3.6, mfc="none", label=l) for m, l in UNIT_MARKER]
    # closed frame around the plot, in addition to the axes through the centre (author 2026-12-16)
    from matplotlib.patches import Rectangle
    ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, fill=False, edgecolor="black",
                           linewidth=0.8, clip_on=False, zorder=5))
    # source key to the right of the plot, one column (author 2026-12-16)
    ax.legend(handles=src_keys, loc="center left", bbox_to_anchor=(1.03, 0.5), ncol=1, fontsize=6,
              handletextpad=0.3, labelspacing=0.45, borderaxespad=0.0, frameon=False)
    # one marker shape for every workload (author 2026-12-14); no unit key
    fig.subplots_adjust(left=0.03, right=0.66, top=0.97, bottom=0.03)
    pd.DataFrame(drawn).round(3).to_csv(OUT + ".csv", index=False)
    fig.savefig(OUT + ".png", dpi=300)
    ps.save(fig, OUT + ".pdf")


if __name__ == "__main__":
    main()
