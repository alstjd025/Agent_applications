#!/usr/bin/env python3
"""Slide version of `arrival_and_mix.pdf`: the same two panels, values and
layout, drawn in the sans-serif face of the slide figures (`ps.SANS`, author
2026-12-16) instead of the paper's serif face.

The paper script is imported unchanged; only `ps.STYLE` is swapped for STYLE +
SANS while it draws, and each PDF also gets a 300 dpi PNG for PowerPoint.

  ms_dev/ppt_figures_20261216/arrival_and_mix.{pdf,png}   side by side
  ms_dev/ppt_figures_20261216/arrival_only.{pdf,png}      panel (a) alone, same canvas

The stacked layout is not drawn: in the sans face the (a) caption collides
with the (b) legend (the first try is in ppt_figures_20261216/_unused/).

    python3 paper_figures/fig_arrival_and_mix_ppt.py
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import paper_style as ps  # noqa: E402
import fig_arrival_and_mix as am  # noqa: E402

REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
PPT_DIR = os.path.join(REPO, "ms_dev", "ppt_figures_20261216")

_paper_save = ps.save


def _save_with_png(fig, path):
    fig.savefig(os.path.splitext(path)[0] + ".png", dpi=300)
    _paper_save(fig, path)


def build_arrival_only(hours, total, peak, out):
    """Panel (a) alone, on the same 3.335 x 1.45 in canvas as the two-panel
    figure (author 2026-12-17), so it can replace it on a slide at the same
    size. Same series, colour, dashed peak/trough rules and arrow as (a); one
    axes across the full width, hence 24-hour ticks and the long arrow label.
    """
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    rate = total / peak
    w, h = am.FIG_W, am.FIG_H_SIDE
    with plt.rc_context({**ps.STYLE, "xtick.labelsize": 6,
                         "ytick.labelsize": 6, "axes.labelsize": 6}):
        fig, ax = plt.subplots(1, 1, figsize=(w, h))
        ax.plot(hours, rate, color=am.RATE_C, lw=0.5)
        ax.fill_between(hours, rate, color=am.RATE_C, alpha=0.15, lw=0)
        ax.axhline(1.0, color="#555555", lw=0.6, ls="--")
        ax.axhline(rate.min(), color="#555555", lw=0.6, ls="--")
        am.AZ.span(ax, hours, rate, rate.min(), 1.0,
                   f"peak / trough = {1 / rate.min():.1f}$\\times$")
        ax.set_ylabel("Arrival Rate (norm.)", labelpad=1.5)
        ax.set_ylim(0, 1.0)
        ax.set_yticks([0, 0.5, 1.0])
        ax.set_xlabel("Time (hours)", labelpad=1.5)
        ax.grid(axis="both", **ps.GRID)
        ax.set_axisbelow(True)
        ax.set_xlim(0, hours[-1])
        ax.set_xticks(np.arange(0, hours[-1] + 1, 24))
        ax.xaxis.set_minor_locator(plt.matplotlib.ticker.AutoMinorLocator(3))
        ax.yaxis.set_minor_locator(plt.matplotlib.ticker.AutoMinorLocator(2))
        ax.tick_params(which="minor", length=1.2)

        # One key centred over the axes, 6.4 pt like the two-panel figure;
        # the band above the axes is shrunk until the key sits on the top edge.
        rect_top = 1 - 0.20 / h
        fig.tight_layout(rect=(0, 0, 1, rect_top), pad=0.3)
        for _ in range(6):
            for l in list(fig.legends):
                l.remove()
            bb = ax.get_position()
            fig.legend([Line2D([], [], color=am.RATE_C, lw=0.9)],
                       ["Request Arrivals"], loc="lower center",
                       bbox_to_anchor=(0.5 * (bb.x0 + bb.x1), bb.y1 + 0.008),
                       frameon=False, fontsize=6.4, handlelength=1.1,
                       handletextpad=0.3, borderaxespad=0.0)
            fig.canvas.draw()
            gap = h - fig.legends[0].get_window_extent().ymax / fig.dpi
            if abs(gap) <= 0.005:
                break
            rect_top = min(0.999, rect_top + gap / h)
            fig.tight_layout(rect=(0, 0, 1, rect_top), pad=0.3)
        ps.save(fig, out)


def main():
    os.makedirs(PPT_DIR, exist_ok=True)
    st = dict(ps.STYLE)
    st.update(ps.SANS)
    ps.STYLE = st
    ps.save = _save_with_png
    hours, total, peak, hb, tv = am.series()
    am.build(hours, total, peak, hb, tv,
             os.path.join(PPT_DIR, "arrival_and_mix.pdf"), side=True)
    build_arrival_only(hours, total, peak,
                       os.path.join(PPT_DIR, "arrival_only.pdf"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
