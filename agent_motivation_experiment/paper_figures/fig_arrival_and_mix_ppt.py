#!/usr/bin/env python3
"""Slide version of `arrival_and_mix.pdf`: the same two panels, values and
layout, drawn in the sans-serif face of the slide figures (`ps.SANS`, author
2026-12-16) instead of the paper's serif face.

The paper script is imported unchanged; only `ps.STYLE` is swapped for STYLE +
SANS while it draws, and each PDF also gets a 300 dpi PNG for PowerPoint.

  ms_dev/ppt_figures_20261216/arrival_and_mix.{pdf,png}   side by side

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


def main():
    os.makedirs(PPT_DIR, exist_ok=True)
    st = dict(ps.STYLE)
    st.update(ps.SANS)
    ps.STYLE = st
    ps.save = _save_with_png
    hours, total, peak, hb, tv = am.series()
    am.build(hours, total, peak, hb, tv,
             os.path.join(PPT_DIR, "arrival_and_mix.pdf"), side=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
