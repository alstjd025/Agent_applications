#!/usr/bin/env python3
"""PPT/paper candidate: the three Figure 1-style scatters (70B; 8B standard budget; 8B half budget)
on one plot. x = SLO attainment of admitted requests (%), y = rejection rate (%).

  combined_rejection_vs_attainment.{pdf,png,csv}

Marker shape = system (the same system has the same shape in every environment), colour =
environment. A hollow marker is a simulation (SIM-19), a filled one a measurement. Points are means
over repeats (n per point in the CSV).

Data: the 70B values are read from 70b_admitted_rejection.csv (fig_70b_admitted_rejection.py), the 8B
values from fig_8b_admitted_rejection.table(), so this figure cannot disagree with the single panels.

    python3 paper_figures/fig_combined_rejection_vs_attainment.py
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import paper_style as ps  # noqa: E402
import fig_8b_admitted_rejection as f8  # noqa: E402

OUT = os.path.join(HERE, "combined_rejection_vs_attainment")
MARKER = {"Llumnix SLO": "^", "PolyServe": "o", "llm-d": "D", "vLLM": "p", "FluidServe": "*"}
SIZE = {"*": 95, "p": 46, "D": 30, "^": 40, "o": 36}
# ColorBrewer Dark2, kept apart from the policy colours (here colour means environment)
ENV = [("70B x 4", "#1b9e77"), ("8B x 8, standard", "#d95f02"), ("8B x 8, half budget", "#7570b3")]


def points():
    rows = []
    d = pd.read_csv(os.path.join(HERE, "70b_admitted_rejection.csv"))
    for lab in MARKER:
        a = d[(d.system == lab) & (d.metric == "admitted_slo_pct")]
        r = d[(d.system == lab) & (d.metric == "rejection_pct")]
        g = d[(d.system == lab) & (d.metric == "goodput_tok_s")]
        if len(a) and a.n_repeats.iloc[0] > 0:
            rows.append(dict(env=ENV[0][0], system=lab, source="measured", admitted=a.value.iloc[0],
                             rejection=r.value.iloc[0], goodput=g.value.iloc[0], n=int(a.n_repeats.iloc[0])))
    for env, b in ((ENV[1][0], "std"), (ENV[2][0], "half")):
        t = f8.table(b)
        for lab in MARKER:
            a = t[(t.system == lab) & (t.metric == "admitted_slo_pct")].iloc[0]
            r = t[(t.system == lab) & (t.metric == "rejection_pct")].iloc[0]
            g = t[(t.system == lab) & (t.metric == "goodput_tok_s")].iloc[0]
            if a.n_repeats > 0:
                rows.append(dict(env=env, system=lab, source=a.source, admitted=a.value, rejection=r.value,
                                 goodput=g.value, n=int(a.n_repeats)))
    return pd.DataFrame(rows)


def draw(df, xcol, out, xlabel, logx=False, connect=False, iso=False, envs=None, width=None):
    envs = envs or [e for e, _ in ENV]
    df = df[df.env.isin(envs)]
    col = dict(ENV)
    st = dict(ps.STYLE); st.update(ps.SANS)
    for k in ("font.size", "axes.labelsize", "xtick.labelsize", "ytick.labelsize"):
        st[k] = ps.STYLE[k] - 1.5
    with plt.rc_context(st):
        fig, ax = plt.subplots(figsize=(width or ps.COL_W, 2.3))
        fig.subplots_adjust(left=0.14, right=0.97, top=0.97, bottom=0.32)
        if connect:  # same system across environments: a closed polygon (triangle with three points)
            for lab in MARKER:
                q = df[df.system == lab]
                if len(q) < 2:
                    continue
                xs, ys = list(q[xcol]), list(q.rejection)
                if len(q) > 2:
                    xs.append(xs[0]); ys.append(ys[0])
                ax.plot(xs, ys, color="#888", lw=0.7, ls="-", zorder=1)
        if iso:  # all-arrivals attainment ~= admitted x (1 - rejection): rejection = 100 - 100 A / admitted
            xx = np.linspace(1, 105, 400)
            for A in (20, 40, 60, 80, 90):
                yy = 100 - 100 * A / xx
                ok = (yy >= -3) & (yy <= 78)
                ax.plot(xx[ok], yy[ok], color="#bbbbbb", lw=0.6, ls="--", zorder=0)
                j = np.flatnonzero(ok)
                if len(j):
                    k = j[-1]
                    ax.text(xx[k] - 0.5, yy[k] + 1.5, f"{A}%", fontsize=5, color="#888", ha="right", va="top")
        for _, p in df.iterrows():
            mk = MARKER[p.system]; c = col[p.env]
            sim = p.source == "sim"
            ax.scatter([p[xcol]], [p.rejection], marker=mk, s=SIZE[mk], zorder=3,
                       facecolor="white" if sim else c, edgecolor=c if sim else "black",
                       linewidths=1.1 if sim else 0.5)
        if logx:
            ax.set_xscale("log"); ax.set_xlim(1500, 150000)
            ax.xaxis.set_major_formatter(ps.kfmt())
        else:
            ax.set_xlim(0, 105); ax.set_xticks([0, 25, 50, 75, 100])
        # both axes start at 0 in the lower left (author 2026-12-15, after trying a reversed rejection axis)
        ax.set_ylim(-3, 78)
        ax.set_xlabel(xlabel, labelpad=1.5)
        ax.set_ylabel("Rejection rate (%)", labelpad=2)
        for side in ("left", "bottom", "top", "right"):
            ax.spines[side].set_visible(True)
        ax.grid(**ps.GRID); ax.set_axisbelow(True)
        sys_keys = [Line2D([], [], marker=MARKER[s], ls="", color="#555", markeredgecolor="black",
                           markersize=6.5 if MARKER[s] == "*" else 4.5, label=s) for s in MARKER]
        env_keys = [Line2D([], [], marker="s", ls="", color=c, markersize=4.5, label=e) for e, c in ENV if e in envs]
        env_keys.append(Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor="#555",
                               markersize=4.5, label="hollow = simulation"))
        if width and width < 3.0:  # narrow box: both keys centred, one row each
            fig.legend(handles=env_keys, loc="lower center", bbox_to_anchor=(0.5, 0.075), ncol=len(env_keys), fontsize=5.5,
                       frameon=False, handletextpad=0.2, columnspacing=0.8)
            fig.legend(handles=sys_keys, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=len(sys_keys), fontsize=5.5,
                       frameon=False, handletextpad=0.15, columnspacing=0.55)
        else:
            fig.legend(handles=sys_keys, loc="lower left", bbox_to_anchor=(0.02, 0.0), ncol=3, fontsize=6,
                       frameon=False, handletextpad=0.2, columnspacing=0.8)
            fig.legend(handles=env_keys, loc="lower right", bbox_to_anchor=(0.99, 0.0), ncol=1, fontsize=6,
                       frameon=False, handletextpad=0.2, labelspacing=0.25)
        fig.savefig(out + ".png", dpi=300)
        ps.save(fig, out + ".pdf")


# colour = system, shape = environment, every marker filled (author 2026-12-16); system colours as in the 1x3 figures
SYS_COLOR = {"vLLM": "#ffffcc", "Llumnix SLO": "#a1dab4", "PolyServe": "#41b6c4", "llm-d": "#b3a2c9",
             "FluidServe": "#fc9272"}
ENV_MARKER = {ENV[0][0]: "o", ENV[1][0]: "s", ENV[2][0]: "^"}
ENV_LABEL = {ENV[0][0]: "Llama-3.1-70B x 4", ENV[1][0]: "Llama-3.1-8B x 8", ENV[2][0]: "Llama-3.1-8B x 8, half budget"}


def draw_v2(df, out, envs, systems, connect=False, width=2.75):
    df = df[df.env.isin(envs) & df.system.isin(systems)]
    st = dict(ps.STYLE); st.update(ps.SANS)
    for k in ("font.size", "axes.labelsize", "xtick.labelsize", "ytick.labelsize"):
        st[k] = ps.STYLE[k] - 1.5
    with plt.rc_context(st):
        fig, ax = plt.subplots(figsize=(width, 2.3))
        fig.subplots_adjust(left=0.17, right=0.97, top=0.97, bottom=0.34)
        if connect:
            for lab in systems:
                q = df[df.system == lab]
                if len(q) < 2:
                    continue
                xs, ys = list(q.admitted), list(q.rejection)
                if len(q) > 2:
                    xs.append(xs[0]); ys.append(ys[0])
                ax.plot(xs, ys, color="#999", lw=0.7, zorder=1)
        for _, p in df.iterrows():
            mk = ENV_MARKER[p.env]
            ax.scatter([p.admitted], [p.rejection], marker=mk, s=40 if mk != "^" else 46, zorder=3,
                       facecolor=SYS_COLOR[p.system], edgecolor="black", linewidths=0.6)
        ax.set_xlim(0, 105); ax.set_ylim(-3, 78); ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xlabel("SLO attainment of admitted requests (%)", labelpad=1.5)
        ax.set_ylabel("Rejection rate (%)", labelpad=2)
        for side in ("left", "bottom", "top", "right"):
            ax.spines[side].set_visible(True)
        ax.grid(**ps.GRID); ax.set_axisbelow(True)
        sys_keys = [Line2D([], [], marker="s", ls="", markerfacecolor=SYS_COLOR[s], markeredgecolor="black",
                           markeredgewidth=0.5, markersize=5, label=s) for s in systems]
        env_keys = [Line2D([], [], marker=ENV_MARKER[e], ls="", markerfacecolor="#cccccc", markeredgecolor="black",
                           markeredgewidth=0.5, markersize=4.5, label=ENV_LABEL[e]) for e in envs]
        fig.legend(handles=env_keys, loc="lower center", bbox_to_anchor=(0.5, 0.075), ncol=len(env_keys), fontsize=5.3,
                   frameon=False, handletextpad=0.15, columnspacing=0.6)
        fig.legend(handles=sys_keys, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=len(sys_keys), fontsize=5.3,
                   frameon=False, handletextpad=0.15, columnspacing=0.5)
        fig.savefig(out + ".png", dpi=300)
        ps.save(fig, out + ".pdf")


def main():
    df = points()
    df.round(3).to_csv(OUT + ".csv", index=False)
    print(df.round(2).to_string(index=False))
    draw(df, "admitted", OUT, "SLO attainment of admitted requests (%)")
    draw(df, "admitted", OUT + "_connected", "SLO attainment of admitted requests (%)", connect=True)
    draw(df, "admitted", OUT + "_connected_iso", "SLO attainment of admitted requests (%)", connect=True, iso=True)
    draw(df, "goodput", os.path.join(HERE, "combined_rejection_vs_goodput"), "Token goodput (tokens/s, log scale)", logx=True)
    E3 = [e for e, _ in ENV]; E2 = [ENV[0][0], ENV[1][0]]
    ALL = list(SYS_COLOR); BASE = [x for x in ALL if x != "FluidServe"]
    for tag, envs in (("v3", E3), ("v3_nohalf", E2)):
        for stag, systems in (("", ALL), ("_baselines", BASE)):
            draw_v2(df, f"{OUT}_{tag}{stag}", envs, systems)
            draw_v2(df, f"{OUT}_{tag}{stag}_connected", envs, systems, connect=True)
    # without the 8B half-budget points, narrower box (author 2026-12-16)
    E2 = [ENV[0][0], ENV[1][0]]
    for suf, kw in (("", {}), ("_connected", dict(connect=True)), ("_connected_iso", dict(connect=True, iso=True))):
        draw(df, "admitted", OUT + "_nohalf" + suf, "SLO attainment of admitted requests (%)", envs=E2, width=2.75, **kw)


if __name__ == "__main__":
    main()
