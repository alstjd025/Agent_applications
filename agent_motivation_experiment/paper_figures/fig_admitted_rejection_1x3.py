#!/usr/bin/env python3
"""PPT/paper candidate: admitted SLO attainment and rejection rate per system, three panels in one row:
(a) Llama-3.1-70B x 4, (b) Llama-3.1-8B x 8 standard budget, (c) Llama-3.1-8B x 8 half budget.

  admitted_rejection_1x3.{pdf,png,csv}   7.0 x 1.90 in (full text width), no scaling

Per system two adjacent bars with a black outline, in the system's colour from the Figure 1 scatter
ramp: solid = admitted SLO attainment, hatched = rejection rate. Bar = mean over repeats; no error bars
(author 2026-12-15; n per bar is in the CSV). '(sim)' under a system marks a simulation (SIM-19).

Data: 70B from 70b_admitted_rejection.csv, 8B from fig_8b_admitted_rejection.table(), i.e. the same
values as the single panels.

    python3 paper_figures/fig_admitted_rejection_1x3.py
"""
import os
import sys

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import paper_style as ps  # noqa: E402
import fig_8b_admitted_rejection as f8  # noqa: E402

OUT = os.path.join(HERE, "admitted_rejection_1x3")
SYSTEMS = ["vLLM", "Llumnix SLO", "PolyServe", "llm-d", "FluidServe"]  # order: author 2026-12-16
# Figure 1 scatter ramp (figure1_scripts/scatter/fig_goodput_vs_attainment.py)
COLOR = {"Llumnix SLO": "#a1dab4", "PolyServe": "#41b6c4", "llm-d": "#b3a2c9", "vLLM": "#ffffcc",
         "FluidServe": "#fc9272"}  # light red (author 2026-12-16; was dark blue #253494)
PANELS = [("(a) Llama-3.1-70B x 4", "70b"), ("(b) Llama-3.1-8B x 8, standard budget", "std"),
          ("(c) Llama-3.1-8B x 8, half budget", "half")]


def data():
    d70 = pd.read_csv(os.path.join(HERE, "70b_admitted_rejection.csv"))
    d70 = d70.assign(budget="70b", source="measured")
    parts = [d70[["budget", "system", "metric", "value", "n_repeats", "source"]]]
    for b in ("std", "half"):
        t = f8.table(b)
        parts.append(t[["budget", "system", "metric", "value", "n_repeats", "source"]])
    df = pd.concat(parts, ignore_index=True)
    return df[df.metric.isin(["admitted_slo_pct", "rejection_pct"])]


def main():
    df = data()
    df.round(3).to_csv(OUT + ".csv", index=False)
    plt.rcParams.update(ps.STYLE); plt.rcParams.update(ps.SANS)
    fig, axes = plt.subplots(1, 3, figsize=(ps.TEXT_W, 1.9), sharey=True)
    w = 0.38
    for ax, (title, b) in zip(axes, PANELS):
        sub = df[df.budget == b]
        labels = []
        for i, lab in enumerate(SYSTEMS):
            q = sub[sub.system == lab]
            a = q[q.metric == "admitted_slo_pct"]
            if a.empty or a.n_repeats.iloc[0] == 0:
                ax.text(i, 3, "n/a", ha="center", va="bottom", fontsize=6, color="#666")
                labels.append(lab.replace("Llumnix SLO", "Llumnix\nSLO"))
                continue
            r = q[q.metric == "rejection_pct"]
            for j, (val, hatch) in enumerate(((a.value.iloc[0], None), (r.value.iloc[0], "////"))):
                xi = i + (j - 0.5) * w
                ax.bar(xi, val, w, color=COLOR[lab], edgecolor="black", hatch=hatch, linewidth=0.6, zorder=2)
                ax.text(xi, val + 2, f"{val:.0f}", ha="center", va="bottom", fontsize=5.5, zorder=3)
            sim = a.source.iloc[0] == "sim"
            labels.append(lab.replace("Llumnix SLO", "Llumnix\nSLO") + ("\n(sim)" if sim else ""))
        ax.set_xticks(range(len(SYSTEMS))); ax.set_xticklabels(labels, fontsize=6.5)
        ax.set_xlim(-0.6, len(SYSTEMS) - 0.4)
        ax.set_ylim(0, 112); ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_title(title, fontsize=7, pad=3)
        ax.grid(True, axis="y", **ps.GRID); ax.set_axisbelow(True)
    axes[0].set_ylabel("Admitted SLO attainment /\nRejection rate (%)", linespacing=1.15)
    keys = [Patch(facecolor=COLOR[s], edgecolor="black", linewidth=0.6, label=s) for s in SYSTEMS]
    keys += [Patch(facecolor="white", edgecolor="black", linewidth=0.6, label="Admitted SLO attainment"),
             Patch(facecolor="white", edgecolor="black", hatch="////", linewidth=0.6, label="Rejection rate")]
    fig.legend(handles=keys, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=len(keys), fontsize=ps.KEY_FS,
               frameon=False, handler_map=ps.square_handler(keys), **ps.KEY_SQUARE, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.88), pad=0.2, w_pad=0.8)
    fig.savefig(OUT + ".png", dpi=300)
    ps.save(fig, OUT + ".pdf")


if __name__ == "__main__":
    main()


# ---- goodput versions (author 2026-12-16): one bar per system, y = token or request goodput -------------
def goodput_data():
    d70 = pd.read_csv(os.path.join(HERE, "70b_admitted_rejection.csv")).assign(budget="70b", source="measured")
    parts = [d70[["budget", "system", "metric", "value", "n_repeats", "source"]]]
    for b in ("std", "half"):
        parts.append(f8.table(b)[["budget", "system", "metric", "value", "n_repeats", "source"]])
    df = pd.concat(parts, ignore_index=True)
    return df[df.metric.isin(["goodput_tok_s", "req_goodput_rps", "rejection_pct"])]


SHORT_TITLE = {"70b": "(a) Llama-3.1-70B x 4", "std": "(b) Llama-3.1-8B x 8", "half": "(c) Llama-3.1-8B x 8, half budget"}  # author: no "standard budget"


def _mix(c, f):
    """Blend colour c with white (f > 0) or black (f < 0) by |f|."""
    import matplotlib.colors as mc
    r, g, b = mc.to_rgb(c)
    t = (1.0, 1.0, 1.0) if f > 0 else (0.0, 0.0, 0.0)
    f = abs(f)
    return (r + (t[0] - r) * f, g + (t[1] - g) * f, b + (t[2] - b) * f)


def goodput_figure(metric, ylabel, out, fmt, systems=SYSTEMS, rejection=True, panels=None, bar_scale=1.0):
    """Per system two adjacent bars: goodput (solid system colour, black outline, left axis, own range per
    panel because the fleets differ ~7x) and rejection rate (right axis, 0-100 %), drawn as a pale tint of
    the system colour with a fine diagonal hatch and outline in a darker shade of the same colour, so the
    pair reads as one system and the rejection bar recedes behind the goodput bar (author 2026-12-16)."""
    df = goodput_data()
    df[df.metric.isin([metric] + (["rejection_pct"] if rejection else [])) & df.system.isin(systems)].round(3).to_csv(out + ".csv", index=False)
    plt.rcParams.update(ps.STYLE); plt.rcParams.update(ps.SANS)
    plt.rcParams["hatch.linewidth"] = 0.5
    n = len(systems)
    panels = panels or PANELS
    npan = len(panels)
    fig, axes = plt.subplots(1, npan, figsize=(0.45 + npan * (0.40 * n + 0.40), 1.9))
    w = 0.38 * 0.30 / 0.40 * bar_scale  # wider panels, same physical bar width (author); bar_scale widens bars
    for k, (ax, (title, b)) in enumerate(zip(axes, panels)):
        sub = df[df.budget == b]
        g = sub[(sub.metric == metric) & sub.system.isin(systems)]
        top = g.value.max()
        ax2 = ax.twinx() if rejection else None
        labels = []
        for i, lab in enumerate(systems):
            q = g[g.system == lab]
            r = sub[(sub.metric == "rejection_pct") & (sub.system == lab)]
            lab_txt = lab.replace("Llumnix SLO", "Llumnix\nSLO")
            if q.empty or q.n_repeats.iloc[0] == 0:
                ax.text(i, 0.03 * top, "n/a", ha="center", va="bottom", fontsize=6, color="#666")
                labels.append(lab_txt)
                continue
            v = q.value.iloc[0]; rv = r.value.iloc[0]
            c = COLOR[lab]; dark = _mix(c, -0.45)
            xg = i - w / 2 if rejection else i
            ax.bar(xg, v, w, color=_mix(c, 0.55) if rejection else c, edgecolor="black", linewidth=0.6, zorder=2)
            ax.text(xg, v + 0.02 * top, fmt(v), ha="center", va="bottom", fontsize=5, zorder=3)
            if rejection:
                ax2.bar(i + w / 2, rv, w, color=c, edgecolor=dark, hatch="////", linewidth=0.6, zorder=2)
                ax2.text(i + w / 2, rv + 2, f"{rv:.0f}%", ha="center", va="bottom", fontsize=5, color="#333", zorder=3)
            labels.append(lab_txt)  # no "(sim)" mark (author; stated on the slide)
        ax.set_xticks(range(n)); ax.set_xticklabels(labels, fontsize=5.3)
        ax.set_xlim(-0.6, n - 0.4); ax.set_ylim(0, top * 1.18)
        if rejection:
            ax2.set_ylim(0, 118); ax2.set_yticks([0, 25, 50, 75, 100])
            ax2.tick_params(axis="y", labelsize=6.5)
        if metric == "goodput_tok_s":
            ax.yaxis.set_major_formatter(ps.kfmt())
        ax.set_title(SHORT_TITLE[b], fontsize=7, pad=3)
        ax.grid(True, axis="y", **ps.GRID); ax.set_axisbelow(True)
        if k == npan - 1 and rejection:
            ax2.set_ylabel("Rejection rate (%)", fontsize=7)
    axes[0].set_ylabel(ylabel)
    keys = [Patch(facecolor=COLOR[s], edgecolor="black", linewidth=0.6, label=s) for s in systems]
    if rejection:
        keys += [Patch(facecolor=_mix("#999999", 0.55), edgecolor="black", linewidth=0.6, label=ylabel.split(" (")[0] + " (left axis)"),
                 Patch(facecolor="#999999", edgecolor=_mix("#999999", -0.45), hatch="////", linewidth=0.6,
                       label="Rejection rate (right axis)")]
    fig.legend(handles=keys, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=len(keys), fontsize=ps.KEY_FS - 0.5,
               frameon=False, handler_map=ps.square_handler(keys), **ps.KEY_SQUARE, columnspacing=0.8)
    fig.tight_layout(rect=(0, 0, 1, 0.88), pad=0.2, w_pad=1.0)
    fig.savefig(out + ".png", dpi=300)
    ps.save(fig, out + ".pdf")


# failure points to emphasise on the slide version (author's story, 2026-12-16): over-admission (admitted
# attainment low) and over-rejection (rejection high)
HIGHLIGHT = {("70b", "vLLM", "admitted_slo_pct"), ("std", "vLLM", "admitted_slo_pct"), ("half", "vLLM", "admitted_slo_pct"),
             ("70b", "Llumnix SLO", "admitted_slo_pct"), ("70b", "PolyServe", "admitted_slo_pct"),
             ("std", "llm-d", "rejection_pct")}


def admitted_figure(out, systems=SYSTEMS, highlight=False, panels=None):
    """Admitted SLO attainment (solid, black outline) and rejection rate (pale tint, darker hatch) per system,
    one shared 0-100 % axis, the same style and panel sizing as goodput_figure."""
    df = data()
    df[df.system.isin(systems)].round(3).to_csv(out + ".csv", index=False)
    plt.rcParams.update(ps.STYLE); plt.rcParams.update(ps.SANS)
    plt.rcParams["hatch.linewidth"] = 0.5
    n = len(systems)
    panels = panels or PANELS
    npan = len(panels)
    fig, axes = plt.subplots(1, npan, figsize=(0.45 + npan * (0.40 * n + 0.30), 1.9), sharey=True)
    w = 0.38 * 0.30 / 0.40
    for k, (ax, (title, b)) in enumerate(zip(axes, panels)):
        sub = df[df.budget == b]
        labels = []
        for i, lab in enumerate(systems):
            q = sub[sub.system == lab]
            a = q[q.metric == "admitted_slo_pct"]
            labels.append(lab.replace("Llumnix SLO", "Llumnix\nSLO"))
            if a.empty or a.n_repeats.iloc[0] == 0:
                ax.text(i, 3, "n/a", ha="center", va="bottom", fontsize=6, color="#666")
                continue
            av = a.value.iloc[0]; rv = q[q.metric == "rejection_pct"].value.iloc[0]
            c = COLOR[lab]
            # colours swapped (author 2026-12-16): admitted pale, rejection in the full system colour
            ax.bar(i - w / 2, av, w, color=_mix(c, 0.55), edgecolor="black", linewidth=0.6, zorder=2)
            ax.bar(i + w / 2, rv, w, color=c, edgecolor=_mix(c, -0.45), hatch="////", linewidth=0.6, zorder=2)
            for x, v, m, col in ((i - w / 2, av, "admitted_slo_pct", "black"), (i + w / 2, rv, "rejection_pct", "#333")):
                hl = highlight and (b, lab, m) in HIGHLIGHT
                ax.text(x, v + (9.5 if hl else 2), f"{v:.0f}" if m == "admitted_slo_pct" else f"{v:.0f}%", ha="center", va="bottom",
                        fontsize=5.5 if hl else 5, color="#c0392b" if hl else col,
                        fontweight="bold" if hl else "normal", zorder=4)
                if hl:
                    ax.add_patch(plt.Rectangle((x - w / 2 - 0.05, -1), w + 0.10, v + 8, fill=False,
                                               edgecolor="#c0392b", linewidth=1.1, zorder=3, clip_on=False))
        ax.set_xticks(range(n)); ax.set_xticklabels(labels, fontsize=5.3)
        ax.set_xlim(-0.6, n - 0.4); ax.set_ylim(0, 115); ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_title(SHORT_TITLE[b], fontsize=7, pad=3)
        ax.grid(True, axis="y", **ps.GRID); ax.set_axisbelow(True)
    axes[0].set_ylabel("Admitted SLO attainment /\nRejection rate (%)", linespacing=1.15)
    keys = [Patch(facecolor=COLOR[s], edgecolor="black", linewidth=0.6, label=s) for s in systems]
    keys += [Patch(facecolor=_mix("#999999", 0.55), edgecolor="black", linewidth=0.6, label="Admitted SLO attainment"),
             Patch(facecolor="#999999", edgecolor=_mix("#999999", -0.45), hatch="////", linewidth=0.6,
                   label="Rejection rate")]
    fig.legend(handles=keys, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=len(keys), fontsize=ps.KEY_FS - 0.5,
               frameon=False, handler_map=ps.square_handler(keys), **ps.KEY_SQUARE, columnspacing=0.8)
    fig.tight_layout(rect=(0, 0, 1, 0.88), pad=0.2, w_pad=0.8)
    fig.savefig(out + ".png", dpi=300)
    ps.save(fig, out + ".pdf")


def dual_goodput_figure(out, systems=SYSTEMS, panels=None):
    """Per system two adjacent bars: request goodput (pale tint, black outline, left axis) and token goodput
    (full system colour with a dot pattern, right axis); dots, not the rejection bars' diagonal hatch, so the
    two figures cannot be confused (author 2026-12-16). Each panel has its own ranges."""
    df = goodput_data()
    df[df.metric.isin(["req_goodput_rps", "goodput_tok_s"]) & df.system.isin(systems)].round(3).to_csv(out + ".csv", index=False)
    plt.rcParams.update(ps.STYLE); plt.rcParams.update(ps.SANS)
    plt.rcParams["hatch.linewidth"] = 0.6
    n = len(systems)
    panels = panels or PANELS
    npan = len(panels)
    fig, axes = plt.subplots(1, npan, figsize=(0.55 + npan * (0.40 * n + 0.50), 1.9))
    w = 0.38 * 0.30 / 0.40
    for k, (ax, (title, b)) in enumerate(zip(axes, panels)):
        sub = df[df.budget == b]
        rq = sub[(sub.metric == "req_goodput_rps") & sub.system.isin(systems)]
        tk = sub[(sub.metric == "goodput_tok_s") & sub.system.isin(systems)]
        rtop, ttop = rq.value.max(), tk.value.max()
        ax2 = ax.twinx()
        labels = []
        for i, lab in enumerate(systems):
            labels.append(lab.replace("Llumnix SLO", "Llumnix\nSLO"))
            a = rq[rq.system == lab]
            if a.empty or a.n_repeats.iloc[0] == 0:
                ax.text(i, 0.03 * rtop, "n/a", ha="center", va="bottom", fontsize=6, color="#666")
                continue
            rv = a.value.iloc[0]; tv = tk[tk.system == lab].value.iloc[0]
            c = COLOR[lab]
            ax.bar(i - w / 2, rv, w, color=_mix(c, 0.55), edgecolor="black", linewidth=0.6, zorder=2)
            ax.text(i - w / 2, rv + 0.02 * rtop, f"{rv:.1f}", ha="center", va="bottom", fontsize=5, zorder=3)
            ax2.bar(i + w / 2, tv, w, color=c, edgecolor=_mix(c, -0.5), hatch="....", linewidth=0.6, zorder=2)
            lift = 0.08 if abs(rv / rtop - tv / ttop) < 0.12 else 0.02  # avoid overlapping the left bar's number
            ax2.text(i + w / 2, tv + lift * ttop, f"{tv/1000:.1f}k", ha="center", va="bottom", fontsize=5, color="#333", zorder=3)
        ax.set_xticks(range(n)); ax.set_xticklabels(labels, fontsize=5.3)
        ax.set_xlim(-0.6, n - 0.4); ax.set_ylim(0, rtop * 1.25); ax2.set_ylim(0, ttop * 1.25)
        ax2.yaxis.set_major_formatter(ps.kfmt()); ax2.tick_params(axis="y", labelsize=6.5)
        ax.set_title(SHORT_TITLE[b], fontsize=7, pad=3)
        ax.grid(True, axis="y", **ps.GRID); ax.set_axisbelow(True)
        if k == npan - 1:
            ax2.set_ylabel("Token goodput (tokens/s)", fontsize=7)
    axes[0].set_ylabel("Request goodput (req/s)")
    keys = [Patch(facecolor=COLOR[s], edgecolor="black", linewidth=0.6, label=s) for s in systems]
    keys += [Patch(facecolor=_mix("#999999", 0.55), edgecolor="black", linewidth=0.6, label="Request goodput (left axis)"),
             Patch(facecolor="#999999", edgecolor=_mix("#999999", -0.5), hatch="....", linewidth=0.6,
                   label="Token goodput (right axis)")]
    fig.legend(handles=keys, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=len(keys), fontsize=ps.KEY_FS - 0.5,
               frameon=False, handler_map=ps.square_handler(keys), **ps.KEY_SQUARE, columnspacing=0.8)
    fig.tight_layout(rect=(0, 0, 1, 0.88), pad=0.2, w_pad=1.0)
    fig.savefig(out + ".png", dpi=300)
    ps.save(fig, out + ".pdf")

if __name__ == "__main__":
    goodput_figure("goodput_tok_s", "Token goodput (tokens/s)", os.path.join(HERE, "token_goodput_1x3"),
                   lambda v: f"{v/1000:.1f}k")
    goodput_figure("req_goodput_rps", "Request goodput (req/s)", os.path.join(HERE, "request_goodput_1x3"),
                   lambda v: f"{v:.1f}")
    goodput_figure("req_goodput_rps", "Request goodput (req/s)", os.path.join(HERE, "request_goodput_1x3_baselines"),
                   lambda v: f"{v:.1f}", systems=[s for s in SYSTEMS if s != "FluidServe"])
    BASE = [s for s in SYSTEMS if s != "FluidServe"]
    goodput_figure("req_goodput_rps", "Request goodput (req/s)", os.path.join(HERE, "request_goodput_1x3_baselines_goodput_only"),
                   lambda v: f"{v:.1f}", systems=BASE, rejection=False)
    admitted_figure(os.path.join(HERE, "admitted_rejection_1x3_v2"))
    admitted_figure(os.path.join(HERE, "admitted_rejection_1x3_baselines"), systems=BASE)
    P2 = [p for p in PANELS if p[1] != "half"]  # 70B and 8B standard only (author 2026-12-16)
    admitted_figure(os.path.join(HERE, "admitted_rejection_1x2_baselines"), systems=BASE, panels=P2)
    goodput_figure("req_goodput_rps", "Request goodput (req/s)", os.path.join(HERE, "request_goodput_1x2_baselines"),
                   lambda v: f"{v:.1f}", systems=BASE, panels=P2, bar_scale=1.3)  # bars 1.3x wider (author)
    goodput_figure("req_goodput_rps", "Request goodput (req/s)", os.path.join(HERE, "request_goodput_1x2_baselines_goodput_only"),
                   lambda v: f"{v:.1f}", systems=BASE, rejection=False, panels=P2, bar_scale=1.3)
    dual_goodput_figure(os.path.join(HERE, "request_token_goodput_1x2_baselines"), systems=BASE, panels=P2)
    # highlighted version dropped (author 2026-12-16): admitted_figure(..., "admitted_rejection_1x3_baselines_hl", highlight=True)
