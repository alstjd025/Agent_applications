#!/usr/bin/env python3
"""Place public LLM workloads on an input-length (prefill load) vs output-length (decode load) plane.

Purpose (2026-12-14, user request): see whether workloads/applications sit in different parts of
the plane before choosing quadrant thresholds. NO threshold is drawn here; the user chooses it.

Each workload is drawn as its median (filled marker) with the interquartile range as bars on both
axes, and its mean as a hollow marker of the same colour. The marker shape says what one sample is:
  circle  = one request as the trace records it (Azure 2023, BurstGPT, Mooncake)
  square  = one LLM call inside an agent session (GitHub Copilot coding agent)
  diamond = one whole deep-research task (DeepResearch Bench: user question -> final report)

Inputs:
  traces/plots/length_table.csv            from characterize_lengths.py (Azure, BurstGPT, Mooncake rows)
  traces/copilot_agent/raw/date.*.tar.gz   Copilot coding agent 2026 (Azure Public Dataset), 7 days
  traces/deepresearch_bench/raw/*.jsonl    DeepResearch Bench generated reports of 4 systems, 100 tasks each
Copilot and DeepResearch Bench are summarised here and cached under --cache (npz).

Caveats that the figure carries in its note:
  - Mooncake input and Copilot prompt include prefix-cached tokens; for Copilot the uncached part is
    also drawn (hollow square joined by a dotted line), Mooncake has no per-request cached count.
  - DeepResearch Bench text is tokenised with the Llama-3 tokenizer; the output is the final report
    of a whole multi-call task, and the input is only the user's question (search results that the
    agent read are not in the dataset).

Usage: python3 traces/plot_prefill_decode_plane.py [--cache DIR] [--out traces/plots/prefill_decode_plane]
"""
import argparse
import glob
import gzip
import json
import os
import tarfile
from multiprocessing import Pool

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import matplotlib.patches
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
TOKENIZER = ("/home/nxclab/.cache/huggingface/hub/models--meta-llama--Meta-Llama-3-70B-Instruct/snapshots/"
             "50fd307e57011801c7833c87efa1984ddf2db42f/tokenizer.json")
DRB_SYSTEMS = ["gemini-2.5-pro-deepresearch", "openai-deepresearch", "perplexity-Research", "grok-deeper-search"]


def _copilot_day(path):
    p, c, k = [], [], []
    with tarfile.open(path) as t:
        for m in t:
            if not m.name.endswith(".jsonl.gz"):
                continue
            with gzip.open(t.extractfile(m)) as f:
                for line in f:
                    s = json.loads(line)
                    for turn in s.get("turns") or []:
                        for call in turn.get("llm_calls") or []:
                            tk = call.get("tokens") or {}
                            if tk.get("prompt") is None or tk.get("completion") is None:
                                continue
                            p.append(tk["prompt"]); c.append(tk["completion"]); k.append(tk.get("cached") or 0)
    return np.array(p, np.int64), np.array(c, np.int64), np.array(k, np.int64)


def copilot(cache):
    f = os.path.join(cache, "copilot_calls.npz")
    if not os.path.exists(f):
        days = sorted(glob.glob(os.path.join(HERE, "copilot_agent/raw/date.*.tar.gz")))
        with Pool(len(days)) as pool:
            parts = pool.map(_copilot_day, days)
        np.savez_compressed(f, **{n: np.concatenate([x[i] for x in parts])
                                  for i, n in enumerate(("prompt", "completion", "cached"))})
    d = np.load(f)
    return d["prompt"], d["completion"], d["cached"]


def deepresearch(cache):
    f = os.path.join(cache, "drb.npz")
    if not os.path.exists(f):
        from tokenizers import Tokenizer
        tk = Tokenizer.from_file(TOKENIZER)
        P, A, S = [], [], []
        for s in DRB_SYSTEMS:
            for line in open(os.path.join(HERE, "deepresearch_bench/raw", s + ".jsonl")):
                r = json.loads(line)
                P.append(len(tk.encode(r["prompt"]).ids)); A.append(len(tk.encode(r["article"]).ids)); S.append(s)
        np.savez(f, prompt=np.array(P), article=np.array(A), system=np.array(S))
    d = np.load(f)
    return d["prompt"], d["article"], d["system"]


def raw_samples(cache):
    """Per-sample (input, output) arrays of every drawn workload, read from the raw traces."""
    S = {}
    for app, name in (("code", "Azure LLM 2023 code"), ("conv", "Azure LLM 2023 conversation")):
        d = pd.read_csv(os.path.join(HERE, f"azure/raw/2023/AzureLLMInferenceTrace_{app}.csv"))
        S[name] = (d.ContextTokens.values, d.GeneratedTokens.values, "request")
    d = pd.concat([pd.read_csv(os.path.join(HERE, f"burstgpt/raw/BurstGPT_without_fails_{k}.csv"),
                               usecols=["Model", "Request tokens", "Response tokens", "Log Type"]) for k in (1, 2, 3)])
    for lt, name in (("API log", "BurstGPT ChatGPT (API)"), ("Conversation log", "BurstGPT ChatGPT (conversation)")):
        g = d[(d.Model == "ChatGPT") & (d["Log Type"] == lt)]
        S[name] = (g["Request tokens"].values, g["Response tokens"].values, "request")
    for f, name in (("conversation", "Mooncake conversation"), ("toolagent", "Mooncake tool & agent")):
        r = [json.loads(l) for l in open(os.path.join(HERE, f"mooncake/raw/{f}_trace.jsonl"))]
        S[name] = (np.array([x["input_length"] for x in r]), np.array([x["output_length"] for x in r]), "request")
    P, C, K = copilot(cache)
    S["Copilot coding agent"] = (P, C, "LLM call")
    S["Copilot coding agent (uncached prompt)"] = (P - K, C, "LLM call")
    dp, da, _ = deepresearch(cache)
    S["DeepResearch Bench"] = (dp, da, "task")
    return S


def summary(name, unit, inp, out):
    inp, out = np.asarray(inp, float), np.asarray(out, float)
    li, lo = np.log10(np.maximum(inp, 1)), np.log10(np.maximum(out, 1))  # 0 tokens counted as 1
    return dict(workload=name, unit=unit, n=len(inp),
                in_mean=inp.mean(), in_std=inp.std(), in_p50=np.median(inp),
                out_mean=out.mean(), out_std=out.std(), out_p50=np.median(out),
                in_log10_std=li.std(), out_log10_std=lo.std(),
                in_zero=int((inp <= 0).sum()), out_zero=int((out <= 0).sum()))


STYLE = {  # colour, marker
    "Azure LLM 2023 code": ("#1f77b4", "o"),
    "Azure LLM 2023 conversation": ("#6baed6", "o"),
    "BurstGPT ChatGPT (API)": ("#d62728", "o"),
    "BurstGPT ChatGPT (conversation)": ("#ff9896", "o"),
    "Mooncake conversation": ("#2ca02c", "o"),
    "Mooncake tool & agent": ("#74c476", "o"),
    "Copilot coding agent": ("#9467bd", "s"),
    "Copilot coding agent (uncached prompt)": ("#9467bd", "s"),
    "DeepResearch Bench": ("#ff7f0e", "D"),
}
LABEL = {  # text position in data coordinates (None = next to the point)
    "Azure LLM 2023 code": (2300, 14),
    "Azure LLM 2023 conversation": (1300, 72),
    "BurstGPT ChatGPT (API)": (80, 30),
    "BurstGPT ChatGPT (conversation)": (40, 420),
    "Mooncake conversation": (26000, 230),
    "Mooncake tool & agent": (9500, 120),
    "Copilot coding agent": (110000, 2600),
    "Copilot coding agent (uncached prompt)": (12000, 4200),
    "DeepResearch Bench": (80, 16000),
}


LABEL_LIN = {  # label offsets in points per panel; None = not labelled in that panel
    "(a)": {"Copilot coding agent": (8, 8), "DeepResearch Bench": (10, -3)},
    "(b)": {"Azure LLM 2023 code": (60, -2), "Azure LLM 2023 conversation": (60, 22),
            "BurstGPT ChatGPT (API)": (60, 18), "BurstGPT ChatGPT (conversation)": (20, 60),
            "Mooncake conversation": (-10, 16), "Mooncake tool & agent": (8, -14),
            "Copilot coding agent (uncached prompt)": (8, 10)},
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="/home/nxclab/scratch/trace_plane")
    ap.add_argument("--out", default=os.path.join(HERE, "plots", "prefill_decode_plane"))
    ap.add_argument("--cross-in", type=float, default=4000,
                    help="input tokens where the vertical axis crosses (provisional, the user chooses)")
    ap.add_argument("--cross-out", type=float, default=1000,
                    help="output tokens where the horizontal axis crosses (provisional, the user chooses)")
    a = ap.parse_args()
    os.makedirs(a.cache, exist_ok=True)
    S = raw_samples(a.cache)
    df = pd.DataFrame([summary(k, u, i, o) for k, (i, o, u) in S.items()])
    df.round(3).to_csv(a.out + ".csv", index=False)

    plt.rcParams.update({"font.family": "serif", "font.size": 8, "pdf.fonttype": 42})
    # Linear axes (user decision 2026-12-14: no log axes). Marker = arithmetic mean, shaded ellipse =
    # mean +- 1 standard deviation on each axis. Token counts cannot be negative, so the part of an
    # ellipse below 0 is cut at the axes. Panel (a) shows the whole range, panel (b) the region
    # near the origin where six of the nine points sit.
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 5.2))
    panels = [(axes[0], (0, 140000), (0, 28000), "(a) whole range"),
              (axes[1], (0, 16000), (0, 2000), "(b) near the origin")]
    t = np.linspace(0, 2 * np.pi, 300)
    for ax, xl, yl, title in panels:
        for _, r in df.iterrows():
            col, mk = STYLE[r.workload]
            unc = "uncached" in r.workload
            ex = r.in_mean + r.in_std * np.cos(t); ey = r.out_mean + r.out_std * np.sin(t)
            ex, ey = np.maximum(ex, 0), np.maximum(ey, 0)
            if unc:
                ax.plot(ex, ey, "--", color=col, lw=0.8, alpha=0.7, zorder=1)
            else:
                ax.fill(ex, ey, color=col, alpha=0.14, lw=0, zorder=1)
            ax.plot(r.in_mean, r.out_mean, mk, color=col if not unc else "white", mec=col, ms=6, mew=1.2, zorder=3)
            if xl[0] <= r.in_mean <= xl[1] and yl[0] <= r.out_mean <= yl[1]:
                name = "Copilot, uncached prompt only" if unc else r.workload
                if r.workload not in LABEL_LIN[title[:3]]:
                    continue
                tx, ty = LABEL_LIN[title[:3]][r.workload]
                ax.annotate(name, (r.in_mean, r.out_mean), xytext=(tx, ty), textcoords="offset points",
                            fontsize=7, color="#222", ha="left" if tx >= 0 else "right",
                            arrowprops=dict(arrowstyle="-", color="#999", lw=0.5), zorder=4)
        ax.set_xlim(*xl); ax.set_ylim(*yl)
        # quadrant lines through the crossing point
        ax.axvline(a.cross_in, color="#222", lw=1.0, zorder=2)
        ax.axhline(a.cross_out, color="#222", lw=1.0, zorder=2)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v/1000:g}k" if v else "0"))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v/1000:g}k" if v else "0"))
        ax.grid(True, ls=":", lw=0.4, color="#ccc"); ax.set_axisbelow(True)
        ax.set_xlabel("input tokens per sample (prefill load)")
        ax.set_ylabel("output tokens per sample (decode load)")
        ax.set_title(title, fontsize=8, loc="left")
    # panel (a): mark the region drawn in panel (b)
    axes[0].add_patch(matplotlib.patches.Rectangle((0, 0), 16000, 2000, fill=False, ec="#555", lw=0.8, ls="-."))
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    key = [Line2D([], [], marker="o", ls="", color="#555", label="one request"),
           Line2D([], [], marker="s", ls="", color="#555", label="one LLM call of an agent session"),
           Line2D([], [], marker="D", ls="", color="#555", label="one whole deep-research task"),
           Patch(color="#555", alpha=0.2, label="marker = mean; shade = mean ± 1 std (cut at 0)")]
    axes[0].annotate("six request-level workloads\nand Copilot (uncached): see (b)", (8000, 1000), xytext=(30000, 6000),
                     fontsize=7, color="#222", arrowprops=dict(arrowstyle="-", color="#999", lw=0.5))
    axes[0].legend(handles=key, loc="upper right", frameon=False, fontsize=7)
    fig.text(0.01, 0.005,
             f"Black lines: input {a.cross_in:,.0f} and output {a.cross_out:,.0f} tokens (provisional quadrant lines). "
             "Mooncake input and Copilot prompt include prefix-cached tokens; dashed = Copilot prompt minus cached tokens.\n"
             "DeepResearch Bench: 4 systems × 100 tasks, Llama-3 tokenizer; one sample is a whole task "
             "(input = user question, output = final report).",
             fontsize=6.5, color="#555", va="bottom")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(a.out + ".png", dpi=200)
    fig.savefig(a.out + ".pdf")
    print(df.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
