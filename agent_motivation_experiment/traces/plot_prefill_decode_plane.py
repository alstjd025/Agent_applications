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


def summary(name, unit, inp, out, n=None, note=""):
    inp, out = np.asarray(inp, float), np.asarray(out, float)
    qi, qo = np.percentile(inp, [25, 50, 75]), np.percentile(out, [25, 50, 75])
    return dict(workload=name, unit=unit, n=n or len(inp),
                in_p25=qi[0], in_p50=qi[1], in_p75=qi[2], in_mean=inp.mean(),
                out_p25=qo[0], out_p50=qo[1], out_p75=qo[2], out_mean=out.mean(), note=note)


def from_table(t, src, app, name):
    r = t[(t.source == src) & (t.application == app)].iloc[0]
    return dict(workload=name, unit="request", n=int(r.n),
                **{k: float(r[k]) for k in ("in_p25", "in_p50", "in_p75", "in_mean",
                                            "out_p25", "out_p50", "out_p75", "out_mean")},
                note=str(r.note) if isinstance(r.note, str) else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default=os.path.join(HERE, "plots", "length_table.csv"))
    ap.add_argument("--cache", default="/home/nxclab/scratch/trace_plane")
    ap.add_argument("--out", default=os.path.join(HERE, "plots", "prefill_decode_plane"))
    a = ap.parse_args()
    os.makedirs(a.cache, exist_ok=True)

    t = pd.read_csv(a.table)
    rows = [
        from_table(t, "Azure LLM 2023", "code", "Azure LLM 2023 code"),
        from_table(t, "Azure LLM 2023", "conversation", "Azure LLM 2023 conversation"),
        from_table(t, "BurstGPT", "ChatGPT / API log", "BurstGPT ChatGPT (API)"),
        from_table(t, "BurstGPT", "ChatGPT / Conversation log", "BurstGPT ChatGPT (conversation)"),
        from_table(t, "Mooncake (Kimi)", "conversation", "Mooncake conversation"),
        from_table(t, "Mooncake (Kimi)", "tool & agent", "Mooncake tool & agent"),
    ]
    P, C, K = copilot(a.cache)
    rows.append(summary("Copilot coding agent", "LLM call", P, C, note="prompt includes prefix-cached tokens"))
    rows.append(summary("Copilot coding agent (uncached prompt)", "LLM call", P - K, C,
                        note="prompt minus cached tokens"))
    dp, da, ds = deepresearch(a.cache)
    rows.append(summary("DeepResearch Bench", "task", dp, da,
                        note="4 systems x 100 tasks pooled; Llama-3 tokenizer; output = final report"))
    for s in DRB_SYSTEMS:
        m = ds == s
        rows.append(summary(f"DeepResearch Bench / {s}", "task", dp[m], da[m], note="per system, not drawn"))
    df = pd.DataFrame(rows)
    df.round(1).to_csv(a.out + ".csv", index=False)

    # ---- figure ----
    plt.rcParams.update({"font.family": "serif", "font.size": 8, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(6.0, 4.6))
    style = {  # colour, marker
        "Azure LLM 2023 code": ("#1f77b4", "o"),
        "Azure LLM 2023 conversation": ("#6baed6", "o"),
        "BurstGPT ChatGPT (API)": ("#d62728", "o"),
        "BurstGPT ChatGPT (conversation)": ("#ff9896", "o"),
        "Mooncake conversation": ("#2ca02c", "o"),
        "Mooncake tool & agent": ("#98df8a", "o"),
        "Copilot coding agent": ("#9467bd", "s"),
        "DeepResearch Bench": ("#ff7f0e", "D"),
    }
    label_off = {  # text offset in points, chosen so labels do not collide
        "Azure LLM 2023 code": (6, -10),
        "Azure LLM 2023 conversation": None,
        "BurstGPT ChatGPT (API)": (-6, -12),
        "BurstGPT ChatGPT (conversation)": (-8, 8),
        "Mooncake conversation": (6, 6),
        "Mooncake tool & agent": (6, -11),
        "Copilot coding agent": None,
        "DeepResearch Bench": (8, 4),
    }
    for _, r in df.iterrows():
        if r.workload not in style:
            continue
        col, mk = style[r.workload]
        ax.errorbar(r.in_p50, r.out_p50,
                    xerr=[[r.in_p50 - r.in_p25], [r.in_p75 - r.in_p50]],
                    yerr=[[r.out_p50 - r.out_p25], [r.out_p75 - r.out_p50]],
                    fmt=mk, color=col, ms=6, mec="white", mew=0.8, elinewidth=1.0, capsize=2, zorder=3,
                    label=r.workload)
        ax.plot(r.in_mean, r.out_mean, mk, mfc="none", mec=col, ms=6, mew=1.0, zorder=3)
        if label_off[r.workload] is None:
            continue
        dx, dy = label_off[r.workload]
        ax.annotate(r.workload, (r.in_p50, r.out_p50), xytext=(dx, dy), textcoords="offset points",
                    ha="left" if dx > 0 else "right", fontsize=7, color="#222")
    # Copilot uncached prompt: median only, joined to the total-prompt median
    cu = df[df.workload == "Copilot coding agent (uncached prompt)"].iloc[0]
    ct = df[df.workload == "Copilot coding agent"].iloc[0]
    ax.plot([ct.in_p50, cu.in_p50], [ct.out_p50, cu.out_p50], ":", color="#9467bd", lw=1, zorder=2)
    ax.plot(cu.in_p50, cu.out_p50, "s", mfc="none", mec="#9467bd", ms=6, mew=1.0, zorder=3)
    arrow = dict(arrowstyle="-", color="#888", lw=0.6)
    # labels in crowded places are placed in empty space with a leader line
    for name, xy_text in (("Azure LLM 2023 conversation", (1300, 55)), ("Copilot coding agent", (22000, 1300))):
        r = df[df.workload == name].iloc[0]
        ax.annotate(name, (r.in_p50, r.out_p50), xytext=xy_text, fontsize=7, color="#222", arrowprops=arrow)
    ax.annotate("Copilot coding agent,\nuncached part of prompt only", (cu.in_p50, cu.out_p50), xytext=(1500, 1100),
                fontsize=7, color="#555", arrowprops=arrow)

    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(20, 3e5); ax.set_ylim(5, 5e4)
    ax.set_xlabel("input tokens per sample (prefill load)")
    ax.set_ylabel("output tokens per sample (decode load)")
    ax.grid(True, which="major", ls=":", lw=0.5, color="#bbb")
    ax.set_axisbelow(True)
    from matplotlib.lines import Line2D
    key = [Line2D([], [], marker="o", ls="", color="#555", label="one request"),
           Line2D([], [], marker="s", ls="", color="#555", label="one LLM call of an agent session"),
           Line2D([], [], marker="D", ls="", color="#555", label="one whole deep-research task"),
           Line2D([], [], marker="o", ls="", mfc="#555", mec="#555", label="filled = median, bars = p25-p75"),
           Line2D([], [], marker="o", ls="", mfc="none", mec="#555", label="hollow = mean")]
    ax.legend(handles=key, loc="upper right", frameon=False, fontsize=7)
    fig.text(0.01, 0.005,
             "Mooncake input and Copilot prompt include prefix-cached tokens. DeepResearch Bench: 4 systems x 100 tasks, "
             "Llama-3 tokenizer;\ninput is only the user question, output is the final report of a whole multi-call task.",
             fontsize=6, color="#555", va="bottom")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(a.out + ".png", dpi=200)
    fig.savefig(a.out + ".pdf")
    print(df[["workload", "unit", "n", "in_p50", "in_mean", "out_p50", "out_mean"]].round(0).to_string(index=False))


if __name__ == "__main__":
    main()
