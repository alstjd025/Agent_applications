#!/usr/bin/env python3
"""Place LLM workloads on an input-length (prefill load) vs output-length (decode load) plane.

Purpose (2026-12-14, user request): see whether workloads/applications sit in different parts of
the plane before choosing quadrant thresholds. The two axes cross at --cross-in / --cross-out,
which are provisional quadrant lines; the user chooses the final values.

Drawing (user decisions 2026-12-14): log axes; marker = arithmetic mean; shaded ellipse = +-1
standard deviation of log10(tokens) on each axis around the mean (on a log axis a linear +-1 std
would go below zero for 8 of the 9 trace workloads, so the spread is drawn as a factor).
Input length is the whole input including prefix-cached tokens (no cached/uncached split).
Marker shape says what one sample is:
  circle   = one request of a serving trace (Azure 2023, BurstGPT, Mooncake)
  square   = one LLM call inside an agent session (GitHub Copilot coding agent)
  diamond  = one whole deep-research task (DeepResearch Bench: user question -> final report)
  triangle = one example of a training dataset, not a serving trace (LongWriter-6k, OpenThoughts3)

Inputs (under traces/):
  azure/raw/2023/AzureLLMInferenceTrace_{code,conv}.csv
  burstgpt/raw/BurstGPT_without_fails_{1,2,3}.csv          ChatGPT rows, API / Conversation log
  mooncake/raw/{conversation,toolagent}_trace.jsonl
  copilot_agent/raw/date.*.tar.gz                           Copilot coding agent 2026, 7 days, every LLM call
  deepresearch_bench/raw/*.jsonl                            4 systems x 100 tasks
  longwriter/raw/long.jsonl                                 LongWriter-6k (zai-org), all 6,000 examples
  openthoughts/raw/train-000NN-of-00120.parquet             OpenThoughts3-1.2M shards 0,10,...,110,119;
      1,000 rows sampled per shard (seed 0). Each shard holds one domain, so the sample is
      code 3,000 / math 8,000 / science 2,000 rows; the three domains are drawn as separate points
Text datasets are tokenised with the Llama-3 tokenizer. Derived arrays are cached under --cache.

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



def text_datasets(cache):
    """LongWriter-6k (all) and OpenThoughts3 (domain-balanced sample): input and output token counts."""
    f = os.path.join(cache, "lw_ot3.npz")
    if not os.path.exists(f):
        import pyarrow.parquet as pq
        from tokenizers import Tokenizer
        tk = Tokenizer.from_file(TOKENIZER)
        n = lambda xs: np.array([len(e.ids) for e in tk.encode_batch(xs)])
        rows = [json.loads(l) for l in open(os.path.join(HERE, "longwriter/raw/long.jsonl"))]
        lw_in = n([" ".join(m["content"] for m in r["messages"] if m["role"] != "assistant") for r in rows])
        lw_out = n([" ".join(m["content"] for m in r["messages"] if m["role"] == "assistant") for r in rows])
        rng = np.random.default_rng(0)
        oi, oo, od = [], [], []
        for p in sorted(glob.glob(os.path.join(HERE, "openthoughts/raw/train-*.parquet"))):
            t = pq.read_table(p, columns=["domain", "conversations"])
            sub = t.take(rng.choice(t.num_rows, 1000, replace=False)).to_pylist()
            oi += list(n([" ".join(x["value"] for x in r["conversations"] if x["from"] != "gpt") for r in sub]))
            oo += list(n([" ".join(x["value"] for x in r["conversations"] if x["from"] == "gpt") for r in sub]))
            od += [r["domain"] for r in sub]
        np.savez(f, lw_in=lw_in, lw_out=lw_out, ot_in=np.array(oi), ot_out=np.array(oo), ot_dom=np.array(od))
    d = np.load(f)
    return (d["lw_in"], d["lw_out"]), (d["ot_in"], d["ot_out"], d["ot_dom"])


def _openswe_file(path):
    """Per-LLM-call (input, output, effort) of one Open-SWE-Traces parquet file.

    One assistant message = one LLM call. Input = the tool definitions (the `tools`
    field, which a serving stack puts into the prompt) plus every earlier message of
    the trajectory, including earlier reasoning text (author's decision 2026-12-14).
    Output = that assistant message's reasoning + content + tool calls (name and
    arguments). Chat-template tokens are not counted. Effort is read from the
    metadata, not from the directory name (a file under thinking-low/ is labelled
    medium in its metadata).
    """
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(TOKENIZER)
    t = pq.read_table(path, columns=["messages", "tools", "metadata"]).to_pylist()
    texts, owner = [], []
    for ti, r in enumerate(t):
        texts.append("\n".join(r["tools"] or [])); owner.append((ti, -1, "tools"))
        for mi, m in enumerate(r["messages"]):
            calls = " ".join((c["function"]["name"] or "") + " " + (c["function"]["arguments"] or "")
                             for c in (m.get("tool_calls") or []))
            texts.append("\n".join(x for x in ((m.get("reasoning_content") or ""), (m.get("content") or ""), calls) if x))
            owner.append((ti, mi, m["role"]))
    ntok = [len(e.ids) for e in tk.encode_batch(texts)]
    I, O, E = [], [], []
    pos = 0
    for ti, r in enumerate(t):
        tools_n = ntok[pos]; pos += 1
        eff = ((r["metadata"] or {}).get("teacher_model") or {}).get("reasoning_effort") or "unknown"
        acc = tools_n
        for mi, m in enumerate(r["messages"]):
            k = ntok[pos]; pos += 1
            if m["role"] == "assistant":
                I.append(acc); O.append(k); E.append(eff)
            acc += k
    return np.array(I), np.array(O), np.array(E)


def open_swe(cache):
    f = os.path.join(cache, "openswe_openhands_calls.npz")
    if not os.path.exists(f):
        files = sorted(glob.glob(os.path.join(HERE, "open_swe_traces/raw/*.parquet")))
        with Pool(8) as pool:
            parts = pool.map(_openswe_file, files)
        np.savez(f, inp=np.concatenate([x[0] for x in parts]), out=np.concatenate([x[1] for x in parts]),
                 effort=np.concatenate([x[2] for x in parts]))
    d = np.load(f)
    return d["inp"], d["out"], d["effort"]


def _docblocks_file(path):
    """Input = `sources` (the source document), output = `references` (the human
    translation); every example as it is, documents and chunks alike (author's
    decision 2026-12-14). No instruction text is added."""
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(TOKENIZER)
    t = pq.read_table(path, columns=["sources", "references"])
    src = [x or "" for x in t.column("sources").to_pylist()]
    ref = [x or "" for x in t.column("references").to_pylist()]
    return (np.array([len(e.ids) for e in tk.encode_batch(src)]),
            np.array([len(e.ids) for e in tk.encode_batch(ref)]))


def docblocks(cache):
    f = os.path.join(cache, "docblocks.npz")
    if not os.path.exists(f):
        files = sorted(glob.glob(os.path.join(HERE, "docblocks/raw/train-*.parquet")))
        assert len(files) == 29, f"expected 29 DocBlocks shards, found {len(files)}"
        with Pool(8) as pool:
            parts = pool.map(_docblocks_file, files)
        np.savez(f, inp=np.concatenate([x[0] for x in parts]), out=np.concatenate([x[1] for x in parts]))
    d = np.load(f)
    return d["inp"], d["out"]


def raw_samples(cache):
    """Per-sample (input, output, unit) of every drawn workload, read from the raw files."""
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
    P, C, _ = copilot(cache)
    S["Copilot coding agent"] = (P, C, "LLM call")
    dp, da, _ = deepresearch(cache)
    S["DeepResearch Bench"] = (dp, da, "task")
    (li, lo), (oi, oo, od) = text_datasets(cache)
    S["LongWriter-6k"] = (li, lo, "dataset example")
    for k in ("math", "code", "science"):  # one point per domain; shards hold one domain each
        S[f"OpenThoughts3 {k}"] = (oi[od == k], oo[od == k], "dataset example")
    oi, oo, oe = open_swe(cache)
    for e in ("low", "medium", "xhigh"):  # effort as the metadata states it; "low" is absent there
        if (oe == e).any():
            S[f"Open-SWE-Traces OpenHands {e}"] = (oi[oe == e], oo[oe == e], "LLM call")
    # Chutes trace (Harvard, 2026), requests of chute cce76117-... = Qwen/Qwen3-VL-235B-A22B-Thinking,
    # extracted remotely by /home/nxclab/scratch/trace_plane/chutes_extract.py. Rows whose it/ot are
    # missing (112,879 of 844,113) cannot be placed and are left out.
    c = pd.read_parquet(os.path.join(cache, "chutes_qwen3vl_thinking.parquet"))
    c = c[c.it.notna() & c.ot.notna()]
    S["Chutes Qwen3-VL-235B-Thinking"] = (c.it.values, c.ot.values, "request")
    di, do = docblocks(cache)
    S["DocBlocks translation"] = (di, do, "dataset example")
    return S


def summary(name, unit, inp, out):
    inp, out = np.asarray(inp, float), np.asarray(out, float)
    li, lo = np.log10(np.maximum(inp, 1)), np.log10(np.maximum(out, 1))  # 0 tokens counted as 1
    return dict(workload=name, unit=unit, n=len(inp),
                in_mean=inp.mean(), in_std=inp.std(), in_p50=np.median(inp),
                out_mean=out.mean(), out_std=out.std(), out_p50=np.median(out), out_max=out.max(),
                in_log10_std=li.std(), out_log10_std=lo.std(),
                in_zero=int((inp <= 0).sum()), out_zero=int((out <= 0).sum()))


STYLE = {  # colour, marker, label position (data coordinates)
    "Azure LLM 2023 code": ("#1f77b4", "o", (6000, 14)),
    "Azure LLM 2023 conversation": ("#6baed6", "o", (1400, 420)),
    "BurstGPT ChatGPT (API)": ("#d62728", "o", (60, 25)),
    "BurstGPT ChatGPT (conversation)": ("#ff9896", "o", (40, 330)),
    "Mooncake conversation": ("#2ca02c", "o", (20000, 260)),
    "Mooncake tool & agent": ("#74c476", "o", (12000, 60)),
    "Copilot coding agent": ("#9467bd", "s", (25000, 2600)),
    "DeepResearch Bench": ("#ff7f0e", "D", (14, 2500)),
    "LongWriter-6k": ("#8c564b", "^", (500, 3000)),
    "OpenThoughts3 math": ("#e377c2", "^", (14, 40000)),
    "OpenThoughts3 code": ("#bcbd22", "^", (1500, 30000)),
    "OpenThoughts3 science": ("#17becf", "^", (1300, 6600)),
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
    fig, ax = plt.subplots(figsize=(6.6, 5.8))
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(10, 1e6); ax.set_ylim(1, 1e5)
    t = np.linspace(0, 2 * np.pi, 200)
    for _, r in df.iterrows():
        if r.workload not in STYLE:
            continue
        col, mk, (tx, ty) = STYLE[r.workload]
        cx, cy = np.log10(r.in_mean), np.log10(r.out_mean)
        ax.fill(10 ** (cx + r.in_log10_std * np.cos(t)), 10 ** (cy + r.out_log10_std * np.sin(t)),
                color=col, alpha=0.15, lw=0, zorder=1)
        ax.plot(r.in_mean, r.out_mean, mk, color=col, mec="white", mew=0.7, ms=7, zorder=3)
        ax.annotate(r.workload, (r.in_mean, r.out_mean), xytext=(tx, ty), fontsize=7, color="#222",
                    arrowprops=dict(arrowstyle="-", color="#999", lw=0.5), zorder=4)

    # axes cross inside the plot at the provisional quadrant lines
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_position(("data", a.cross_in))
    ax.spines["bottom"].set_position(("data", a.cross_out))
    ax.tick_params(axis="both", labelsize=7)
    ax.grid(True, which="major", ls=":", lw=0.4, color="#ccc"); ax.set_axisbelow(True)
    ax.text(1e6, a.cross_out * 1.12, "input tokens\n(prefill load) →", ha="right", va="bottom", fontsize=8)
    ax.text(a.cross_in * 1.15, 1e5, "output tokens\n(decode load) ↑", ha="left", va="top", fontsize=8)
    q = dict(fontsize=8, color="#888", style="italic")
    ax.text(14, 8e4, "short input, long output", va="top", **q)
    ax.text(9e5, 3e4, "long input, long output", ha="right", va="top", **q)
    ax.text(1500, 1.3, "short input, short output", ha="right", **q)
    ax.text(9e5, 1.3, "long input, short output", ha="right", **q)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    key = [Line2D([], [], marker="o", ls="", color="#555", label="one request (serving trace)"),
           Line2D([], [], marker="s", ls="", color="#555", label="one LLM call of an agent session"),
           Line2D([], [], marker="D", ls="", color="#555", label="one whole deep-research task"),
           Line2D([], [], marker="^", ls="", color="#555", label="one example of a training dataset"),
           Patch(color="#555", alpha=0.2, label="marker = mean; shade = ±1 std of log10(tokens)")]
    ax.legend(handles=key, loc="lower left", bbox_to_anchor=(0.0, 0.05), frameon=False, fontsize=7)
    fig.text(0.01, 0.005,
             f"Axes cross at input {a.cross_in:,.0f} / output {a.cross_out:,.0f} tokens (provisional). "
             "Input includes prefix-cached tokens. Shade radius is a factor (×/÷ 10^std).\n"
             "DeepResearch Bench: 4 systems × 100 tasks; input = user question, output = final report of the whole task. "
             "\nOpenThoughts3: outputs capped near 16K by its generator. "
             "Text datasets tokenised with the Llama-3 tokenizer.",
             fontsize=6, color="#555", va="bottom")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(a.out + ".png", dpi=200)
    fig.savefig(a.out + ".pdf")
    print(df.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
