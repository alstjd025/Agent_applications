#!/usr/bin/env python3
"""Per-request input (prompt) and output token length distributions of public LLM serving
traces and of this repository's own workloads, split by application where the trace allows.

Purpose (2026-12-14, user request): place workloads on a prefill-load vs decode-load plane.
The quadrant thresholds are NOT decided here; this script only produces the table the user
will read to choose them.

Sources (all under traces/, downloaded 2026-12-14 unless noted; *.csv are gitignored):
  azure/raw/2023/AzureLLMInferenceTrace_{code,conv}.csv       Azure LLM 2023 (Splitwise, ISCA'24)
  azure/raw/2024/AzureLLMInferenceTrace_{code,conv}_2024.csv  Azure LLM 2024 (DynamoLLM, HPCA'25), 1 week
  azure_lmm/raw/AzureLMMInferenceTrace_multimodal.csv.gz      Azure LMM 2025 (ModServe, SoCC'25)
  burstgpt/raw/BurstGPT_without_fails_{1,2,3}.csv             BurstGPT v2.0 (KDD'25), failed requests removed
  mooncake/raw/{conversation,toolagent,synthetic}_trace.jsonl  Mooncake/Kimi (FAST'25)
  our workloads: one measured run's metrics.csv (completed requests), class from task_id prefix

Output: a CSV with one row per (source, application) and the same table printed as markdown.
Usage: python3 traces/characterize_lengths.py --out traces/plots/length_table.csv [--ours <run dir>]
"""
import argparse
import gzip
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
Q = [0.25, 0.5, 0.75, 0.9, 0.99]


def stats(src, app, inp, out, note=""):
    inp = np.asarray(inp, dtype=float)
    out = np.asarray(out, dtype=float)
    ok = np.isfinite(inp) & np.isfinite(out) & (inp >= 0) & (out >= 0)
    inp, out = inp[ok], out[ok]
    r = {"source": src, "application": app, "n": int(len(inp))}
    for name, x in (("in", inp), ("out", out)):
        qs = np.quantile(x, Q) if len(x) else [np.nan] * len(Q)
        for q, v in zip(Q, qs):
            r[f"{name}_p{int(q * 100)}"] = round(float(v), 1)
        r[f"{name}_mean"] = round(float(x.mean()), 1) if len(x) else np.nan
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = out / np.maximum(inp, 1)
    r["out_over_in_p50"] = round(float(np.median(ratio)), 4) if len(ratio) else np.nan
    # token shares of the whole source/application: how much of the tokens are prompt vs output
    tot = inp.sum() + out.sum()
    r["out_token_share"] = round(float(out.sum() / tot), 4) if tot else np.nan
    r["note"] = note
    return r


def azure(path, src, app):
    d = pd.read_csv(path, usecols=["ContextTokens", "GeneratedTokens"])
    return [stats(src, app, d.ContextTokens, d.GeneratedTokens)]


def azure_lmm(path):
    d = pd.read_csv(path, usecols=["NumImages", "ContextTokens", "GeneratedTokens"])
    img = d.NumImages > 0
    return [stats("Azure LMM 2025", "with images", d.ContextTokens[img], d.GeneratedTokens[img],
                  "context tokens include image tokens"),
            stats("Azure LMM 2025", "text only", d.ContextTokens[~img], d.GeneratedTokens[~img])]


def burstgpt(paths):
    parts = [pd.read_csv(p, usecols=["Model", "Request tokens", "Response tokens", "Log Type"]) for p in paths]
    d = pd.concat(parts, ignore_index=True)
    rows = []
    for (m, lt), g in d.groupby(["Model", "Log Type"]):
        rows.append(stats("BurstGPT", f"{m} / {lt}", g["Request tokens"], g["Response tokens"],
                          "failed requests removed (without_fails files 1-3)"))
    return rows


def mooncake(path, app):
    inp, out, note = [], [], ""
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            inp.append(r.get("input_length"))
            out.append(r.get("output_length"))
    return [stats("Mooncake (Kimi)", app, inp, out, "input includes prefix-cached tokens")]


def ours(run_dir):
    d = pd.read_csv(os.path.join(run_dir, "metrics.csv"),
                    usecols=["task_id", "agent", "input_tokens", "output_tokens", "is_rejected", "is_error"])
    d = d[(d.agent == "request") & (d.is_rejected.astype(str) != "True") & (d.is_error.astype(str) != "True")]
    pre = d.task_id.astype(str).str.extract(r"^([a-z]+)")[0]
    cls = np.where(pre == "sg", "chat (ShareGPT)", np.where(pre == "sa", "deep research (Search Arena)",
                                                          "coding agent (SWE-bench transcripts)"))
    rows = []
    for c in ["chat (ShareGPT)", "deep research (Search Arena)", "coding agent (SWE-bench transcripts)"]:
        g = d[cls == c]
        rows.append(stats("this repo (paper workloads)", c, g.input_tokens, g.output_tokens,
                          f"completed requests of {os.path.basename(run_dir.rstrip('/'))}"))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "plots", "length_table.csv"))
    ap.add_argument("--ours", default=None, help="a measured run directory with metrics.csv")
    a = ap.parse_args()
    R = []
    P = lambda *x: os.path.join(HERE, *x)
    R += azure(P("azure/raw/2023/AzureLLMInferenceTrace_code.csv"), "Azure LLM 2023", "code")
    R += azure(P("azure/raw/2023/AzureLLMInferenceTrace_conv.csv"), "Azure LLM 2023", "conversation")
    R += azure(P("azure/raw/2024/AzureLLMInferenceTrace_code_2024.csv"), "Azure LLM 2024", "code")
    R += azure(P("azure/raw/2024/AzureLLMInferenceTrace_conv_2024.csv"), "Azure LLM 2024", "conversation")
    R += azure_lmm(P("azure_lmm/raw/AzureLMMInferenceTrace_multimodal.csv.gz"))
    R += burstgpt([P(f"burstgpt/raw/BurstGPT_without_fails_{i}.csv") for i in (1, 2, 3)])
    for n, app in (("conversation", "conversation"), ("toolagent", "tool & agent"), ("synthetic", "synthetic")):
        R += mooncake(P(f"mooncake/raw/{n}_trace.jsonl"), app)
    if a.ours:
        R += ours(a.ours)
    t = pd.DataFrame(R)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    t.to_csv(a.out, index=False)
    cols = ["source", "application", "n", "in_p25", "in_p50", "in_p75", "in_p90", "in_mean",
            "out_p25", "out_p50", "out_p75", "out_p90", "out_mean", "out_over_in_p50", "out_token_share"]
    print("| " + " | ".join(cols) + " |")
    print("|" + "---|" * len(cols))
    for _, row in t[cols].iterrows():
        print("| " + " | ".join(str(row[c]) for c in cols) + " |")
    print(f"\nwrote {a.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
