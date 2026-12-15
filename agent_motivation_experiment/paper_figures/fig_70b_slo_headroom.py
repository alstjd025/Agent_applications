#!/usr/bin/env python3
"""Paper figure + numbers (candidate, ATC '27 revision): did a system reject while it had room?

Llama-3.1-70B x 4 (TP=2), the mixed one-hour trace, the runs of 70b_admitted_rejection.pdf.

(a) SLO headroom of the admitted requests  ->  70b_slo_headroom.pdf / .csv
    Population: admitted requests that finished (not rejected, no error, a first token and >= 2
    output tokens). Per request:
      TTFT ratio = first-token latency / the request's TTFT budget
      TBT ratio  = mean inter-token time / the request's TBT budget, with the mean inter-token time
                   = (e2e latency - first-token latency) / (output tokens - 1); the client column
                   tbt_mean_ms is NOT used (it was half the true value; itl_ms in exp22 is this formula)
    Budgets from the run's workload_config.slo (chat 5 s / 50 ms, deepresearch 10 s / 100 ms,
    swe 7 s / 75 ms). Below 1 = budget left over, above 1 = SLO broken.

(b) Rejections made while an engine had room  ->  70b_reject_with_room.csv
    For each rejected request: is there at least one engine that, in a given second, has
      1. KV room: (1 - kv_cache_usage) x 584,928 tokens >= the request's prompt tokens, and
      2. a mean inter-token time in that second below the request's TBT budget
         (delta of vllm:inter_token_latency_seconds sum / delta of its count over the second; an
         engine that decoded nothing in that second counts as below the budget)?
    Two moments (author's decision 2026-12-15: "below" the budget, no extra margin):
      at_decision  the second in which the rejection came back (start_time + latency)
      any_wait     any second from arrival to the rejection
    584,928 tokens = num_total_gpu_tokens of one simulated 70B TP=2 B200 instance (BLIS status log,
    SIM-03 v6); the same simulator gives 1,037,648 for 8B, equal to the measured 8B scheduler's
    totalTokens of 2026-12-15, so the 70B value is taken as the real engine's.

    python3 paper_figures/fig_70b_slo_headroom.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import paper_style as ps  # noqa: E402

KV_TOKENS = 584928
PORTS = [8000, 8001, 8002, 8003]
SYSTEMS = [
    ("Llumnix SLO", "slo", ["261119_1929_exp168hr1_slot75inc_shift", "261119_2042_exp168hr2_slot75inc_shift"]),
    ("PolyServe", "polyserve", ["261122_0648_exp175hr1_polyservept75_shift", "261122_1040_exp175hr2_polyservept75_shift"]),
    ("llm-d", "llmd", ["261119_0834_exp167r1_llmdslot75_shift", "261119_1436_exp167r2_llmdslot75_shift"]),
    ("FluidServe", "fluidserve", ["261212_0047_exp181hr1_fsxdual62_shift"]),
]


def cls_of(tid):
    tid = str(tid)
    return "chat" if tid.startswith("sg") else ("deepresearch" if tid.startswith("sa") else "swe")


def requests(rd):
    cfg = json.load(open(os.path.join(rd, "run_config.json")))["workload_config"]["slo"]
    d = pd.read_csv(os.path.join(rd, "metrics.csv"), low_memory=False,
                    usecols=["task_id", "agent", "start_time", "latency", "input_tokens", "output_tokens",
                             "first_token_latency", "is_rejected", "is_error"])
    d = d[d.agent == "request"].copy()
    d["cls"] = d.task_id.map(cls_of)
    d["ttft_b"] = d.cls.map(lambda c: cfg[c]["ttft_ms"] / 1000.0)
    d["tbt_b"] = d.cls.map(lambda c: cfg[c]["tbt_ms"] / 1000.0)
    d["rej"] = d.is_rejected.astype(str).eq("True")
    d["err"] = d.is_error.astype(str).eq("True")
    for c in ("start_time", "latency", "input_tokens", "output_tokens", "first_token_latency"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    return d


def engine_seconds(rd, port):
    """Per whole second: kv usage fraction and mean inter-token time in that second (NaN = no decode)."""
    t, kv, s, c = [], [], [], []
    for line in open(os.path.join(rd, "server_metrics", f"engine_{port}.jsonl")):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if not r.get("ok", True) or r.get("t") is None:
            continue
        g = lambda key: next((v for k, v in r.items() if k.startswith(key) and v is not None), None)
        a, ss, cc = g("vllm:kv_cache_usage_perc"), g("vllm:inter_token_latency_seconds_sum"), g("vllm:inter_token_latency_seconds_count")
        if a is None or ss is None or cc is None:
            continue
        t.append(float(r["t"])); kv.append(float(a)); s.append(float(ss)); c.append(float(cc))
    e = pd.DataFrame({"t": t, "kv": kv, "s": s, "c": c}).sort_values("t")
    e["ds"], e["dc"] = e.s.diff(), e.c.diff()
    e["itl"] = np.where(e.dc > 0, e.ds / e.dc.where(e.dc > 0), np.nan)
    e["sec"] = e.t.astype(int)
    return e.groupby("sec").last()[["kv", "itl"]]


def reject_with_room(rd, d):
    eng = [engine_seconds(rd, p) for p in PORTS]
    secs = sorted(set.intersection(*[set(e.index) for e in eng]))
    idx = {s: i for i, s in enumerate(secs)}
    KV = np.stack([e.loc[secs, "kv"].to_numpy() for e in eng], 1)      # [sec, engine]
    ITL = np.stack([e.loc[secs, "itl"].to_numpy() for e in eng], 1)
    rej = d[d.rej & d.start_time.notna() & d.latency.notna()]
    at_dec = any_wait = n = 0
    for _, r in rej.iterrows():
        a, b = int(r.start_time), int(r.start_time + r.latency)
        rows = [idx[s] for s in range(a, b + 1) if s in idx]
        if not rows:
            continue
        n += 1
        free = (1.0 - KV[rows]) * KV_TOKENS >= (r.input_tokens if np.isfinite(r.input_tokens) else 0)
        low = np.where(np.isnan(ITL[rows]), True, ITL[rows] < r.tbt_b)
        ok = (free & low).any(axis=1)
        at_dec += bool(ok[-1]); any_wait += bool(ok.any())
    return dict(rejected_checked=n, rejected_total=int(d.rej.sum()),
                at_decision_pct=100.0 * at_dec / max(1, n), any_wait_pct=100.0 * any_wait / max(1, n))


def main():
    ratio_rows, room_rows = [], []
    for lab, ck, runs in SYSTEMS:
        for run in runs:
            rd = os.path.join(ROOT, "results", run)
            d = requests(rd)
            ok = (~d.rej & ~d.err & d.first_token_latency.notna() & (d.output_tokens >= 2) & d.latency.notna())
            a = d[ok].copy()
            a["ttft_ratio"] = a.first_token_latency / a.ttft_b
            a["tbt_ratio"] = (a.latency - a.first_token_latency) / (a.output_tokens - 1) / a.tbt_b
            for m in ("ttft_ratio", "tbt_ratio"):
                q = np.nanpercentile(a[m], [10, 25, 50, 75, 90])
                ratio_rows.append(dict(system=lab, run=run, metric=m, n=len(a), p10=q[0], p25=q[1], p50=q[2],
                                       p75=q[3], p90=q[4], share_above_1_pct=100.0 * float((a[m] > 1).mean())))
            room_rows.append(dict(system=lab, run=run, **reject_with_room(rd, d)))
            print(lab, run, room_rows[-1], flush=True)
    R = pd.DataFrame(ratio_rows); W = pd.DataFrame(room_rows)
    R.round(4).to_csv(os.path.join(HERE, "70b_slo_headroom.csv"), index=False)
    W.round(3).to_csv(os.path.join(HERE, "70b_reject_with_room.csv"), index=False)
    print(R.groupby(["system", "metric"], sort=False)[["p50", "p90", "share_above_1_pct"]].mean().round(3).to_string())
    print(W.groupby("system", sort=False)[["at_decision_pct", "any_wait_pct", "rejected_checked"]].mean().round(2).to_string())

    # (a) figure: per system, median and p25..p75 / p10..p90 of each ratio, mean over repeats
    plt.rcParams.update(ps.STYLE)
    fig, axes = plt.subplots(1, 2, figsize=(ps.COL_W, 1.7), sharey=False)
    for ax, m, title in zip(axes, ("ttft_ratio", "tbt_ratio"), ("TTFT / TTFT budget", "TBT / TBT budget")):
        for i, (lab, ck, runs) in enumerate(SYSTEMS):
            g = R[(R.system == lab) & (R.metric == m)][["p10", "p25", "p50", "p75", "p90"]].mean()
            col = ps.ARM_COLOR[ck]
            ax.plot([i, i], [g.p10, g.p90], color=col, lw=0.8, zorder=2)
            ax.add_patch(plt.Rectangle((i - 0.28, g.p25), 0.56, g.p75 - g.p25, facecolor=col, alpha=0.35,
                                       edgecolor=col, lw=0.7, zorder=2))
            ax.plot([i - 0.28, i + 0.28], [g.p50, g.p50], color=col, lw=1.4, zorder=3)
        ax.axhline(1.0, color="#222", lw=0.7, ls="--", zorder=1)
        ax.set_xticks(range(len(SYSTEMS)))
        ax.set_xticklabels([s[0].replace("Llumnix SLO", "Llumnix\nSLO") for s in SYSTEMS], fontsize=6)
        ax.set_title(title, fontsize=7, pad=2)
        ax.grid(True, axis="y", **ps.GRID); ax.set_axisbelow(True)
    axes[0].set_ylabel("Ratio to budget")
    fig.tight_layout(pad=0.3, w_pad=0.6)
    out = os.path.join(HERE, "70b_slo_headroom")
    fig.savefig(out + ".png", dpi=300)
    ps.save(fig, out + ".pdf")


if __name__ == "__main__":
    main()
