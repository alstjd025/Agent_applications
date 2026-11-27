"""Collect per-task streamed-chunk counts from every other 70B run on the same trace.

Purpose: a request that the target run rejected never generated output, so its
"true" output length is not observed in that run. Every other run that used the
same trace, model, seed, workload config and --load-procs assigns the SAME
task_id (and so the same prompt bytes) to the same trace arrival, and with
temperature 0 / seed 42 the generated length of a prompt is nearly the same
across runs. This script gathers, for every task_id, the stream_chunks values
observed when the request was served AND completed (success=True; requests
cut at a run's end are excluded because their output is truncated).

Selection (read from each run_config.json): trace_file basename equal to the
target's, model containing "70B", seed equal, load_procs equal, api
"completions", max_tokens equal, same swe transcript, no swe replay_marker.

Output: parquet with columns task_id, run, stream_chunks (one row per served
observation). Read-only on results/.

Usage: python collect_output_lengths.py RESULTS_DIR TARGET_RUN_NAME OUT_PARQUET [EXCLUDED_RUN ...]
"""

import json
import os
import sys

import pandas as pd


def sig(c):
    w = c.get("workload_config", {})
    return (os.path.basename(c.get("trace_file") or ""), c.get("model"), c.get("seed"),
            c.get("load_procs"), c.get("api"), c.get("max_tokens"),
            os.path.basename((w.get("swe_config") or {}).get("transcript_file", "")),
            json.dumps(w.get("chat_config"), sort_keys=True),
            json.dumps(w.get("deepresearch_config"), sort_keys=True),
            bool((w.get("swe_config") or {}).get("replay_marker")))


def main(results, target, out, exclude=()):
    tsig = sig(json.load(open(os.path.join(results, target, "run_config.json"))))
    frames, used = [], []
    for d in sorted(os.listdir(results)):
        p = os.path.join(results, d, "run_config.json")
        m = os.path.join(results, d, "metrics.csv")
        if d == target or not os.path.exists(p) or not os.path.exists(m):
            continue
        if d in exclude:  # runs declared invalid in their experiment record
            print("excluded", d, flush=True)
            continue
        try:
            if sig(json.load(open(p))) != tsig:
                continue
            df = pd.read_csv(m, usecols=["task_id", "agent", "is_rejected", "success", "stream_chunks"])
        except Exception as e:  # unreadable/partial run: skip, say so
            print("skip", d, e, flush=True)
            continue
        df = df[(df.agent == "request") & (df.is_rejected.astype(str) != "True")
                & (df.success.astype(str) == "True")]
        df = df[pd.to_numeric(df.stream_chunks, errors="coerce") > 0]
        frames.append(pd.DataFrame({"task_id": df.task_id.values, "run": d,
                                    "stream_chunks": df.stream_chunks.astype(int).values}))
        used.append(d)
        print(d, len(df), flush=True)
    res = pd.concat(frames, ignore_index=True)
    res.to_parquet(out, index=False)
    print("runs used", len(used), "rows", len(res))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], set(sys.argv[4:]))
