"""Turn EXP-180 step logs and cell logs into one table of measured steps (EXP-180).

For every step a StepProfileScheduler logged: which cell and phase it fell in (pure decode inside a
decode window, prefill-only inside a prefill cell, mixed inside a mixed window), its batch shape,
and three times:
  gpu_ms   u0_k - max(u0_{k-1}, s1_k): from the moment batch k was scheduled and the GPU had
           returned batch k-1, to the moment batch k's output reached update_from_output.
  gap_ms   u0_k - u0_{k-1}: the interval between consecutive outputs, the step time a request in
           the batch experiences in steady state.
  host_ms  time the engine core spent between update_from_output returning for k-1 and
           schedule() entering for k+1, plus inside schedule() and update_from_output(): the CPU
           path that, when longer than the GPU time, sets the step time.
It also writes the BLIS batch-pricing input (one line per step) so the same batches can be priced
by the cost model (BLIS_PRICE_BATCHES).

usage: step_table.py <step_log_dir> <cells_dir> <out_dir>
  step logs: steps_<port>_<pid>.jsonl; cells: cells_<port>.jsonl
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd


def load_steps(path):
    rows = [json.loads(x) for x in open(path) if x.strip()]
    df = pd.DataFrame([r for r in rows if "u0" in r and "err" not in r]).sort_values("k")
    df = df.reset_index(drop=True)
    prev_u0 = df["u0"].shift(1)
    prev_u1 = df["u1"].shift(1)
    df["gpu_ms"] = (df["u0"] - np.maximum(prev_u0, df["s1"])) / 1e6
    df["gap_ms"] = (df["u0"] - prev_u0) / 1e6
    df["sched_ms"] = (df["s1"] - df["s0"]) / 1e6
    df["update_ms"] = (df["u1"] - df["u0"]) / 1e6
    # host work outside the scheduler between this step's output and the next schedule() call
    nxt_s0 = df["s0"].shift(-1)
    df["outside_ms"] = (nxt_s0 - df["u1"]) / 1e6
    df["n_pf"] = df["pf"].map(len)
    df["pf_tokens"] = df["pf"].map(lambda p: sum(x[0] for x in p))
    df["pf_ctx"] = df["pf"].map(lambda p: sum(x[1] for x in p))
    df["n_req"] = df["nd"] + df["n_pf"]
    return df


def label(df, cells):
    df["cell"] = -1
    df["phase"] = ""
    for c in cells:
        if c["kind"] in ("decode", "mixed", "shared", "hetero") and c.get("t_all_first"):
            m = (df.s0 >= c["t_all_first"]) & (df.u0 <= c["t_window_end"])
            df.loc[m, "cell"] = c["i"]
            df.loc[m, "phase"] = c["kind"]
        elif c["kind"] == "prefill":
            for r in c["reps"]:
                m = (df.s0 >= r["t0"]) & (df.u0 <= r["t1"]) & (df.n_pf > 0)
                df.loc[m, "cell"] = c["i"]
                df.loc[m, "phase"] = "prefill"
        elif c["kind"] == "chain":
            for r in c["turns"]:
                m = (df.s0 >= r["t0"]) & (df.u0 <= r["t1"])
                df.loc[m, "cell"] = c["i"]
                df.loc[m, "phase"] = "chain"
    df["pure_decode"] = (df.phase == "decode") & (df.n_pf == 0) & (df.nd > 0)
    return df


def price_line(r):
    reqs = []
    if r.nd:
        avg = int(round(r.dsum / r.nd))
        reqs += [[1, avg, avg, 0]] * int(r.nd)
    for t, c, plen in r.pf:
        reqs.append([t, c, plen, c if c and c + t <= plen else 0])
    return {"k": int(r.uid), "reqs": reqs}


def main(step_dir, cells_dir, out):
    os.makedirs(out, exist_ok=True)
    parts = []
    for f in sorted(glob.glob(f"{step_dir}/steps_*_*.jsonl")):
        port = int(os.path.basename(f).split("_")[1])
        cf = f"{cells_dir}/cells_{port}.jsonl"
        if not os.path.exists(cf):
            continue
        cells = [json.loads(x) for x in open(cf) if x.strip()]
        df = label(load_steps(f), cells)
        df["port"] = port
        parts.append(df)
    df = pd.concat(parts, ignore_index=True)
    df["uid"] = np.arange(len(df))
    keep = df[df.cell >= 0].copy()
    with open(f"{out}/price_in.jsonl", "w") as fo:
        for r in keep.itertuples():
            fo.write(json.dumps(price_line(r)) + "\n")
    cols = ["uid", "port", "k", "cell", "phase", "pure_decode", "nr", "nw", "nd", "dsum", "dmin", "dmax", "n_pf",
            "pf_tokens", "pf_ctx", "tot", "pre", "fb", "n_req", "gpu_ms", "gap_ms", "sched_ms", "update_ms",
            "outside_ms", "ov_ns"]
    keep[cols].to_csv(f"{out}/steps.csv.gz", index=False)
    print(f"{len(df)} steps logged, {len(keep)} inside cells "
          f"({int(keep.pure_decode.sum())} pure decode, {int((keep.phase == 'prefill').sum())} prefill, "
          f"{int((keep.phase == 'mixed').sum())} mixed, {int((keep.phase == 'chain').sum())} chain)")


if __name__ == "__main__":
    main(*sys.argv[1:4])
