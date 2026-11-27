"""Compare engine steps logged during an engine-level replay with the fitted step-time model (EXP-180).

For each engine: every logged step inside the replay window, its batch features, the measured
output-to-output interval (gap), the GPU-side time (gpu), the part of the gap the GPU waited for
the CPU to schedule the batch (cpu_wait = gap - gpu), and the model's price. Reports per engine
the mean of each and the model's error, and the engine's own token-gap counter over the window.

usage: replay_steps.py <step_log_dir> <replay.jsonl> <model.json> [--skip-s 60]
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd


def main(step_dir, replay, model_path, skip_s=60.0):
    rows = [json.loads(x) for x in open(replay)]
    t0 = rows[0]["t0_monotonic_ns"]
    reqs = pd.DataFrame(rows[1:])
    t_lo = t0 + skip_s * 1e9
    t_hi = reqs["last"].max()
    m = json.load(open(model_path))
    c = m["coef"] if "coef" in m else m
    out = {}
    for f in sorted(glob.glob(f"{step_dir}/steps_*_*.jsonl")):
        port = int(os.path.basename(f).split("_")[1])
        st = [json.loads(x) for x in open(f)]
        st = [r for r in st if "u0" in r and "err" not in r]
        d = pd.DataFrame(st).sort_values("k").reset_index(drop=True)
        d["prev_u0"] = d.u0.shift(1)
        d = d[(d.s0 >= t_lo) & (d.u0 <= t_hi)].copy()
        if d.empty:
            continue
        d["gap"] = (d.u0 - d.prev_u0) / 1e6
        d["gpu"] = (d.u0 - np.maximum(d.prev_u0, d.s1)) / 1e6
        d["cpu_wait"] = d.gap - d.gpu
        d["pf_tok"] = d.pf.map(lambda p: sum(x[0] for x in p))
        d["pf_attn"] = d.pf.map(lambda p: sum(x[0] * (x[1] + x[0] / 2) for x in p))
        d["has_pf"] = d.pf.map(len) > 0
        d["pred"] = (c["c0_ms"] + c["per_decode_req"] * d.nd + c["per_1k_decode_ctx"] * d.dsum / 1e3
                     + c["per_req_above_256"] * np.maximum(0, d.nd - 256) + c["per_prefill_token"] * d.pf_tok
                     + c["per_1M_prefill_attn"] * d.pf_attn / 1e6 + c["prefill_step_fixed"] * d.has_pf)
        d["host"] = (d.s1 - d.s0 + d.u1 - d.u0) / 1e6
        out[port] = dict(steps=len(d), nd_mean=round(d.nd.mean(), 1), pf_tok_per_step=round(d.pf_tok.mean(), 1),
                         share_steps_with_prefill=round(d.has_pf.mean(), 3),
                         gap_mean=round(d.gap.mean(), 2), gpu_mean=round(d.gpu.mean(), 2),
                         cpu_wait_mean=round(d.cpu_wait.mean(), 2), host_in_sched_update_mean=round(d.host.mean(), 2),
                         pred_mean=round(d.pred.mean(), 2), pred_vs_gpu=round(d.pred.mean() / d.gpu.mean() - 1, 3),
                         pred_vs_gap=round(d.pred.mean() / d.gap.mean() - 1, 3),
                         decode_only_gpu=round(d[~d.has_pf].gpu.mean(), 2),
                         decode_only_pred=round(d[~d.has_pf].pred.mean(), 2),
                         with_prefill_gpu=round(d[d.has_pf].gpu.mean(), 2),
                         with_prefill_pred=round(d[d.has_pf].pred.mean(), 2))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    skip = float(sys.argv[sys.argv.index("--skip-s") + 1]) if "--skip-s" in sys.argv else 60.0
    main(sys.argv[1], sys.argv[2], sys.argv[3], skip)
