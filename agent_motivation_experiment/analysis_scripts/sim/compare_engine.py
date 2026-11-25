"""Engine-level comparison of a BLIS pinned replay against the measured run (EXP-179).

Per class: first-token time and mean time per output token (p50, p90), measured from the engine
arrival (scheduler decision) so the client-to-scheduler delay, identical in both, is left out.
Measured values come from the client (first chunk; (end - first chunk) / (tokens - 1)); simulated
values from the replay output. Per instance: mean KV usage and running requests over minutes 5-55
(measured from vLLM's 1 Hz metrics, simulated from the replay's 1 s snapshots), and preemptions.

usage: compare_engine.py <real_run_dir> <reqdir> <sim_out.jsonl>  -> JSON on stdout
"""
import json
import sys

import numpy as np
import pandas as pd


def main(real, reqdir, sim_path):
    rq = pd.read_json(f"{reqdir}/requests.jsonl.gz", lines=True)
    t0 = rq.client_start_epoch.min()
    rq = rq[rq.decision == "route"]
    sim, inst = {}, []
    for line in open(sim_path):
        r = json.loads(line)
        (sim.__setitem__(r["id"], r) if r["kind"] == "request" else inst.append(r))
    rq = rq[rq.completed & ~rq.cut_at_run_end & (rq.output_tokens > 1)].copy()
    lead = rq.sched_decision_s - rq.arrival_s
    rq["real_ttft"] = rq.client_ttft_s - lead
    rq["real_tpot"] = (rq.client_e2e_s - rq.client_ttft_s) / (rq.output_tokens - 1) * 1e3
    rq["sim_ttft"] = rq.request_id.map(lambda u: sim[u]["ttft_us"] / 1e6)
    rq["sim_tpot"] = rq.request_id.map(lambda u: np.mean(sim[u]["itl_us"]) / 1e3 if sim[u]["itl_us"] else np.nan)
    out = {"per_class": {}, "per_instance": {}}
    for c, sub in rq.groupby("class"):
        d = {}
        for m in ("ttft", "tpot"):
            for q in (0.5, 0.9):
                a, b = sub[f"real_{m}"].quantile(q), sub[f"sim_{m}"].quantile(q)
                d[f"{m}_p{int(q * 100)}"] = dict(real=round(float(a), 4), sim=round(float(b), 4),
                                                rel_diff=round(float(b / a - 1), 4))
        out["per_class"][c] = d
    for i, ir in enumerate(inst):
        e = [json.loads(x) for x in open(f"{real}/server_metrics/engine_{8000 + i}.jsonl")]
        e = [x for x in e if x.get("ok")]

        def key(prefix):
            return next(k for k in e[5] if k.startswith(prefix))
        mid = [x for x in e if 300 <= x["t"] - t0 <= 3300]
        kv_k, run_k, pre_k = key("vllm:kv_cache_usage_perc"), key("vllm:num_requests_running"), key("vllm:num_preemptions_total")
        pre_vals = [x[pre_k] for x in e if pre_k in x]
        s = [x for x in ir["samples"] if 300e6 <= x["t_us"] <= 3300e6]
        out["per_instance"][i] = dict(
            kv_real=round(float(np.mean([x[kv_k] for x in mid if kv_k in x])), 3),
            kv_sim=round(float(np.mean([x["kv_blocks_used"] / x["kv_blocks_total"] for x in s])), 3),
            running_real=round(float(np.mean([x[run_k] for x in mid if run_k in x])), 1),
            running_sim=round(float(np.mean([x["running"] for x in s])), 1),
            waiting_sim=round(float(np.mean([x["waiting"] for x in s])), 1),
            preempt_real=int(max(pre_vals) - min(pre_vals)), preempt_sim=int(ir["preemptions"]))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:4])
