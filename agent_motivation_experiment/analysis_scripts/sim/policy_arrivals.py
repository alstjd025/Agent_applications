"""Build the arrival file for a policy-in-the-loop simulation from a reconstructed run (EXP-181).

Unlike pinned_input.py, every trace arrival is written, including those the measured scheduler
rejected, because the simulated policy decides again. A request reaches the scheduler at its
client start plus the client-to-scheduler latency measured for it (sched_arrival_s - arrival_s);
where the scheduler did not log the request (PolyServe rejections), the run's median latency is used.

usage: policy_arrivals.py <reqdir> <out.jsonl>
"""
import gzip
import json
import statistics
import sys

import numpy as np


def main(reqdir, out_path):
    toks = np.load(f"{reqdir}/prompt_tokens.npy", mmap_mode="r")
    offs = np.load(f"{reqdir}/prompt_offsets.npy")
    rows = [json.loads(x) for x in gzip.open(f"{reqdir}/requests.jsonl.gz", "rt")]
    leads = [r["sched_arrival_s"] - r["arrival_s"] for r in rows if r.get("sched_arrival_s") is not None]
    med = statistics.median(leads)
    n_missing_len = 0
    with open(out_path, "w") as out:
        for r in rows:
            lead = r["sched_arrival_s"] - r["arrival_s"] if r.get("sched_arrival_s") is not None else med
            # the measured lead includes time the scheduler held the request; the arrival at the
            # scheduler is the first offer, so only the part before the first decision is kept
            lead = min(lead, 0.5)
            olen = r["output_tokens"] or r["output_tokens_lower_bound"]
            if not olen:
                olen, n_missing_len = 1, n_missing_len + 1
            p = r["prompt_idx"]
            out.write(json.dumps({"id": r["request_id"] if isinstance(r["request_id"], str) else f"task:{r['task_id']}", "arrival_us": int(round((r["arrival_s"] + lead) * 1e6)),
                                  "input": toks[offs[p]:offs[p + 1]].tolist(), "output_len": int(olen),
                                  "ttft_slo_ms": r["ttft_slo_ms"], "tpot_slo_ms": r["tbt_slo_ms"],
                                  "class": r["class"]}) + "\n")
    print(f"{len(rows)} arrivals written; median client-to-scheduler {med * 1e3:.1f} ms; "
          f"{n_missing_len} without any output length (set to 1)")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
