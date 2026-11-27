"""Write the BLIS pinned-replay input for one reconstructed run (EXP-179).

Reads <reqdir>/requests.jsonl.gz and the token table build_requests.py wrote, and writes one JSON
line per routed request: {"id", "inst", "arrival_us", "input", "output_len"}. The engine-side
arrival is the scheduler's decision time (sched_decision_s): a request the scheduler held in its
queue reaches the engine only then. Shed requests never reach an engine and are left out.

usage: pinned_input.py <reqdir> <out.jsonl>
"""
import gzip
import json
import sys

import numpy as np


def main(reqdir, out_path):
    toks = np.load(f"{reqdir}/prompt_tokens.npy", mmap_mode="r")
    offs = np.load(f"{reqdir}/prompt_offsets.npy")
    n = missing = no_output = 0
    with gzip.open(f"{reqdir}/requests.jsonl.gz", "rt") as f, open(out_path, "w") as out:
        for line in f:
            r = json.loads(line)
            if r["decision"] != "route":
                continue
            olen = r["output_tokens"]
            if olen is None:
                # Cut at the end of the run and never completed elsewhere: the lower bound is the
                # number of tokens the client had received when the run stopped.
                olen = r["output_tokens_lower_bound"]
                missing += 1
            if olen is None:
                # Routed, but no output was ever observed and the run did not cut it: the engine
                # refused it (exp170hr1 8B: chat sg-02760-t01, 161,282 prompt tokens > max-model-len
                # 40,960, answered 400 Bad Request; vllm:prompt_tokens_total does not count it).
                no_output += 1
                missing -= 1
                continue
            p = r["prompt_idx"]
            ids = toks[offs[p]:offs[p + 1]]
            # PolyServe logs no prompt= count; its token counts were checked by per-instance sums.
            if r["prompt_tokens_sched"] is not None:
                assert len(ids) == r["prompt_tokens_sched"], r["request_id"]
            out.write(json.dumps({"id": r["request_id"], "inst": r["instance_index"],
                                  "arrival_us": int(round(r["sched_decision_s"] * 1e6)),
                                  "input": ids.tolist(), "output_len": max(1, int(olen))}) + "\n")
            n += 1
    print(f"{n} routed requests written, {missing} with output length from the lower bound, "
          f"{no_output} routed requests left out (no output length at all: refused by the engine)")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
