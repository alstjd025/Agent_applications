"""Turn a BLIS pinned-replay output into a run directory the existing ladder95 scorer reads (EXP-179).

The simulated run keeps every client-side fact of the measured run that the replay does not model
-- which requests were sent, when, and which were rejected or cut at the end -- and replaces the
token arrival times of every routed request with the simulator's. A token's offset from the
client's start is the measured client-to-scheduler-decision delay plus the simulated time from
engine arrival to that token. Each simulated token is one chunk (chunk_idx = token index - 1 for
the tokens after the first, as the scorer indexes the per-token deadline by chunk).

--holdback H (default 0): the client sees no text until the engine's (H+1)-th token, and then one
chunk per token. In the measured runs the client received, per routed request, 3.15 fewer chunks
than the engine generated tokens (engine vllm:generation_tokens_total against summed client
chunks): vLLM's detokenizer holds back text while a stop string is set and the client drops empty
deltas. H = 3 reproduces that count; it is read from the measurement, not tuned.

usage: sim_rundir.py <real_run_dir> <reqdir> <sim_out.jsonl> <dest_run_dir> [--holdback H]
"""
import csv
import gzip
import json
import os
import sys


def main(real, reqdir, sim_out, dest, holdback=0):
    os.makedirs(dest, exist_ok=False)
    # request_id -> (client start relative to the first arrival, scheduler decision time)
    clock = {}
    with gzip.open(f"{reqdir}/requests.jsonl.gz", "rt") as f:
        for line in f:
            r = json.loads(line)
            if r["decision"] == "route":
                clock[r["request_id"]] = (r["arrival_s"], r["sched_decision_s"])
    sim = {}
    insts = []
    with open(sim_out) as f:
        for line in f:
            r = json.loads(line)
            if r["kind"] == "request":
                sim[r["id"]] = r
            else:
                insts.append(r)
    # (task_id, call_index) -> request uuid, as the client recorded it
    uuid_of = {}
    with open(f"{real}/request_ids.jsonl") as f:
        for line in f:
            r = json.loads(line)
            uuid_of[(r["task_id"], int(r["call_index"]))] = r["request_id"].removeprefix("cmpl-")

    n_sim = n_unfinished = 0
    with open(f"{real}/metrics.csv", newline="") as fi, open(f"{dest}/metrics.csv", "w", newline="") as fo, \
            open(f"{dest}/tbt_events.jsonl", "w") as te:
        rd = csv.DictReader(fi)
        wr = csv.DictWriter(fo, fieldnames=rd.fieldnames)
        wr.writeheader()
        for row in rd:
            if row["agent"] != "request":
                wr.writerow(row)
                continue
            u = uuid_of.get((row["task_id"], int(row["call_index"])))
            s = sim.get(u)
            if s is None:
                wr.writerow(row)  # rejected (no engine), kept as measured
                continue
            arrival_s, decision_s = clock[u]
            lead_ms = (decision_s - arrival_s) * 1000.0
            events = []
            if s["ttft_set"]:
                t = s["ttft_us"] / 1000.0
                events.append({"chunk_idx": 0, "arrival_offset_ms": round(lead_ms + t, 4)})
                k = 1
                for gap, ntok in zip(s["chunk_itl_us"] or [], s["chunk_tokens"] or []):
                    t += gap / 1000.0
                    for _ in range(ntok):
                        events.append({"chunk_idx": k, "arrival_offset_ms": round(lead_ms + t, 4)})
                        k += 1
            if holdback and len(events) > holdback:
                events = [{"chunk_idx": j, "arrival_offset_ms": e["arrival_offset_ms"]}
                          for j, e in enumerate(events[holdback:])]
            if s["state"] != "completed":
                n_unfinished += 1
            start = float(row["start_time"])
            if events:
                row["first_token_latency"] = f"{events[0]['arrival_offset_ms'] / 1000.0:.4f}"
                row["end_time"] = repr(start + events[-1]["arrival_offset_ms"] / 1000.0)
                row["latency"] = f"{events[-1]['arrival_offset_ms'] / 1000.0:.4f}"
                row["stream_chunks"] = str(len(events))
            wr.writerow(row)
            te.write(json.dumps({"task_id": row["task_id"], "iteration": int(row["iteration"]), "agent": "request",
                                 "call_index": int(row["call_index"]), "chunk_count": len(events),
                                 "chunk_events": events}) + "\n")
            n_sim += 1
    # Engine-side series in the shape the dashboard's engine files use, for the preemption total.
    os.makedirs(f"{dest}/server_metrics", exist_ok=True)
    json.dump(insts, open(f"{dest}/server_metrics/sim_instances.json", "w"))
    print(f"{n_sim} requests with simulated tokens, {n_unfinished} not completed in the simulation")


if __name__ == "__main__":
    hb = int(sys.argv[sys.argv.index("--holdback") + 1]) if "--holdback" in sys.argv else 0
    main(*sys.argv[1:5], holdback=hb)
