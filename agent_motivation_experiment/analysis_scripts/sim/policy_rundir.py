"""Turn a policy-in-the-loop simulation into a run directory the ladder95 scorer reads (EXP-181).

The simulated policy's decision replaces the measured one: a request it rejected (or held past the
gateway's wait timeout) is written as rejected; a request it routed gets the simulated token times.
Offsets are from the client's start: (time the policy routed it - client start) + engine time to
each token, with the first H tokens held back as the client sees them (--holdback, measured 3).
Every other column is the measured run's row (same requests, same client start times). A request
the simulation finished after the measured run's last end time is marked cut, as the measured run
would have cut it.

usage: policy_rundir.py <real_run_dir> <reqdir> <policy_out.jsonl> <dest_run_dir> [--holdback 3]
"""
import csv
import gzip
import json
import os
import sys


def main(real, reqdir, sim_out, dest, holdback=3):
    os.makedirs(dest, exist_ok=False)
    by_task = {}
    for line in gzip.open(f"{reqdir}/requests.jsonl.gz", "rt"):
        r = json.loads(line)
        by_task[r["task_id"]] = r
    sim = {}
    for line in open(sim_out):
        r = json.loads(line)
        if r["kind"] == "request":
            sim[r["id"]] = r
    with open(f"{real}/metrics.csv", newline="") as fi:
        rows = list(csv.DictReader(fi))
        fields = list(rows[0].keys())
    t_end_real = max(float(r["end_time"]) for r in rows if r["agent"] == "request" and r["end_time"])
    t0_client = min(float(r["client_start_epoch"]) for r in by_task.values())
    counts = {}
    with open(f"{dest}/metrics.csv", "w", newline="") as fo, open(f"{dest}/tbt_events.jsonl", "w") as te:
        wr = csv.DictWriter(fo, fieldnames=fields)
        wr.writeheader()
        for row in rows:
            if row["agent"] != "request":
                wr.writerow(row)
                continue
            rq = by_task.get(row["task_id"])
            s = sim.get(rq["request_id"] if isinstance(rq["request_id"], str) else f"task:{rq['task_id']}") if rq else None
            if s is None:
                counts["no_sim"] = counts.get("no_sim", 0) + 1
                wr.writerow(row)
                continue
            start = float(row["start_time"])
            arrival_s = rq["arrival_s"]
            for k in ("is_rejected", "is_error", "is_timeout", "is_server_terminated"):
                row[k] = "False"
            row["rejection_reason"] = ""
            events = []
            if s["decision"] == "engine_error":
                # routed, then refused by the engine's input checks (HTTP 400): the client records an error
                row["is_error"] = "True"
                row["end_time"] = repr(start + (s["decided_us"] / 1e6 - arrival_s))
            elif s["decision"] != "route":
                row["is_rejected"] = "True"
                row["rejection_reason"] = f"SIM_{s['decision'].upper()}"
                row["end_time"] = repr(start + (s["decided_us"] / 1e6 - arrival_s))
            elif s["ttft_set"]:
                lead_ms = (s["decided_us"] / 1e6 - arrival_s) * 1000.0
                t = s["ttft_us"] / 1000.0
                times = [t]
                for gap, ntok in zip(s["chunk_itl_us"] or [], s["chunk_tokens"] or []):
                    t += gap / 1000.0
                    times += [t] * ntok
                times = times[holdback:] if len(times) > holdback else times[-1:]
                events = [{"chunk_idx": j, "arrival_offset_ms": round(lead_ms + x, 4)} for j, x in enumerate(times)]
                end_abs = start + events[-1]["arrival_offset_ms"] / 1000.0
                row["first_token_latency"] = f"{events[0]['arrival_offset_ms'] / 1000.0:.4f}"
                row["end_time"] = repr(end_abs)
                row["latency"] = f"{events[-1]['arrival_offset_ms'] / 1000.0:.4f}"
                row["stream_chunks"] = str(len(events))
                if end_abs > t_end_real:
                    row["is_server_terminated"] = "True"
            counts[s["decision"]] = counts.get(s["decision"], 0) + 1
            wr.writerow(row)
            if s["decision"] == "route":
                te.write(json.dumps({"task_id": row["task_id"], "iteration": int(row["iteration"]), "agent": "request",
                                     "call_index": int(row["call_index"]), "chunk_count": len(events),
                                     "chunk_events": events}) + "\n")
    print(f"rows by simulated decision: {counts}; client clock origin {t0_client:.3f}")


if __name__ == "__main__":
    hb = int(sys.argv[sys.argv.index("--holdback") + 1]) if "--holdback" in sys.argv else 3
    main(*sys.argv[1:5], holdback=hb)
