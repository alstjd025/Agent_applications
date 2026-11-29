"""Scale an hour trace to k user populations for a fleet k times larger (SIM-06).

Population 0 is the measured run's request stream unchanged, so k = 1 reproduces the validated input.
Population j >= 1 replays the same requests in the same order with
  - arrival times drawn as an independent Poisson realisation of the trace's own rate lambda(t)
    (plan.json): request i (in trace order) arrives at Lambda^-1(S_i), S the points of a unit-rate
    Poisson process with seed `seed0 + j`. Order is kept, so a task's later call still follows its
    earlier one, and the 15-minute class-mix segments fall at the same times in expectation;
  - a population marker "[tenant j]" inserted right after the first user header, so the system
    prompt (deepresearch, swe) is shared across populations and the user content is not;
  - the same output length, SLOs and client-to-scheduler delay as the original request.
The sum of k independent Poisson streams of rate lambda(t) is a Poisson stream of rate k lambda(t).

Writes
  <out_reqdir>/policy_arrivals.jsonl   all populations (the simulator sorts by arrival)
  <out_reqdir>/requests.jsonl.gz       request table rows per population (task_id + "__t<j>", times shifted)
  <out_reqdir>/summary.json
  <frame_dir>/metrics.csv, run_config.json, server_metrics/gateway.jsonl
      a synthetic measured-run frame for policy_rundir / sim_dashboard_dir / scoring: the base run's rows
      repeated per population with task_id + "__t<j>" and start/end shifted by the new arrival time.
      It is NOT a measurement; run_config.json says so.

usage: scale_trace.py <base_reqdir> <base_run_dir> <trace_plan.json> <k> <out_reqdir> <frame_dir> [--seed0 6000] [--frame-only]
  --frame-only: rebuild only the frame (same seeds, same shifts) for an existing out_reqdir
"""
import csv
import gzip
import json
import os
import sys

import numpy as np

TOKENIZER = ("/NHNHOME/huggingface/hub/models--meta-llama--Meta-Llama-3.1-70B-Instruct/"
             "snapshots/1605565b47bb9346c5515c34102e054115b4f98b/tokenizer.json")
USER_HEADER = [128006, 882, 128007, 271]   # <|start_header_id|>user<|end_header_id|>\n\n


def cumulative_intensity(plan):
    r = plan["rate"]
    lam = np.concatenate([np.full(int(r["warmup_sec"] / r["bin_sec"]), r["warmup_rate"]), np.asarray(r["lambda_series"], float)])
    edges = np.arange(len(lam) + 1) * r["bin_sec"]
    cum = np.concatenate([[0.0], np.cumsum(lam * r["bin_sec"])])
    return edges, cum


def insert_marker(tokens, marker):
    for k in range(len(tokens) - 3):
        if tokens[k:k + 4] == USER_HEADER:
            return tokens[:k + 4] + marker + tokens[k + 4:]
    return tokens[:1] + marker + tokens[1:]   # no user header: right after BOS


def main(base_reqdir, base_run, plan_path, k, out_reqdir, frame, seed0=6000, frame_only=False):
    k = int(k)
    if not frame_only:
        os.makedirs(out_reqdir, exist_ok=False)
    os.makedirs(os.path.join(frame, "server_metrics"), exist_ok=False)
    edges, cum = cumulative_intensity(json.load(open(plan_path)))
    rows = [json.loads(x) for x in gzip.open(f"{base_reqdir}/requests.jsonl.gz", "rt")]
    rows.sort(key=lambda r: r["arrival_s"])
    sim_id = lambda r, j: ((r["request_id"] + (f"#t{j}" if j else "")) if isinstance(r["request_id"], str)
                           else f"task:{r['task_id']}" + (f"__t{j}" if j else ""))
    rank = {sim_id(r, 0): i for i, r in enumerate(rows)}
    new_t = {0: np.array([r["arrival_s"] for r in rows])}
    for j in range(1, k):
        s = np.cumsum(np.random.default_rng(seed0 + j).exponential(1.0, len(rows)))
        new_t[j] = np.interp(np.minimum(s, cum[-1]), cum, edges)
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(TOKENIZER)
    markers = {j: tk.encode(f"[tenant {j}]\n", add_special_tokens=False).ids for j in range(1, k)}

    if frame_only:
        return write_frame(base_run, frame, rows, new_t, k, base_reqdir, seed0)
    # arrivals
    n = 0
    with open(f"{base_reqdir}/policy_arrivals.jsonl") as fi, open(f"{out_reqdir}/policy_arrivals.jsonl", "w") as fo:
        for line in fi:
            a = json.loads(line)
            i = rank[a["id"]]
            lead_us = a["arrival_us"] - int(round(rows[i]["arrival_s"] * 1e6))
            fo.write(line if line.endswith("\n") else line + "\n")
            n += 1
            for j in range(1, k):
                b = dict(a, id=sim_id(rows[i], j), arrival_us=int(round(new_t[j][i] * 1e6)) + lead_us,
                         input=insert_marker(a["input"], markers[j]))
                fo.write(json.dumps(b) + "\n")
                n += 1

    # request table
    shift = {(rows[i]["task_id"], j): new_t[j][i] - rows[i]["arrival_s"] for j in range(k) for i in range(len(rows))}
    with gzip.open(f"{out_reqdir}/requests.jsonl.gz", "wt") as fo:
        for j in range(k):
            for i, r in enumerate(rows):
                d = shift[(r["task_id"], j)]
                q = dict(r)
                if j:
                    q["task_id"] = f"{r['task_id']}__t{j}"
                    q["request_id"] = (r["request_id"] + f"#t{j}") if isinstance(r["request_id"], str) else r["request_id"]
                    q["arrival_s"] = float(new_t[j][i])
                    for f in ("client_start_epoch", "sched_arrival_s"):
                        if q.get(f) is not None:
                            q[f] = float(float(q[f]) + d)
                    q["tenant"] = j
                fo.write(json.dumps(q) + "\n")

    write_frame(base_run, frame, rows, new_t, k, base_reqdir, seed0)
    json.dump({"populations": k, "arrivals": n, "base_rows": len(rows), "seed0": seed0, "markers": markers,
               "drift_end_s": {j: float(new_t[j][-1] - rows[-1]["arrival_s"]) for j in range(1, k)}},
              open(f"{out_reqdir}/summary.json", "w"), indent=1)
    print(f"{k} populations, {n} arrivals -> {out_reqdir}; frame {frame}")


def write_frame(base_run, frame, rows, new_t, k, base_reqdir, seed0):
    """The synthetic measured-run frame: base rows per population, task_id + "__t<j>", times shifted."""
    shift = {(rows[i]["task_id"], j): float(new_t[j][i] - rows[i]["arrival_s"]) for j in range(k) for i in range(len(rows))}
    with open(f"{base_run}/metrics.csv", newline="") as fi:
        reader = csv.DictReader(fi)
        fields = reader.fieldnames
        base_rows = list(reader)
    with open(f"{frame}/metrics.csv", "w", newline="") as fo:
        w = csv.DictWriter(fo, fieldnames=fields)
        w.writeheader()
        for r in base_rows:
            if r["agent"] != "request":
                w.writerow(r)
        for j in range(k):
            for r in base_rows:
                if r["agent"] != "request":
                    continue
                d = shift.get((r["task_id"], j))
                if d is None:
                    continue
                q = dict(r)
                if j:
                    q["task_id"] = f"{r['task_id']}__t{j}"
                for f in ("start_time", "end_time"):
                    if q.get(f):
                        q[f] = repr(float(float(q[f]) + d))   # plain float: repr of a numpy float is "np.float64(...)"
                w.writerow(q)
    cfg = json.load(open(f"{base_run}/run_config.json"))
    cfg["synthetic"] = {"NOT_A_MEASUREMENT": True, "kind": "SIM-06 scaled trace frame", "populations": k,
                        "base_run": os.path.basename(base_run.rstrip("/")), "base_reqdir": base_reqdir, "seed0": seed0}
    json.dump(cfg, open(f"{frame}/run_config.json", "w"), indent=1)
    with open(f"{base_run}/server_metrics/gateway.jsonl") as fi, open(f"{frame}/server_metrics/gateway.jsonl", "w") as fo:
        fo.write(fi.readline())
    print(f"frame {frame}: {k} populations")


if __name__ == "__main__":
    s0 = int(sys.argv[sys.argv.index("--seed0") + 1]) if "--seed0" in sys.argv else 6000
    main(*sys.argv[1:7], seed0=s0, frame_only="--frame-only" in sys.argv)
