"""Write a policy-in-the-loop simulation as a run directory the dashboard reads like a measured run (EXP-181).

The directory is a SIMULATION. Its name ends in `__sim_<tag>`, it holds `sim_manifest.json`, its
run_config.json carries a "simulation" block, and every line this script writes into server_metrics/
carries "sim": true. The dashboard lists it from its own root (config paths.sim_results), never from
results/.

What is written, and from what:
  metrics.csv, tbt_events.jsonl   policy_rundir.py: the measured run's rows with the simulated decision
                                  and token times (ladder95 scores it exactly as a measured run)
  run_config.json                 the measured run's, plus "simulation"
  request_ids.jsonl               one line per routed request (id, task_id, client start/end), as the runner writes
  server_metrics/
    scheduler_dispatch.log        the policy's decisions as the scheduler logs them: instance -> port lines,
                                  one routing line per routed request, and for FluidServe one decision line
                                  per arrival (route, or shed with the simulated reason / gateway timeout)
    engine_<port>.jsonl           1 s samples from the simulated instance status (running, waiting, KV usage)
                                  and from the simulated token times (generation tokens, inter-token latency
                                  sum and count, as vLLM's counters). Preemptions are written only when the
                                  simulation had none (a constant 0); prefix-cache counters are not simulated.
    gateway.jsonl                 1 s samples: requests routed and not finished, requests held by the gateway
  Not written: scheduler.jsonl (the scheduler's CMS view adds its in-flight account, which the simulation
  does not export), and the dashboard recorder's FluidServe internals.

Simulated time maps to the client clock: epoch = (client start - trace arrival) of the measured run,
the median over its requests, + simulated seconds. The first sample is at the measured run's collector start, so
the time axes of the two runs coincide.

usage: sim_dashboard_dir.py <real_run_dir> <reqdir> <policy_out.jsonl> <status_log.jsonl> <scheduler_args_file> <dest>
                            [--holdback 3]
"""
import gzip
import json
import os
import shutil
import statistics
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import policy_rundir  # noqa: E402

TIER_OF_CLASS = {"chat": 50, "deepresearch": 100, "swe": 25}   # dashboard config.yaml classes.*.tier
INST_ID0 = 1000                                                 # simulated instance i is "1000+i" on port 8000+i


def glog(epoch):
    t = time.gmtime(epoch)
    return f"I{t.tm_mon:02d}{t.tm_mday:02d} {t.tm_hour:02d}:{t.tm_min:02d}:{t.tm_sec:02d}.{int((epoch % 1) * 1e6):06d}"


def sid(rid):
    return rid.replace(" ", "_")


def first_t(p):
    try:
        with open(p) as f:
            return float(json.loads(f.readline())["t"])
    except (OSError, ValueError, KeyError):
        return None


def main(real, reqdir, sim_out, status_log, args_file, dest, holdback=3):
    policy_rundir.main(real, reqdir, sim_out, dest, holdback=holdback)
    by_task = {}
    for line in gzip.open(f"{reqdir}/requests.jsonl.gz", "rt"):
        r = json.loads(line)
        by_task[r["task_id"]] = r
    offs = [float(r["client_start_epoch"]) - r["arrival_s"] for r in by_task.values()
            if r.get("client_start_epoch") is not None and r.get("arrival_s") is not None]
    off = statistics.median(offs)
    sim, inst_stats = {}, {}
    for line in open(sim_out):
        r = json.loads(line)
        if r["kind"] == "request":
            sim[r["id"]] = r
        elif r["kind"] == "instance":
            inst_stats[r["inst"]] = r
    n_inst = len(inst_stats)

    # run_config.json and request_ids.jsonl
    cfg = json.load(open(f"{real}/run_config.json"))
    cfg["simulation"] = {"SIMULATION": True, "measured_run": os.path.basename(real.rstrip("/")),
                         "policy_out": sim_out, "status_log": status_log, "num_instances": n_inst,
                         "note": "BLIS policy-in-the-loop simulation; see sim_manifest.json"}
    json.dump(cfg, open(f"{dest}/run_config.json", "w"), indent=1)
    import csv
    rows = [r for r in csv.DictReader(open(f"{dest}/metrics.csv")) if r["agent"] == "request"]
    row_of_task = {r["task_id"]: r for r in rows}
    sm = f"{dest}/server_metrics"
    os.makedirs(sm)
    t_real0 = first_t(f"{real}/server_metrics/gateway.jsonl") or (off + min(s["arrival_us"] for s in sim.values()) / 1e6)
    t_end = max(float(r["end_time"]) for r in rows if r["end_time"])
    with open(f"{dest}/request_ids.jsonl", "w") as fo:
        for task, rq in by_task.items():
            key = rq["request_id"] if isinstance(rq["request_id"], str) else f"task:{task}"
            s, row = sim.get(key), row_of_task.get(task)
            if s and s["decision"] == "route" and row and row["end_time"]:
                fo.write(json.dumps({"request_id": "cmpl-" + sid(s["id"]), "task_id": task, "start_time": float(row["start_time"]),
                                     "end_time": float(row["end_time"]), "sim": True}) + "\n")
    end_of = {}
    for task, rq in by_task.items():
        key = rq["request_id"] if isinstance(rq["request_id"], str) else f"task:{task}"
        row = row_of_task.get(task)
        if key in sim and row and row["end_time"]:
            end_of[key] = float(row["end_time"])

    # scheduler_dispatch.log
    fluid = " ".join(open(args_file).read().split()).find("--scheduling-policy fluidserve") >= 0
    events = []
    for s in sim.values():
        t = off + s["decided_us"] / 1e6 if s.get("decided_us") else off + s["arrival_us"] / 1e6
        events.append((t, s))
    events.sort(key=lambda x: x[0])
    with open(f"{sm}/scheduler_dispatch.log", "w") as fo:
        for i in range(n_inst):
            fo.write(f"{glog(t_real0)}       1 cms_read_client.go:0] [sim] instanceID={INST_ID0 + i}, inferType=neutral, "
                     f"api_server_port:{8000 + i}\n")
        for t, s in events:
            waited = (s["decided_us"] - s["arrival_us"]) / 1e3 if s.get("decided_us") else 0.0
            if s["decision"] in ("route", "engine_error"):
                fo.write(f"{glog(t)}       1 utils.go:0] [sim] dispatch request {sid(s['id'])} to neutral instance "
                         f"{INST_ID0 + s['inst']}\n")
            if fluid:
                dec = "route" if s["decision"] in ("route", "engine_error") else "shed"
                reason = "" if dec == "route" else f" reason={(s.get('reason') or s['decision']).replace(' ', '_')}"
                inst = INST_ID0 + s["inst"] if s.get("inst", -1) >= 0 else 0
                fo.write(f"{glog(t)}       1 fluidserve.go:0] [sim] dispatch request {sid(s['id'])} fsplacement "
                         f"tier={TIER_OF_CLASS.get(s['class'], 0)} waited={waited:.1f} sim=1 decision={dec} inst={inst}{reason}\n")

    # engine_<port>.jsonl
    grid = np.arange(np.floor(t_real0), np.ceil(t_end) + 1, 1.0)
    nb = len(grid)
    gen = np.zeros((n_inst, nb))
    itl_sum = np.zeros((n_inst, nb))
    itl_cnt = np.zeros((n_inst, nb))
    for s in sim.values():
        if s["decision"] != "route" or not s.get("ttft_set") or s.get("inst", -1) < 0:
            continue
        i = s["inst"]
        t0 = off + (s["decided_us"] + s["ttft_us"]) / 1e6
        gaps = np.asarray(s.get("itl_us") or [], float) / 1e6
        times = t0 + np.concatenate([[0.0], np.cumsum(gaps)])
        b = np.clip(((times - grid[0]) // 1).astype(int), 0, nb - 1)
        gen[i] += np.bincount(b, minlength=nb)
        if len(gaps):
            itl_sum[i] += np.bincount(b[1:], weights=gaps, minlength=nb)
            itl_cnt[i] += np.bincount(b[1:], minlength=nb)
    gen, itl_sum, itl_cnt = gen.cumsum(1), itl_sum.cumsum(1), itl_cnt.cumsum(1)
    run = np.full((n_inst, nb), np.nan)
    wait = np.full((n_inst, nb), np.nan)
    kv = np.full((n_inst, nb), np.nan)
    with open(status_log) as f:
        for line in f:
            d = json.loads(line)
            st = d["status"]
            i = int(st["instance_id"].removeprefix("inst"))
            b = int((off + d["t_us"] / 1e6 - grid[0]) // 1) + 1   # a status written inside second b-1 is the value at grid[b]
            b = max(b, 0)
            if b < nb:
                run[i, b] = st["num_running_requests"]
                wait[i, b] = st["num_waiting_requests"]
                tot = st["num_total_gpu_tokens"] or 1
                kv[i, b] = st["num_used_gpu_tokens"] / tot
    for a in (run, wait, kv):       # hold the last written status until the next one
        for i in range(n_inst):
            row = a[i]
            idx = np.where(np.isfinite(row), np.arange(nb), 0)
            np.maximum.accumulate(idx, out=idx)
            a[i] = np.where(np.isfinite(row[idx]), row[idx], 0.0)
    for i in range(n_inst):
        pre0 = inst_stats[i].get("preemptions", 0) == 0
        with open(f"{sm}/engine_{8000 + i}.jsonl", "w") as fo:
            for j in range(nb):
                d = {"t": float(grid[j]), "ok": True, "sim": True,
                     "vllm:num_requests_running|engine=0,sim=1": float(run[i, j]),
                     "vllm:num_requests_waiting|engine=0,sim=1": float(wait[i, j]),
                     "vllm:kv_cache_usage_perc|engine=0,sim=1": round(float(kv[i, j]), 5),
                     "vllm:generation_tokens_total|engine=0,sim=1": float(gen[i, j]),
                     "vllm:inter_token_latency_seconds_sum|engine=0,sim=1": round(float(itl_sum[i, j]), 6),
                     "vllm:inter_token_latency_seconds_count|engine=0,sim=1": float(itl_cnt[i, j])}
                if pre0:
                    d["vllm:num_preemptions_total|engine=0,sim=1"] = 0.0
                fo.write(json.dumps(d) + "\n")

    # gateway.jsonl
    cur = np.zeros(nb + 1)
    pend = np.zeros(nb + 1)
    for s in sim.values():
        a = off + s["arrival_us"] / 1e6
        dcd = off + s["decided_us"] / 1e6 if s.get("decided_us") else a
        ia, idd = int(max(0, (a - grid[0]) // 1 + 1)), int(max(0, (dcd - grid[0]) // 1 + 1))
        if idd > ia:
            pend[min(ia, nb)] += 1
            pend[min(idd, nb)] -= 1
        if s["decision"] == "route" and s["id"] in end_of:
            ie = int(max(0, (end_of[s["id"]] - grid[0]) // 1 + 1))
            if ie > idd:
                cur[min(idd, nb)] += 1
                cur[min(ie, nb)] -= 1
    cur, pend = cur.cumsum()[:nb], pend.cumsum()[:nb]
    with open(f"{sm}/gateway.jsonl", "w") as fo:
        for j in range(nb):
            fo.write(json.dumps({"t": float(grid[j]), "ok": True, "sim": True, "gateway_current_requests": float(cur[j]),
                                 "gateway_pending_requests": float(pend[j])}) + "\n")
    print(f"dashboard run directory {dest}: {n_inst} instances, {nb} s of samples, clock offset {off:.3f}")


if __name__ == "__main__":
    hb = int(sys.argv[sys.argv.index("--holdback") + 1]) if "--holdback" in sys.argv else 3
    main(*sys.argv[1:7], holdback=hb)
