"""Inputs for an llm-d simulation of a measured trace (SIM-08).

llm-d's measured runs have no request table of their own (build_requests.py reads the Llumnix scheduler's dispatch
log, which an llm-d run does not write), so an llm-d simulation replays the request table of another run of the same
trace -- the FluidServe run SIM-06/SIM-07 already use -- with the SLOs llm-d's clients sent:
chat 5000/50, deepresearch 10000/100, swe 7000/75 ms (TTFT/TPOT; workload_config.slo of the llm-d runs). Only swe
differs from the FluidServe encoding, which writes swe's TPOT as its class label 25 (the real budget 75 comes in
through --fluidserve-class-budgets).

  reqdir <src> <dst>             policy_arrivals.jsonl and requests.jsonl.gz of <src> with swe's TPOT objective 75
                                 (asserts the number of rows changed), summary.json noting it
  frame <measured run> <dst>     a synthetic measured-run frame (metrics.csv, run_config.json, server_metrics/gateway.jsonl)
                                 of <measured run> under a new name, marked NOT a measurement, so the simulated run
                                 directory is named for llm-d and scored on the same rows
"""
import gzip
import json
import os
import shutil
import sys


def reqdir(src, dst):
    os.makedirs(dst, exist_ok=False)
    n = 0
    with open(f"{src}/policy_arrivals.jsonl") as fi, open(f"{dst}/policy_arrivals.jsonl", "w") as fo:
        for line in fi:
            a = json.loads(line)
            if a["class"] == "swe" and a["tpot_slo_ms"] != 75:
                assert a["tpot_slo_ms"] == 25 and a["ttft_slo_ms"] == 7000, a
                a["tpot_slo_ms"] = 75
                n += 1
                line = json.dumps(a) + "\n"
            fo.write(line)
    m = 0
    with gzip.open(f"{src}/requests.jsonl.gz", "rt") as fi, gzip.open(f"{dst}/requests.jsonl.gz", "wt") as fo:
        for line in fi:
            r = json.loads(line)
            if r.get("class") == "swe" and r.get("tbt_slo_ms") not in (None, 75):
                assert r["tbt_slo_ms"] == 25, r.get("tbt_slo_ms")
                r["tbt_slo_ms"] = 75
                m += 1
                line = json.dumps(r) + "\n"
            fo.write(line)
    s = json.load(open(f"{src}/summary.json")) if os.path.exists(f"{src}/summary.json") else {}
    s["llmd_inputs"] = {"source": os.path.realpath(src), "swe_tpot_changed_arrivals": n, "swe_tbt_changed_rows": m}
    json.dump(s, open(f"{dst}/summary.json", "w"), indent=1)
    print(f"{dst}: swe TPOT 25 -> 75 in {n} arrivals and {m} request rows")


def frame(run, dst):
    os.makedirs(os.path.join(dst, "server_metrics"), exist_ok=False)
    shutil.copyfile(f"{run}/metrics.csv", f"{dst}/metrics.csv")
    with open(f"{run}/server_metrics/gateway.jsonl") as fi, open(f"{dst}/server_metrics/gateway.jsonl", "w") as fo:
        fo.write(fi.readline())
    cfg = json.load(open(f"{run}/run_config.json"))
    cfg["synthetic"] = {"NOT_A_MEASUREMENT": True, "kind": "SIM-08 llm-d frame: another policy's measured rows, renamed",
                        "base_run": os.path.basename(run.rstrip("/"))}
    json.dump(cfg, open(f"{dst}/run_config.json", "w"), indent=1)
    print(f"frame {dst} <- {run}")


if __name__ == "__main__":
    {"reqdir": reqdir, "frame": frame}[sys.argv[1]](*sys.argv[2:])
