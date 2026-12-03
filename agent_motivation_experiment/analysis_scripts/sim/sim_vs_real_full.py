"""Every metric of every 70B x 4 condition that has measured runs, each measured run and the simulation side by side (SIM-07/08).

For each condition (policy x trace) and each run (every measured repeat, then the simulation):
  scores (ladder95, the dashboard's definitions): all arrivals (offered), admitted, rejection %, token goodput,
      and per class (chat, deepresearch, swe) all arrivals, admitted, rejection %;
  latency of the requests the scorer counts as served (latency() below): TTFT (s) and the request's mean time
      between streamed chunks (ms), mean, p50, p90, p99, overall and per class.
Measured repeats are chosen as the dashboard's comparison page does (same arm, workload, rate, length; finished,
not excluded, not a simulation); scores are the dashboard's cached ladder95 scores for measured runs and
score_sim.py's output (logs/score_P*.json) for simulations. Run with the dashboard's Python.

usage: /home/nxclab/tools/dashboard-venv/bin/python sim_vs_real_full.py <out.json>
"""
import csv
import json
import os
import sys

import numpy as np

DASH = "/home/nxclab/llumnix_reproduce/dashboard"
LOGS = "/home/nxclab/scratch/simreplay/logs"
SIMRES = "/NHNHOME/nxclab_simreplay/sim_results"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, DASH)
sys.path.insert(0, os.path.join(HERE, "..", "request_level"))
cwd = os.getcwd()
os.chdir(DASH)
from sources import runs, scoring  # noqa: E402
os.chdir(cwd)
from deadline_ladder_attainment import class_of  # noqa: E402
from exp22_fluidserve import WARMUP_S, DRAIN_S, truthy  # noqa: E402

CLASSES = ("chat", "deepresearch", "swe")
# (policy, trace, a measured run of the condition, simulated run dir, its score file, note)
CONDITIONS = [
    ("FluidServe v0.62", "혼합", "261123_2138_exp178bhr1_fsxdual_shift", "261123_2138_sim06k1_fsxdual62_shift__sim_v62", "score_Pv62_sim06_k1.json", "실측은 v0.61(이 trace에서 lock-out 없음)"),
    ("FluidServe v0.62", "chat만", "261127_0726_exp180hr1_fsxdual62_onlychat25", "261127_0726_exp180hr1_fsxdual62_onlychat25__sim_v62", "score_Pv62_exp180hr1_dual62_chat25.json", ""),
    ("FluidServe v0.62", "deepresearch만", "261127_0220_exp180hr1_fsxdual_onlydr", "261127_0220_exp180hr1_fsxdual_onlydr__sim_v62", "score_Pv62_exp180hr1_dual_dr.json", "실측은 v0.61(이 trace에서 lock-out 없음)"),
    ("FluidServe v0.62", "swe만", "261127_0107_exp180hr1_fsxdual_onlyswe", "261127_0107_exp180hr1_fsxdual_onlyswe__sim_v62", "score_Pv62_exp180hr1_dual_swe.json", "실측은 v0.61(이 trace에서 lock-out 없음)"),
    ("PolyServe", "혼합", "261122_0648_exp175hr1_polyservept75_shift", "261122_0648_exp175hr1_polyservept75_shift__sim_v6", "score_Pv6_exp175hr1_poly.json", "시뮬 요청 표: PolyServe 자기 run"),
    ("PolyServe", "혼합 (SIM-06 입력)", "261122_0648_exp175hr1_polyservept75_shift", "261123_2138_sim06k1_polyservept75_shift__sim_v6s75", "score_Pv6s75_sim06_k1poly.json", "시뮬 요청 표: v0.61 run의 것(swe 75) = 규모 실험 4대 점"),
    ("PolyServe", "chat만", "261117_2121_exp165hr1_polyservept75_onlychat25", "261117_2121_exp165hr1_polyservept75_onlychat25__sim_v6", "score_Pv6_exp165hr1_poly_chat25.json", ""),
    ("PolyServe", "deepresearch만", "261118_0200_exp165hr1_polyservept75_onlydr", "261118_0200_exp165hr1_polyservept75_onlydr__sim_v6", "score_Pv6_exp165hr1_poly_dr.json", ""),
    ("PolyServe", "swe만", "261117_2340_exp165hr1_polyservept75_onlyswe", "261117_2340_exp165hr1_polyservept75_onlyswe__sim_v6", "score_Pv6_exp165hr1_poly_swe.json", ""),
    ("Llumnix SLO", "혼합", "261119_1929_exp168hr1_slot75inc_shift", "261119_1929_exp168hr1_slot75inc_shift__sim_v6", "score_Pv6_exp168hr1_slot75inc.json", ""),
    ("Llumnix SLO", "chat만", "261117_2229_exp165hr1_slot75inc_onlychat25", "261117_2229_exp165hr1_slot75inc_onlychat25__sim_v6", "score_Pv6_exp165hr1_slot75inc_chat25.json", ""),
    ("Llumnix SLO", "deepresearch만", "261118_0313_exp165hr1_slot75inc_onlydr", "261118_0313_exp165hr1_slot75inc_onlydr__sim_v6", "score_Pv6_exp165hr1_slot75inc_dr.json", ""),
    ("Llumnix SLO", "swe만", "261118_0048_exp165hr1_slot75inc_onlyswe", "261118_0048_exp165hr1_slot75inc_onlyswe__sim_v6", "score_Pv6_exp165hr1_slot75inc_swe.json", ""),
    ("llm-d", "혼합", "261119_0834_exp167r1_llmdslot75_shift", "261123_2138_sim08_llmdslot75_shift__sim_llmd3", "score_Pllmd3_sim06_k1poly.json", "시뮬 요청 표: v0.61 run의 것(swe 75) = 규모 실험 4대 점"),
    ("llm-d", "chat만", "261118_2027_exp165mr1_llmdslot75_onlychat25", "261126_2358_sim08_llmdslot75_onlychat25__sim_llmd3", "score_Pllmd3_exp180hr1_dual_chat25.json", "시뮬 요청 표: v0.61 run의 것"),
    ("llm-d", "deepresearch만", "261118_2252_exp165mr1_llmdslot75_onlydr", "261127_0220_sim08_llmdslot75_onlydr__sim_llmd3", "score_Pllmd3_exp180hr1_dual_dr.json", "시뮬 요청 표: v0.61 run의 것"),
    ("llm-d", "swe만", "261118_2139_exp165mr1_llmdslot75_onlyswe", "261127_0107_sim08_llmdslot75_onlyswe__sim_llmd3", "score_Pllmd3_exp180hr1_dual_swe75.json", "시뮬 요청 표: v0.61 run의 것(swe 75)"),
]


def latency(run_dir):
    """TTFT (s) and mean time between chunks (ms) of the requests the ladder95 scorer counts as served.

    The population and the events are the scorer's own (deadline_ladder_attainment.score_run): rows of
    metrics.csv inside the analysis window (WARMUP_S after the first arrival, DRAIN_S before the end), not
    rejected, not errored or timed out, not cut off at the run end; and each request's chunk_events from
    tbt_events.jsonl. TTFT = the first chunk's arrival offset; TBT = (last - first chunk offset) / (chunks - 1),
    the per-chunk interval the scorer's deadlines (TTFT budget + chunk_idx x TBT budget) are applied to.
    metrics.csv's own latency and token columns are not used: a simulated row keeps the measured row's
    values where the simulation changed nothing it rewrites (output_tokens, tbt_mean_ms).
    """
    import pandas as pd
    m = pd.read_csv(os.path.join(run_dir, "metrics.csv"), low_memory=False)
    m = m[m["agent"] != "job_summary"].copy()
    t0 = m["start_time"].min()
    m["rel"] = m["start_time"] - t0
    end = min(m["end_time"].max() - t0, m["rel"].max())
    m = m[(m["rel"] >= WARMUP_S) & (m["rel"] < end - DRAIN_S)].copy()
    rej = truthy(m, "is_rejected")
    err = truthy(m, "is_error") | truthy(m, "is_timeout")
    cut = truthy(m, "is_server_terminated") & ~rej & ~err
    served = m[~rej & ~err & ~cut]
    keys = set(zip(served["task_id"], served["call_index"], served["iteration"]))
    ttft = {c: [] for c in CLASSES + ("all",)}
    tbt = {c: [] for c in CLASSES + ("all",)}
    with open(os.path.join(run_dir, "tbt_events.jsonl")) as f:
        for line in f:
            if '"agent": "request"' not in line:
                continue
            r = json.loads(line)
            if (r.get("task_id"), r.get("call_index"), r.get("iteration")) not in keys:
                continue
            ev = [e["arrival_offset_ms"] for e in (r.get("chunk_events") or []) if e.get("arrival_offset_ms") is not None]
            if not ev:
                continue
            c = class_of(r["task_id"])
            for k in (c, "all"):
                if k not in ttft:
                    continue
                ttft[k].append(ev[0] / 1000.0)
                if len(ev) > 1:
                    tbt[k].append((ev[-1] - ev[0]) / (len(ev) - 1))
    out = {}
    for k in ttft:
        a, b = np.asarray(ttft[k]), np.asarray(tbt[k])
        if len(a):
            out[k] = {"n": int(len(a)), "ttft_mean": float(a.mean()), "ttft_p50": float(np.percentile(a, 50)),
                      "ttft_p90": float(np.percentile(a, 90)), "ttft_p99": float(np.percentile(a, 99)),
                      "tbt_mean": float(b.mean()) if len(b) else None, "tbt_p50": float(np.percentile(b, 50)) if len(b) else None,
                      "tbt_p90": float(np.percentile(b, 90)) if len(b) else None, "tbt_p99": float(np.percentile(b, 99)) if len(b) else None}
    return out


def scores(s):
    pc = s.get("per_class") or {}
    d = {"all_arrivals": s.get("all_arrivals"), "admitted": s.get("admitted"), "rejected_pct": s.get("rejected_pct"),
         "goodput_tok_s": s.get("goodput_tok_s")}
    for c in CLASSES:
        if c in pc:
            d[f"{c}_all_arrivals"] = pc[c].get("all_arrivals")
            d[f"{c}_admitted"] = pc[c].get("admitted")
            d[f"{c}_rejected_pct"] = pc[c].get("rejected_pct")
    return d


def main(out_path):
    os.chdir(DASH)
    allr = runs.list_runs()
    key = lambda r: (r.get("arm"), r.get("workload"), r.get("rate"), r.get("duration_min"))
    result = []
    for pol, trace, real, simdir, simscore, note in CONDITIONS:
        ref = next(r for r in allr if r["name"] == real)
        reps = sorted(r["name"] for r in allr if not r.get("sim") and r["state"] == "done" and not r["excluded"] and key(r) == key(ref))
        cols = []
        for n in reps:
            sc = scoring.cached_score(n, runs.run_dir(n))
            if not sc or sc.get("error"):
                continue
            cols.append({"name": n, "kind": "실측", "scores": scores(sc), "latency": latency(runs.run_dir(n))})
        s = json.load(open(os.path.join(LOGS, simscore)))
        cols.append({"name": simdir, "kind": "시뮬", "scores": scores(s), "latency": latency(os.path.join(SIMRES, simdir))})
        result.append({"policy": pol, "trace": trace, "note": note, "runs": cols})
        print(f"{pol} {trace}: {len(cols) - 1} measured + simulation", flush=True)
    json.dump(result, open(out_path, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
