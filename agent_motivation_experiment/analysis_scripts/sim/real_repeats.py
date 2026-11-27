"""Measured repeats of a run and their metric values, in the shape of the dashboard's /api/simcompare output (SIM-05).

Uses the dashboard's own run listing and score cache (dashboard/sources), so the repeats are chosen by the same
rule as the comparison page (same arm, workload, rate and length; finished, not excluded, not a simulation) and
the values are the dashboard's ladder95 scores. Needed for measured runs that have no simulation directory under
sim_results yet, where /api/simcompare cannot be called. Run with the dashboard's Python.

usage: /home/nxclab/tools/dashboard-venv/bin/python real_repeats.py <measured run name>  > simcmp_<...>.json
"""
import json
import os
import sys

DASH = "/home/nxclab/llumnix_reproduce/dashboard"
sys.path.insert(0, DASH)
os.chdir(DASH)

from sources import runs, scoring  # noqa: E402


def main(real):
    allr = runs.list_runs()
    ref = next(r for r in allr if r["name"] == real)
    key = lambda r: (r.get("arm"), r.get("workload"), r.get("rate"), r.get("duration_min"))
    reps = [r["name"] for r in allr if not r.get("sim") and r["state"] == "done" and not r["excluded"] and key(r) == key(ref)]
    scores = {}
    for n in ([real] if real not in reps else []) + reps:
        sc = scoring.cached_score(n, runs.run_dir(n))
        if sc and not sc.get("error"):
            scores[n] = sc
    rows = []

    def add(group, label, get):
        rows.append(dict(group=group, metric=label, real=[get(s) for s in scores.values() if get(s) is not None]))
    add("", "모든 도착 % (미완료도 위반, evidence.md 값)", lambda s: s.get("all_arrivals"))
    add("", "admitted %", lambda s: s.get("admitted"))
    add("", "거절률 %", lambda s: s.get("rejected_pct"))
    add("", "token goodput tok/s", lambda s: s.get("goodput_tok_s"))
    for c in sorted({c for s in scores.values() for c in (s.get("per_class") or {})}):
        pc = lambda s, k, c=c: ((s.get("per_class") or {}).get(c) or {}).get(k)
        add(c, "모든 도착 % (미완료도 위반)", lambda s, c=c: pc(s, "all_arrivals"))
        add(c, "admitted %", lambda s, c=c: pc(s, "admitted"))
        add(c, "거절률 %", lambda s, c=c: pc(s, "rejected_pct"))
    print(json.dumps(dict(real=real, repeats=list(scores), rows=rows)))


if __name__ == "__main__":
    main(sys.argv[1])
