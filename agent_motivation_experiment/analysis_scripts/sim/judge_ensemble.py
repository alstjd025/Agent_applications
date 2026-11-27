"""Judge simulation ensembles against measured repeats, metric by metric (SIM-05).

For one measured run: the measured repeats' values come from the dashboard's comparison output
(/api/simcompare, saved as simcmp_<sim run>.json, whose rows hold every measured repeat's value of each
metric), and the simulation seeds' values from score_sim.py (score_P<tag>-s<seed>_<key>.json).
A metric "differs" when |sim mean - measured mean| > max(floor, measured range, sim range); floors are
the hour-trace ones (all-arrivals and rejection 4 pt, admitted 1 pt, goodput 5 %). A metric whose sim range
exceeds twice its floor is flagged "wide" even when it does not differ: the ensemble is too spread to
say it matches.

usage: judge_ensemble.py <logs_dir> <simcmp json of any sim of that measured run> <key> <tag> <seed> [<seed> ...]
"""
import json
import os
import sys

METRICS = [  # (row group, row metric prefix in simcmp, score_sim key, floor, is_pct)
    ("", "모든 도착 % (미완료도 위반", "all_arrivals", 4.0, False),
    ("", "admitted %", "admitted", 1.0, False),
    ("", "거절률 %", "rejected_pct", 4.0, False),
    ("", "token goodput", "goodput_tok_s", 5.0, True),
]
PER_CLASS = [("모든 도착 % (미완료도 위반)", "all_arrivals", 4.0), ("admitted %", "admitted", 1.0), ("거절률 %", "rejected_pct", 4.0)]


def last_json(path):
    return json.loads(open(path).read().strip().splitlines()[-1])


def main(logs, simcmp, key, tag, seeds):
    cmp_ = json.load(open(simcmp))
    sims = []
    for s in seeds:
        p = os.path.join(logs, f"score_P{tag}-s{s}_{key}.json")
        if os.path.exists(p):
            sims.append(last_json(p))
    rows = []

    def real_of(group, prefix):
        for r in cmp_["rows"]:
            if (r["group"] or "") == group and r["metric"].startswith(prefix):
                return [v for v in r["real"] if v is not None]
        return []

    def judge(label, rv, sv, floor, pct):
        if not rv or not sv:
            return
        rm, sm = sum(rv) / len(rv), sum(sv) / len(sv)
        rr, sr = max(rv) - min(rv), max(sv) - min(sv)
        if pct:
            diff, thr, srn = 100 * (sm / rm - 1), max(floor, 100 * rr / rm, 100 * sr / rm), 100 * sr / rm
        else:
            diff, thr, srn = sm - rm, max(floor, rr, sr), sr
        rows.append(dict(metric=label, real=rv, sim=sv, real_mean=rm, sim_mean=sm, diff=diff, threshold=thr,
                         verdict="다름" if abs(diff) > thr else "같음", wide=srn > 2 * floor, unit="%" if pct else "pt"))

    for group, prefix, k, floor, pct in METRICS:
        judge(k, real_of(group, prefix), [s[k] for s in sims], floor, pct)
    classes = sorted({c for s in sims for c in s.get("per_class", {})})
    if len(classes) > 1:
        for c in classes:
            for prefix, k, floor in PER_CLASS:
                judge(f"{c}.{k}", real_of(c, prefix), [s["per_class"][c][k] for s in sims if c in s.get("per_class", {})], floor, False)
    out = dict(key=key, real=cmp_["real"], repeats=cmp_["repeats"], tag=tag, seeds=len(sims), rows=rows,
               n_differ=sum(r["verdict"] == "다름" for r in rows), n_wide=sum(r["wide"] for r in rows))
    print(json.dumps(out))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:])
