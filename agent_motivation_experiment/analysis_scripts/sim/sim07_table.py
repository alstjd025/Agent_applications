"""SIM-07 accuracy table: every 70B x 4 condition with measured repeats against its deterministic simulation.

For each condition (policy x trace) and each metric: the measured mean, range and repeat count (the dashboard's
ladder95 scores of every finished, not excluded repeat of the same arm and workload, chosen as real_repeats.py
chooses them), the simulated value (score_P<tag>_<key>.json from run_policy_sim.sh), the difference, and the
verdict of the SIM-07 rule: "differs" when |sim - measured mean| > max(floor, measured range), floors 4 points
(all-arrivals, rejection, per-class all-arrivals), 1 point (admitted, per-class admitted), 5 % of the mean (goodput).
Run with the dashboard's Python.

usage: /home/nxclab/tools/dashboard-venv/bin/python sim07_table.py > sim07_table.md
"""
import json
import os
import sys

DASH = "/home/nxclab/llumnix_reproduce/dashboard"
LOGS = "/home/nxclab/scratch/simreplay/logs"
sys.path.insert(0, DASH)
os.chdir(DASH)

from sources import runs, scoring  # noqa: E402

# (policy label, trace, a measured run of the condition, simulation score file, note)
CONDITIONS = [
    ("FluidServe v0.62", "혼합", "261123_2138_exp178bhr1_fsxdual_shift", "score_Pv62_sim06_k1.json", "실측은 v0.61(lock-out 없음 확인)"),
    ("FluidServe v0.62", "chat만", "261127_0726_exp180hr1_fsxdual62_onlychat25", "score_Pv62_exp180hr1_dual62_chat25.json", ""),
    ("FluidServe v0.62", "deepresearch만", "261127_0220_exp180hr1_fsxdual_onlydr", "score_Pv62_exp180hr1_dual_dr.json", "실측은 v0.61(lock-out 없음 확인)"),
    ("FluidServe v0.62", "swe만", "261127_0107_exp180hr1_fsxdual_onlyswe", "score_Pv62_exp180hr1_dual_swe.json", "실측은 v0.61(lock-out 없음 확인)"),
    ("FluidServe v0.61", "혼합", "261123_2138_exp178bhr1_fsxdual_shift", "score_Pv6_exp178bhr1.json", ""),
    ("FluidServe v0.61", "chat만", "261126_2358_exp180hr1_fsxdual_onlychat25", "score_Pv6_exp180hr1_dual_chat25.json", "실측 두 번 모두 lock-out"),
    ("FluidServe v0.61", "deepresearch만", "261127_0220_exp180hr1_fsxdual_onlydr", "score_Pv6_exp180hr1_dual_dr.json", ""),
    ("FluidServe v0.61", "swe만", "261127_0107_exp180hr1_fsxdual_onlyswe", "score_Pv6_exp180hr1_dual_swe.json", ""),
    ("FluidServe v0.6", "혼합", "261116_1027_exp161hr1_fsg10dl_shift", "score_Pv6_exp161hr1_v06.json", ""),
    ("FluidServe v0.6", "chat만", "261117_0733_exp164hr1_fsg10dl_onlychat25", "score_Pv6_exp164hr1_v06_chat25.json", ""),
    ("FluidServe v0.6", "deepresearch만", "261117_1215_exp164hr1_fsg10dl_onlydr", "score_Pv6_exp164hr1_v06_dr.json", ""),
    ("FluidServe v0.6", "swe만", "261117_0955_exp164hr1_fsg10dl_onlyswe", "score_Pv6_exp164hr1_v06_swe.json", ""),
    ("PolyServe", "혼합", "261122_0648_exp175hr1_polyservept75_shift", "score_Pv6_exp175hr1_poly.json", ""),
    ("PolyServe (SIM-06 입력)", "혼합", "261122_0648_exp175hr1_polyservept75_shift", "score_Pv6s75_sim06_k1poly.json",
     "요청 표는 v0.61 run의 것(swe 75로 바꿈) = SIM-06 4대 점"),
    ("PolyServe", "chat만", "261117_2121_exp165hr1_polyservept75_onlychat25", "score_Pv6_exp165hr1_poly_chat25.json", ""),
    ("PolyServe", "deepresearch만", "261118_0200_exp165hr1_polyservept75_onlydr", "score_Pv6_exp165hr1_poly_dr.json", ""),
    ("PolyServe", "swe만", "261117_2340_exp165hr1_polyservept75_onlyswe", "score_Pv6_exp165hr1_poly_swe.json", ""),
    ("Llumnix SLO", "혼합", "261119_1929_exp168hr1_slot75inc_shift", "score_Pv6_exp168hr1_slot75inc.json", ""),
    ("Llumnix SLO", "chat만", "261117_2229_exp165hr1_slot75inc_onlychat25", "score_Pv6_exp165hr1_slot75inc_chat25.json", ""),
    ("Llumnix SLO", "deepresearch만", "261118_0313_exp165hr1_slot75inc_onlydr", "score_Pv6_exp165hr1_slot75inc_dr.json", ""),
    ("Llumnix SLO", "swe만", "261118_0048_exp165hr1_slot75inc_onlyswe", "score_Pv6_exp165hr1_slot75inc_swe.json", ""),
    # SIM-08: llm-d (measured configuration, predictor on the simulated clock); request tables of the FluidServe runs
    ("llm-d", "혼합", "261119_0834_exp167r1_llmdslot75_shift", "score_Pllmd3_sim06_k1poly.json", "요청 표는 v0.61 run의 것(swe 75)"),
    ("llm-d", "chat만", "261118_2027_exp165mr1_llmdslot75_onlychat25", "score_Pllmd3_exp180hr1_dual_chat25.json", "요청 표는 v0.61 run의 것"),
    ("llm-d", "deepresearch만", "261118_2252_exp165mr1_llmdslot75_onlydr", "score_Pllmd3_exp180hr1_dual_dr.json", "요청 표는 v0.61 run의 것"),
    ("llm-d", "swe만", "261118_2139_exp165mr1_llmdslot75_onlyswe", "score_Pllmd3_exp180hr1_dual_swe75.json", "요청 표는 v0.61 run의 것(swe 75)"),
]
CLASSES = ("chat", "deepresearch", "swe")


def metrics(s, mixed):
    m = {"모든 도착": (s.get("all_arrivals"), 4), "admitted": (s.get("admitted"), 1), "거절률": (s.get("rejected_pct"), 4),
         "goodput": (s.get("goodput_tok_s"), None)}
    if mixed:
        for c in CLASSES:
            pc = (s.get("per_class") or {}).get(c) or {}
            m[f"{c} 모든 도착"] = (pc.get("all_arrivals"), 4)
            m[f"{c} admitted"] = (pc.get("admitted"), 1)
    return m


def main():
    allr = runs.list_runs()
    key = lambda r: (r.get("arm"), r.get("workload"), r.get("rate"), r.get("duration_min"))
    out, summary = [], []
    for pol, trace, real, simf, note in CONDITIONS:
        ref = next(r for r in allr if r["name"] == real)
        reps = [r["name"] for r in allr if not r.get("sim") and r["state"] == "done" and not r["excluded"] and key(r) == key(ref)]
        scores = [s for s in (scoring.cached_score(n, runs.run_dir(n)) for n in reps) if s and not s.get("error")]
        p = os.path.join(LOGS, simf)
        if not os.path.exists(p):
            out.append(f"\n### {pol} — {trace}: 시뮬레이션 없음 ({simf})\n")
            continue
        sim = json.load(open(p))
        mixed = trace == "혼합"
        out.append(f"\n### {pol} — {trace} (실측 {len(scores)}회{', ' + note if note else ''})\n")
        out.append("| 지표 | 실측 평균 [범위] | 시뮬레이션 | 차이 | 판정 문턱 | 판정 |\n|---|---|---|---|---|---|")
        nd = 0
        sm = metrics(sim, mixed)
        for name, (sv, floor) in sm.items():
            rv = [metrics(s, mixed)[name][0] for s in scores]
            rv = [v for v in rv if v is not None]
            if sv is None or not rv:
                continue
            mean, lo, hi = sum(rv) / len(rv), min(rv), max(rv)
            fl = floor if floor is not None else 0.05 * mean
            thr = max(fl, hi - lo)
            d = sv - mean
            diff = abs(d) > thr
            nd += diff
            fmt = (lambda v: f"{v:,.0f}") if name == "goodput" else (lambda v: f"{v:.2f}")
            out.append(f"| {name} | {fmt(mean)} [{fmt(lo)}–{fmt(hi)}] | {fmt(sv)} | {d:+,.2f} | {fmt(thr)} | {'**다르다**' if diff else '같다'} |")
        summary.append((pol, trace, len(scores), len(sm), nd, sim.get("all_arrivals"), [metrics(s, False)["모든 도착"][0] for s in scores]))
    print("## 요약 (지표 수 중 '다르다'의 수)\n")
    print("| 정책 | trace | 실측 반복 | 지표 수 | 다른 지표 | 모든 도착: 실측 [범위] / 시뮬레이션 |\n|---|---|---|---|---|---|")
    for pol, trace, n, nm, nd, sa, ra in summary:
        print(f"| {pol} | {trace} | {n} | {nm} | {nd} | {sum(ra)/len(ra):.2f} [{min(ra):.2f}–{max(ra):.2f}] / {sa:.2f} |")
    print("\n".join(out))


if __name__ == "__main__":
    main()
