"""Score 70B mixed-hour runs (variant 'shift') with the dashboard's scoring worker, standard budgets
(swe per-token 75 ms / TTFT 7 s, the paper's ladder95), one fresh process per run like exp176/score.py."""
import json, os, sys
REPO = "/home/nxclab/llumnix_reproduce"
RES = f"{REPO}/Agent_applications/agent_motivation_experiment/results"
ANALYSIS = f"{REPO}/Agent_applications/agent_motivation_experiment/analysis_scripts/request_level"
ENV = dict(FS_SWE_TBT_MS="75", FS_SWE_TTFT_S="7")
OUT = "/home/nxclab/scratch/fig70b/scores"
for a in sys.argv[1:]:
    name = os.path.basename(a.rstrip("/")); rd = os.path.join(RES, name)
    assert name.endswith("_shift"), name
    pid = os.fork()
    if pid == 0:
        sys.path.insert(0, f"{REPO}/dashboard"); sys.path.insert(0, f"{REPO}/dashboard/sources")
        os.chdir(f"{REPO}/dashboard")
        from scoring import _init_worker, _work
        _init_worker(ENV, ANALYSIS)
        out = _work(rd, f"{OUT}/{name}", 0.95, "fig70b:shift")
        out["budgets_env"] = ENV
        os.makedirs(f"{OUT}/{name}", exist_ok=True)
        json.dump(out, open(f"{OUT}/{name}/score.json", "w"), indent=1)
        print(name, "error" if out.get("error") else f"all {out.get('all_arrivals'):.2f} admitted {out.get('admitted'):.2f} rej {out.get('rejected_pct'):.2f}", out.get("error", ""), flush=True)
        os._exit(0)
    os.waitpid(pid, 0)
