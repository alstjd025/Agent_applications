"""Score any run directory (measured or simulated dashboard dir) with the dashboard's ladder95 worker at
explicit budgets. usage: score_any.py <std|half> <run_dir> <out_dir>"""
import json, os, sys
REPO = "/home/nxclab/llumnix_reproduce"
ANALYSIS = f"{REPO}/Agent_applications/agent_motivation_experiment/analysis_scripts/request_level"
ENV = {"std": dict(FS_SWE_TBT_MS="75", FS_SWE_TTFT_S="7"),
       "half": dict(FS_CHAT_TTFT_S="2.5", FS_DR_TTFT_S="5", FS_SWE_TTFT_S="3.5",
                    FS_CHAT_TBT_MS="25", FS_DR_TBT_MS="50", FS_SWE_TBT_MS="38")}
b, rd, out = sys.argv[1], sys.argv[2].rstrip("/"), sys.argv[3]
sys.path.insert(0, f"{REPO}/dashboard"); sys.path.insert(0, f"{REPO}/dashboard/sources")
os.chdir(f"{REPO}/dashboard")
from scoring import _init_worker, _work
_init_worker(ENV[b], ANALYSIS)
os.makedirs(out, exist_ok=True)
r = _work(rd, out, 0.95, f"any:{b}"); r["budgets_env"] = ENV[b]
json.dump(r, open(f"{out}/score.json", "w"), indent=1)
print(os.path.basename(rd), b, "error" if r.get("error") else f"all {r['all_arrivals']:.2f} admitted {r['admitted']:.2f} window {r['window_s']:.0f}", r.get("error", ""))
