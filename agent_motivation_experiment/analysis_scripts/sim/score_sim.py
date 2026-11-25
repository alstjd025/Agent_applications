"""Score a run directory with the dashboard's definitions (ladder95, per-class denominators) (EXP-179).

Calls score_run exactly as dashboard/sources/scoring.py:_work does and repeats its per-class
arithmetic, so a simulated run and a measured run are scored by the same code. Writes nothing
into the run directory; the verdict dump goes to a temporary directory.

usage: FS_SWE_TBT_MS=75 FS_SWE_TTFT_S=7 score_sim.py <run_dir> [<run_dir> ...]  -> JSON lines
"""
import json
import os
import sys
import tempfile

AN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "request_level")
sys.path.insert(0, AN)
os.environ.setdefault("FS_SWE_TBT_MS", "75")
os.environ.setdefault("FS_SWE_TTFT_S", "7")

import pandas as pd  # noqa: E402
from deadline_ladder_attainment import score_run  # noqa: E402


def score(run_dir, frac=0.95):
    name = os.path.basename(run_dir.rstrip("/"))
    with tempfile.TemporaryDirectory(dir="/home/nxclab/scratch") as tmp:
        res = score_run(run_dir, frac, dump_dir=tmp)
        req = pd.read_csv(os.path.join(tmp, name + ".csv"))
    live = req[~req["cutoff"]]
    met_all = req["ladder_ok"] & ~req["rejected"] & ~req["errored"] & ~req["cutoff"]
    per_class = {}
    for c, sub in live.groupby("class"):
        served = sub[~sub["rejected"]]
        per_class[c] = dict(admitted=float(100 * served["ladder_ok"].mean()),
                            rejected_pct=float(100 * sub["rejected"].mean()),
                            all_arrivals=float(100 * met_all[req["class"] == c].mean()))
    out = {k: (float(v) if hasattr(v, "__float__") else v) for k, v in res.items()}
    out.update(run=name, all_arrivals=float(100 * met_all.mean()), per_class=per_class)
    return out


if __name__ == "__main__":
    for d in sys.argv[1:]:
        print(json.dumps(score(d)))
