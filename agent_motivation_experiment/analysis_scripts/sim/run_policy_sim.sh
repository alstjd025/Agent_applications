#!/bin/bash
# [SIM] One policy-in-the-loop simulation of a measured run, from request table to ladder95 score (SIM-03).
#
# The real Llumnix policy code runs in the simulation host (cmd/simhost on feat/simhost) with the flags the
# measured run's scheduler started with; BLIS runs the engines with the vLLM 0.12 settings and the fitted
# step-time model. Every simulated arrival is decided again by the policy (no measured routing is reused).
#
# Optional step-time jitter (SIM-05): BLIS_STEP_NOISE="sigma,phi" and BLIS_STEP_NOISE_SEED in the environment are passed
# to BLIS and recorded in sim_manifest.json.
#
# usage: run_policy_sim.sh <key> <real_run_dir_name> <args_file> <retry_ms> <wait_ms> <scenario.yaml> \
#                          <num_instances> <step_model.json> <profiling_dir> <tag>
#   key         request table under $SIMREPLAY/<key> (build_requests.py / build_prompts.py)
#   retry/wait  the gateway's --wait-scheduling-retry-interval / --wait-scheduling-timeout of the measured
#               run (FluidServe 500/35000, the other arms 1000/5000; recorded per run by the dashboard)
#   tag         names the outputs: $OUT/<key>_{policy,status}_<tag>.jsonl, $SIMRESULTS/<real run>__sim_<tag>,
#               $SIMREPLAY/logs/score_P<tag>_<key>.json
# The simulated run directory is a SIMULATION: its name ends in "__sim_<tag>", it lives under $SIMRESULTS (which
# the dashboard lists separately from results/), and sim_manifest.json records the binaries, inputs and settings
# that produced it (sim_dashboard_dir.py writes the rest of the layout). Re-running with the same inputs gives
# byte-identical policy output (BLIS determinism; the host sorts the one map iteration that was unordered).
set -eu
[ $# = 10 ] || { sed -n 2,18p "$0"; exit 2; }
K=$1; RUN=$2; ARGS=$3; RETRY=$4; WAIT=$5; SCEN=$6; N=$7; STEP=$8; PROF=$9; TAG=${10}
S=${SIMREPLAY:-/home/nxclab/scratch/simreplay}; OUT=${SIMOUT:-/NHNHOME/nxclab_simreplay/out}
SIMRESULTS=${SIMRESULTS:-/NHNHOME/nxclab_simreplay/sim_results}
BLIS=${BLIS_BIN:-/home/nxclab/blis/bin/blis}; HOST=${SIMHOST_BIN:-/home/nxclab/tools/staging/simhost}
PY=${PY:-/home/nxclab/miniconda3/envs/throttle/bin/python}; export PYTHONPYCACHEPREFIX=${PYTHONPYCACHEPREFIX:-/home/nxclab/scratch/pycache}
HERE=$(cd "$(dirname "$0")" && pwd); RES=${RESULTS_DIR:-$HERE/../../results}  # RESULTS_DIR: where <real_run_dir_name> lives (SIM-06 synthetic frames)
# scenario directory and trace placeholders: the versioned copies in sim_inputs/ (git, 2026-11-27)
SIMIN=${SIMIN:-$(cd "$HERE/../../sim_inputs" && pwd)}
EOS_CAP=${EOS_CAP:-4096}
mkdir -p "$OUT" "$S/logs" "$SIMRESULTS"
[ -s "$S/$K/policy_arrivals.jsonl" ] || $PY "$HERE/policy_arrivals.py" "$S/$K" "$S/$K/policy_arrivals.jsonl"
SIMOUT_F=$OUT/${K}_policy_${TAG}.jsonl; STATUS_F=$OUT/${K}_status_${TAG}.jsonl; D=$SIMRESULTS/${RUN}__sim_${TAG}
[ -e "$SIMOUT_F" ] && { echo "refusing to overwrite $SIMOUT_F"; exit 1; }
[ -e "$D" ] && { echo "refusing to overwrite $D"; exit 1; }
cd "$SIMIN"
BLIS_V012_FREE_ORDER=1 BLIS_EOS_FINISH_CAP=$EOS_CAP BLIS_STEP_MODEL=$STEP BLIS_ZERO_HOST_OVERHEADS=1 BLIS_RESERVE_FULL_ISL=0 \
BLIS_POLICY_STATUS_LOG=$STATUS_F BLIS_POLICY_ARRIVALS=$S/$K/policy_arrivals.jsonl BLIS_POLICY_HOST="$HOST @$ARGS --sim-profiling-dir $PROF 2>$S/logs/simhost_${TAG}_${K}.err" \
BLIS_POLICY_RETRY_MS=$RETRY BLIS_POLICY_WAIT_MS=$WAIT BLIS_POLICY_OUT=$SIMOUT_F \
  $BLIS replay --scenarios scen --scenario "$SCEN" --num-instances "$N" --trace-header dummy.yaml --trace-data dummy.csv \
  --horizon 100000000000 > "$S/logs/blis_${TAG}_${K}.log" 2>&1 || { echo "$K BLIS failed:"; tail -n 5 "$S/logs/blis_${TAG}_${K}.log"; exit 1; }
grep -E "policy sim:|fatal|panic" "$S/logs/blis_${TAG}_${K}.log" | sed "s/^/$K /"
cd "$HERE"
$PY sim_dashboard_dir.py "$RES/$RUN" "$S/$K" "$SIMOUT_F" "$STATUS_F" "$ARGS" "$D"
python3 - "$D" <<EOF
import hashlib, json, os, subprocess, sys
md5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
git = lambda d: subprocess.run(['git', '-C', d, 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
json.dump({"SIMULATION": True, "kind": "policy-in-the-loop (SIM-03)", "measured_run": "$RUN", "key": "$K",
           "blis_md5": md5("$BLIS"), "blis_commit": git(os.path.dirname(os.path.dirname("$BLIS"))),
           "simhost_md5": md5("$HOST"), "scheduler_args": open("$ARGS").read().split(),
           "gateway_retry_ms": $RETRY, "gateway_wait_ms": $WAIT, "scenario": "$SCEN", "num_instances": $N,
           "step_model": "$STEP", "step_model_md5": md5("$STEP"), "profiling_dir": "$PROF",
           "scenario_md5": md5("$SIMIN/scen/$SCEN"), "args_md5": md5("$ARGS"),
           "env": {"BLIS_V012_FREE_ORDER": "1", "BLIS_EOS_FINISH_CAP": "$EOS_CAP", "BLIS_ZERO_HOST_OVERHEADS": "1",
                   "BLIS_RESERVE_FULL_ISL": "0",
                   "BLIS_STEP_NOISE": "${BLIS_STEP_NOISE:-}", "BLIS_STEP_NOISE_SEED": "${BLIS_STEP_NOISE_SEED:-}"},
           "arrivals_md5": md5("$S/$K/policy_arrivals.jsonl"), "policy_out": "$SIMOUT_F", "policy_out_md5": md5("$SIMOUT_F"),
           "status_log": "$STATUS_F", "created": __import__("time").strftime("%Y-%m-%d %H:%M:%S")},
          open(sys.argv[1] + "/sim_manifest.json", "w"), indent=1)
EOF
$PY score_sim.py "$D" 2>/dev/null > "$S/logs/score_P${TAG}_${K}.json"
echo "$K scored -> $S/logs/score_P${TAG}_${K}.json"
