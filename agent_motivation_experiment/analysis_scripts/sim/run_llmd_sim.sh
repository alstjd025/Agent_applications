#!/bin/bash
# [SIM] One llm-d simulation of a request table, from arrivals to ladder95 score (SIM-08).
#
# BLIS's embedded llm-d router (fork with the predicted-latency routing hosted) with the measured llm-d
# configuration (scenario router block: sim_inputs/scen/router/llmd-paper-*.yaml), and the real latency
# predictor (llm-d-latency-predictor ec7626b, tools/llmdpredictor/host.py) on the simulated clock.
# Engines, step model and vLLM settings are those of run_policy_sim.sh.
#
# usage: run_llmd_sim.sh <key> <frame_run_dir_name> <scenario.yaml> <num_instances> <step_model.json> <tag>
#   key    request table under $SIMREPLAY/<key> (with llm-d's SLOs: llmd_inputs.py reqdir)
#   frame  run directory the simulated run is scored against, under $RESULTS_DIR (llmd_inputs.py frame)
# Outputs: $OUT/<key>_policy_<tag>.jsonl, $SIMRESULTS/<frame>__sim_<tag>, $SIMREPLAY/logs/score_P<tag>_<key>.json
set -eu
# CPU only: no process of this run may see a GPU (the cluster's GPUs are other people's; see host.py).
export CUDA_VISIBLE_DEVICES=
[ $# = 6 ] || { sed -n 2,14p "$0"; exit 2; }
K=$1; RUN=$2; SCEN=$3; N=$4; STEP=$5; TAG=$6
S=${SIMREPLAY:-/home/nxclab/scratch/simreplay}; OUT=${SIMOUT:-/NHNHOME/nxclab_simreplay/out}
SIMRESULTS=${SIMRESULTS:-/NHNHOME/nxclab_simreplay/sim_results}
BLIS=${BLIS_BIN:-/home/nxclab/tools/staging/blis-llmd}
PRED_PY=${PRED_PY:-/home/nxclab/tools/llmd-predictor/venv/bin/python}; PRED_SRC=${PRED_SRC:-/home/nxclab/tools/llmd-predictor/src}
PRED_HOST=${PRED_HOST:-/home/nxclab/blis/tools/llmdpredictor/host.py}; PRED_THREADS=${PRED_THREADS:-8}
PY=${PY:-/home/nxclab/miniconda3/envs/throttle/bin/python}; export PYTHONPYCACHEPREFIX=${PYTHONPYCACHEPREFIX:-/home/nxclab/scratch/pycache}
HERE=$(cd "$(dirname "$0")" && pwd); RES=${RESULTS_DIR:-/NHNHOME/nxclab_simreplay/sim08_frames}
SIMIN=${SIMIN:-$(cd "$HERE/../../sim_inputs" && pwd)}
EOS_CAP=${EOS_CAP:-4096}
mkdir -p "$OUT" "$S/logs" "$SIMRESULTS"
SIMOUT_F=$OUT/${K}_policy_${TAG}.jsonl; STATUS_F=$OUT/${K}_status_${TAG}.jsonl; D=$SIMRESULTS/${RUN}__sim_${TAG}
MODELS=$OUT/${K}_llmdpred_${TAG}
for p in "$SIMOUT_F" "$D" "$MODELS"; do [ -e "$p" ] && { echo "refusing to overwrite $p"; exit 1; }; done
cd "$SIMIN"
BLIS_V012_FREE_ORDER=1 BLIS_EOS_FINISH_CAP=$EOS_CAP BLIS_STEP_MODEL=$STEP BLIS_ZERO_HOST_OVERHEADS=1 BLIS_RESERVE_FULL_ISL=0 \
BLIS_POLICY_ARRIVALS=$S/$K/policy_arrivals.jsonl BLIS_POLICY_OUT=$SIMOUT_F BLIS_POLICY_ROUTER=llmd BLIS_LLMD_OBJECTIVE=sheddable \
TRAINING_SERVER_URL=http://training.sim PREDICTION_SERVER_URL=http://prediction.sim \
BLIS_LLMD_PREDICTOR="CUDA_VISIBLE_DEVICES= PYTHONHASHSEED=0 OMP_NUM_THREADS=$PRED_THREADS $PRED_PY $PRED_HOST $PRED_SRC $MODELS" \
  $BLIS replay --scenarios scen --scenario "$SCEN" --num-instances "$N" --trace-header dummy.yaml --trace-data dummy.csv \
  --horizon 100000000000 > "$S/logs/blis_${TAG}_${K}.log" 2>&1 || { echo "$K BLIS failed:"; tail -n 5 "$S/logs/blis_${TAG}_${K}.log"; exit 1; }
[ -s "$SIMOUT_F" ] || { echo "no simulation output $SIMOUT_F"; exit 1; }
grep -E "llm-d policy sim:|predictor host:|fatal|panic" "$S/logs/blis_${TAG}_${K}.log" | cut -c1-600 | sed "s/^/$K /"
: > "$STATUS_F"   # the llm-d path writes no Llumnix instance status; the converter reads an empty log
cd "$HERE"
$PY sim_dashboard_dir.py "$RES/$RUN" "$S/$K" "$SIMOUT_F" "$STATUS_F" /dev/null "$D"
python3 - "$D" <<EOF
import hashlib, json, os, subprocess, sys
md5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
git = lambda d: subprocess.run(['git', '-C', d, 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
json.dump({"SIMULATION": True, "kind": "llm-d router in the loop (SIM-08)", "frame_run": "$RUN", "key": "$K",
           "blis_md5": md5("$BLIS"), "blis_commit": git("/home/nxclab/blis"), "llmd_router_fork_commit": git("/home/nxclab/llmd-router-fork"),
           "predictor_src_commit": git("$PRED_SRC"), "predictor_host_md5": md5("$PRED_HOST"), "predictor_threads": $PRED_THREADS,
           "scenario": "$SCEN", "scenario_md5": md5("$SIMIN/scen/$SCEN"), "num_instances": $N,
           "router_files_md5": {f: md5("$SIMIN/scen/router/" + f) for f in sorted(os.listdir("$SIMIN/scen/router")) if f.startswith("llmd-paper")},
           "step_model": "$STEP", "step_model_md5": md5("$STEP"),
           "env": {"BLIS_V012_FREE_ORDER": "1", "BLIS_EOS_FINISH_CAP": "$EOS_CAP", "BLIS_ZERO_HOST_OVERHEADS": "1",
                   "BLIS_RESERVE_FULL_ISL": "0", "BLIS_LLMD_OBJECTIVE": "sheddable", "PYTHONHASHSEED": "0"},
           "arrivals_md5": md5("$S/$K/policy_arrivals.jsonl"), "policy_out": "$SIMOUT_F", "policy_out_md5": md5("$SIMOUT_F"),
           "created": __import__("time").strftime("%Y-%m-%d %H:%M:%S")},
          open(sys.argv[1] + "/sim_manifest.json", "w"), indent=1)
EOF
$PY score_sim.py "$D" 2>/dev/null > "$S/logs/score_P${TAG}_${K}.json"
echo "$K scored -> $S/logs/score_P${TAG}_${K}.json"
