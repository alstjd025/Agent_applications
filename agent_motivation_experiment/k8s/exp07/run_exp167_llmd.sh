#!/usr/bin/env bash
# EXP-167 (2026-11-19). Copy of run_exp166_llmd.sh with the predictor quantile chosen per run
# and the mixed hour trace added:
#   LLMD_Q=0.5  arm llmdp50slot75; both predictor ConfigMaps must say 0.5 (predictor-paper-p50.yaml)
#   LLMD_Q=0.9  arm llmdslot75 (the paper's); the key must be ABSENT from both (predictor-paper.yaml),
#               i.e. the predictor's own default 0.9
#   the training server must log "for quantile $LLMD_Q" ten minutes in.
#   variant shift = the paper's hour trace dyn60_shift_m2Am1B_b1045.csv with
#   mix_dyn60_shift_m2Am1B_b1045_t75fair.json, 12 load processes -- the pair run_exp109_llmd.sh ran.
# The chain applies the right predictor manifest before each run; this driver only checks it.
#
# EXP-165 (2026-11-19). Copy of run_exp109_llmd.sh (the paper's llm-d hour-trace driver)
# for the single-class hour traces. Changes:
#   - `full <session> <variant>`: variant onlychat25 | onlyswe | onlydr picks the trace and
#     the fair config (swe tbt_ms 75; llm-d reads tbt_ms literally), as run_exp165_hour.sh does
#     for PolyServe and Llumnix SLO; onlychat25 runs 36 load processes (the same sed on
#     LOAD_PROCS as run_exp165_hour.sh; runner-exp114llmd-p36.template.yaml differs from
#     runner-exp71-llmd-dyn.template.yaml only in that line).
#   - after the engine restart, ms_dev/scripts/llmd_endpoints.py regenerates the endpoints
#     ConfigMap and syncs the InferencePool's targetPorts (from run_exp139_llmd.sh).
#   - the stack must be the paper's version (deploy/llmd/router-paper.yaml, predictor-paper.yaml):
#     EPP rebuilt from llm-d-router 644a885639ac (its :main image is untagged), predictor 04e44cd.
#     preflight checks the images and the host binary; after the predictor-stack restart the EPP
#     must report commit 644a885639ac... in llm_d_epp_info, or the run is aborted.
# EXP-66 — llm-d predicted-latency (arm llmd-slo) on EXP-53's rate sweep.
#
# Design and judgement rules: llumnix_reproduce/archive/llumnix_reproduce/ms_dev/notes/llmd-baseline.md
# and experiments/EXP-66_llm-d-baseline.md. This script only executes them.
#
# One condition is:
#   1. restart the engine and the three pods that hold predictor state
#   2. check the training server really came back with zero samples
#   3. pre-run 3 minutes at the condition's own rate so the predictor trains
#   4. wait until all four engines are idle
#   5. measure 8 minutes (the runner adds its usual 60 s warmup, as EXP-53 did)
#   6. copy the Envoy access log slice and the EPP metrics into the result dir
#
# Why the driver owns the restarts rather than --restart-per-condition: the
# runner's restart helper knows about deploy/scheduler and deploy/gateway, and
# neither is in this path. What has to come back, and in this order, is the
# engine and then the predictor trio -- and "the predictor" is three pods, not
# one. If any of the three keeps state across conditions the model is better at
# the later, higher rates and the rate curve itself is wrong.
#
# Usage:
#   ./run_exp66_llmd.sh smoke              one condition at 45 req/s
#   ./run_exp66_llmd.sh rep 1              all eight rates, repeat 1
#   ./run_exp66_llmd.sh rep 2              all eight rates, repeat 2
set -uo pipefail
LLMD_Q="${LLMD_Q:?set LLMD_Q=0.5 or 0.9}"
case "$LLMD_Q" in 0.5) LLMD_ARM=llmdp50slot75 ;; 0.9) LLMD_ARM=llmdslot75 ;; *) echo "LLMD_Q must be 0.5 or 0.9"; exit 2 ;; esac

NS=llumnix
LLMD_NS=llmd
HERE="$(cd "$(dirname "$0")" && pwd)"
HOSTWORK=/home/nxclab/llumnix_reproduce/Agent_applications/agent_motivation_experiment
# m1f, not m1. swe's real SLO is E2E <= 30 s and the analysis scores it that way
# whatever this file says, but llm-d cannot express an end-to-end budget: it takes
# x-llm-d-slo-tpot-ms literally. m1's decomposition (11,800, 25) puts the per-token
# target at the idle-state decode ITL median measured in EXP-16, which is exceeded
# almost immediately under load -- the 2026-08-07 smoke ran on m1 and llm-d
# rejected 17-49% of the swe classes for exactly that reason. Llumnix SLO hit the
# same wall first and m1f was written for it: (2,500, 52) is the pair closest to
# FluidServe's nominal pace that still fits 30 s at the measured output length,
# 2,500 + 520.2 x 52 = 29,550. Using it here gives llm-d the same treatment as the
# other baseline that cannot state an end-to-end budget.
# Full account: archive/llumnix_reproduce/ms_dev/notes/llmd-baseline.md section 3.3, CLAUDE.md trap group A.
# EXP-108. The per-token form of the agent class's promise: TTFT 7 s + 75 ms per
# token. llm-d reads slo.<class>.tbt_ms literally as the per-token target -- it
# has no way to express an end-to-end budget -- so this file states 75. The
# slofair file it used before states 52, which was the restatement of the old
# 30 s end-to-end budget. Scoring moves with it: FS_SWE_TBT_MS=75.
WCFG=/work/workload_configs/mix_short_m1_t75fair.json
# The hour-trace pair, used only by the `full` entry point below.
# EXP-109. The mix-shift hour, not the fullb hour this driver shipped with. The
# recent hour work (EXP-104/105/107) is all on this trace, and llm-d's existing
# hour runs are on fullb -- a different arrival curve and a different mix
# trajectory, so they cannot be laid over the other arms here.
DYN_TRACE=/work/traces/dynamic/canonical/dyn60_shift_m2Am1B_b1045.csv
# llm-d reads slo.<class>.tbt_ms literally as the per-token target, so it gets
# the file that states 75 rather than the one that keeps 25 as FluidServe's tier
# key. Scoring for both is FS_SWE_TBT_MS=75.
DYN_WCFG=/work/workload_configs/mix_dyn60_shift_m2Am1B_b1045_t75fair.json
ENVOY_LOG=/home/nxclab/tools/llmd-envoy/envoy_access.log
META="$HOSTWORK/results/exp66_meta"
# The fleet's size comes from configmap/llumnix-model (written by
# ms_dev/scripts/switch_model.py), not from a literal here: with a literal four,
# an eight-instance fleet gets four endpoints registered with llm-d and half the
# fleet is simply never routed to, which looks like a policy result.
ENGINE_PORTS=$(kubectl -n llumnix get cm llumnix-model -o jsonpath='{.data.ENGINE_PORTS}' 2>/dev/null | tr ',' ' ')
[ -n "$ENGINE_PORTS" ] || ENGINE_PORTS="8000 8001 8002 8003"
echo "[driver] engine ports: $ENGINE_PORTS"

# EXP-53's eight rates, in rpm. Kept in this order so a partial run is a prefix
# of the full one and the low rates, which are the cheap ones, land first.
# EXP-108: the eight rates of the fixed static set (10 15 20 25 35 45 55 70
# req/s), NOT the list this driver shipped with. The llm-d column of
# paper_experiment/static_sweep_2026-08 was filled by EXP-68 (35-70) and
# EXP-70/80 (10-25) rather than by this driver's default, so keeping the default
# would produce a curve that cannot be laid over the other arms'.
RATES_RPM="600 900 1200 1500 2100 2700 3300 4200"
PRERUN_MIN=3
MEASURE_MIN=8

mkdir -p "$META"

say() { echo "[exp66] $(date -u +%H:%M:%S) $*"; }

engine_ip() { kubectl -n $NS get pod neutral-0 -o jsonpath='{.status.podIP}' 2>/dev/null; }

# --- preflight ---------------------------------------------------------------
# Refuses to start on the states that have silently produced meaningless runs
# before: a full disk, an engine-side scheduler left on, and -- specific to this
# experiment -- an llm-d stack that is not actually the slo arm.
preflight() {
  kubectl get nodes -o jsonpath='{.items[*].status.conditions[?(@.type=="DiskPressure")].status}' \
    | grep -q True && { say "ABORT: node has DiskPressure"; return 1; }

  local extra
  extra=$(kubectl -n $NS get lws neutral -o json | python3 -c "
import json,sys
c=[c for c in json.load(sys.stdin)['spec']['leaderWorkerTemplate']['workerTemplate']['spec']['containers'] if c['name']=='vllm'][0]
print(next((e.get('value','') for e in c.get('env',[]) if e['name']=='SCHED_EXTRA_ARGS'),'unset'))")
  [ "$extra" = "" ] || { say "ABORT: engine has SCHED_EXTRA_ARGS='$extra', want empty (stock FIFO)"; return 1; }

  local mig
  mig=$(kubectl -n $NS get lws neutral -o json | python3 -c "
import json,sys
c=[c for c in json.load(sys.stdin)['spec']['leaderWorkerTemplate']['workerTemplate']['spec']['containers'] if c['name']=='vllm'][0]
print(next((e.get('value','') for e in c.get('env',[]) if e['name']=='LLUMNIX_ENABLE_MIGRATION'),'unset'))")
  [ "$mig" = "0" ] || { say "ABORT: engine migration is '$mig', want 0"; return 1; }

  # The arm is the ConfigMap the EPP mounts. Reading the label is not enough --
  # the plugin list is what decides behaviour -- so both are checked.
  local arm
  arm=$(kubectl -n $LLMD_NS get cm llmd-epp-config -o jsonpath='{.metadata.labels.llmd\.arm}' 2>/dev/null)
  [ "$arm" = "slo" ] || { say "ABORT: llmd-epp-config is arm '$arm', want 'slo'"; return 1; }
  kubectl -n $LLMD_NS get cm llmd-epp-config -o jsonpath='{.data.config\.yaml}' \
    | grep -q "latency-slo-admitter" \
    || { say "ABORT: EPP config has no latency-slo-admitter"; return 1; }
  kubectl -n $LLMD_NS get cm llmd-epp-config -o jsonpath='{.data.config\.yaml}' \
    | grep -q "streamingMode: true" \
    || { say "ABORT: EPP config does not set streamingMode: true"; return 1; }

  # Path B, i.e. rejection is possible at all.
  kubectl -n $NS get inferencepool llmd-engines >/dev/null 2>&1 \
    || { say "ABORT: InferencePool llmd-engines missing"; return 1; }
  local prio
  prio=$(kubectl -n $NS get inferenceobjective sheddable -o jsonpath='{.spec.priority}' 2>/dev/null)
  [ "$prio" = "-1" ] || { say "ABORT: InferenceObjective sheddable priority is '$prio', want -1"; return 1; }

  # EXP-165. The paper's llm-d version, not whatever :main is today.
  local img
  img=$(kubectl -n $LLMD_NS get deploy llmd-router -o jsonpath='{.spec.template.spec.containers[?(@.name=="epp")].command[0]}')
  [ "$img" = "/llmdbin/epp-644a8856" ] || { say "ABORT: EPP command is '$img', want /llmdbin/epp-644a8856 (deploy/llmd/router-paper.yaml)"; return 1; }
  [ "$(sha256sum < /home/nxclab/tools/llmd-bin/epp-644a8856 | cut -c1-16)" = "c735485348dac37e" ] \
    || { say "ABORT: /home/nxclab/tools/llmd-bin/epp-644a8856 is not the 644a8856 build"; return 1; }
  img=$(kubectl -n $LLMD_NS get deploy llmd-training-server llmd-prediction-server -o jsonpath='{.items[*].spec.template.spec.containers[0].image}')
  # ec7626b, not 04e44cd: see the header of deploy/llmd/predictor-paper.yaml (04e44cd cannot train).
  case "$img" in *490d6bb951a9e3f4a60dfec80241c4d19b63a8019fe7386cdcd64944f1f80ae4*8322e60463cfdf4841117f40643dde995b72de48fbcdbaa94d00f6159378fc6d*) ;;
    *) say "ABORT: predictor images are '$img', want the ec7626b digests (deploy/llmd/predictor-paper.yaml)"; return 1 ;; esac

  # EXP-167. The quantile this run asks for, on both sides.
  local q1 q2 want
  q1=$(kubectl -n $LLMD_NS get cm latency-predictor-config -o jsonpath='{.data.LATENCY_QUANTILE_ALPHA}')
  q2=$(kubectl -n $LLMD_NS get cm prediction-server-config -o jsonpath='{.data.LATENCY_QUANTILE_ALPHA}')
  case "$LLMD_Q" in 0.5) want="0.5/0.5" ;; 0.9) want="/" ;; esac
  [ "$q1/$q2" = "$want" ] || { say "ABORT: predictor quantile keys are '$q1'/'$q2', want '$want' for LLMD_Q=$LLMD_Q"; return 1; }

  [ -s "$ENVOY_LOG" ] || touch "$ENVOY_LOG"
  say "preflight ok: arm=slo, pool present, sheddable priority=-1, engine stock FIFO, migration off, paper llm-d version pinned, predictor quantile $LLMD_Q"
}

# --- restarts ----------------------------------------------------------------
restart_engine() {
  local old
  old=$(kubectl -n $NS get pod neutral-0 -o jsonpath='{.metadata.uid}' 2>/dev/null)
  kubectl -n $NS delete pod neutral-0 --wait=false >/dev/null 2>&1
  local i uid ready
  for i in $(seq 1 240); do
    uid=$(kubectl -n $NS get pod neutral-0 -o jsonpath='{.metadata.uid}' 2>/dev/null)
    ready=$(kubectl -n $NS get pod neutral-0 -o jsonpath='{.status.containerStatuses[*].ready}' 2>/dev/null)
    [ -n "$uid" ] && [ "$uid" != "$old" ] && [ "$ready" = "true true" ] && break
    sleep 5
  done
  [ "$ready" = "true true" ] || { say "ABORT: neutral-0 not ready after restart"; return 1; }
  # Ready is not serving: wait for all four API servers to answer.
  local ip p ok
  ip=$(engine_ip)
  for i in $(seq 1 240); do
    ok=1
    for p in $ENGINE_PORTS; do
      curl -sf -m 3 -o /dev/null "http://$ip:$p/v1/models" || ok=0
    done
    [ "$ok" = "1" ] && break
    sleep 5
  done
  [ "$ok" = "1" ] || { say "ABORT: engines not serving after restart"; return 1; }
  say "engine restarted and serving on all four ports (ip $ip)"
}

# The three places predictor state lives. Restarting one or two of them leaks:
# the prediction servers keep serving a cached model after the training server
# comes back empty, and the EPP keeps an unflushed sample buffer.
restart_predictor_stack() {
  kubectl -n $LLMD_NS rollout restart deploy/llmd-training-server deploy/llmd-prediction-server deploy/llmd-router >/dev/null
  local d
  for d in llmd-training-server llmd-prediction-server llmd-router; do
    kubectl -n $LLMD_NS rollout status "deploy/$d" --timeout=300s >/dev/null \
      || { say "ABORT: $d did not roll out"; return 1; }
  done
  say "predictor stack restarted (training, prediction x3, epp)"
}

# Direct evidence that the reset happened, rather than the assumption that a
# rollout implies it. The training server logs its sample count once a second;
# the first line after a restart has to say zero.
verify_predictor_empty() {
  local i n
  for i in $(seq 1 30); do
    n=$(kubectl -n $LLMD_NS logs deploy/llmd-training-server --tail=200 2>/dev/null \
        | grep -oE "only [0-9]+ samples" | head -1 | grep -oE "[0-9]+")
    [ -n "$n" ] && break
    sleep 2
  done
  [ -n "$n" ] || { say "ABORT: training server never logged a sample count"; return 1; }
  [ "$n" = "0" ] || { say "ABORT: training server came back with $n samples, want 0"; return 1; }
  say "verified: training server restarted with 0 samples"
}

# --- drain -------------------------------------------------------------------
# A fixed sleep cannot tell whether it was long enough. This reads the engines.
drain() {
  local ip i p run wait total
  ip=$(engine_ip)
  for i in $(seq 1 100); do  # 100 x 3 s = 5 min ceiling
    total=0
    for p in $ENGINE_PORTS; do
      run=$(curl -sf -m 3 "http://$ip:$p/metrics" | awk '/^vllm:num_requests_running/{s+=$2} END{printf "%d", s+0}')
      wait=$(curl -sf -m 3 "http://$ip:$p/metrics" | awk '/^vllm:num_requests_waiting/{s+=$2} END{printf "%d", s+0}')
      total=$(( total + run + wait ))
    done
    [ "$total" = "0" ] && { say "drained after $(( i * 3 ))s"; return 0; }
    sleep 3
  done
  say "WARNING: engines still hold $total requests after 5 min; continuing"
}

# --- job control -------------------------------------------------------------
wait_job() {  # $1 job, $2 deadline minutes
  local job=$1 deadline=$(( $2 * 60 / 10 )) i st
  for i in $(seq 1 "$deadline"); do
    st=$(kubectl -n $NS get job "$job" -o jsonpath='{.status.conditions[*].type}' 2>/dev/null)
    case "$st" in
      *Complete*) return 0 ;;
      *Failed*)   say "$job reached condition Failed"; return 1 ;;
    esac
    sleep 10
  done
  # EXP-109. Delete the Job on giving up, so that "the driver gave up" and "the
  # load stopped" are the same event. A runner left behind means the next arm
  # measures a fleet carrying another hour of backlog -- which is what happened
  # on 2026-09-01 with the vLLM router's hour.
  say "ABORT: $job did not finish within $2 minutes -- deleting it"
  kubectl -n $NS logs "job/$job" --tail=20 2>/dev/null | sed 's/^/[llmd]   /'
  kubectl -n $NS delete job "$job" --ignore-not-found >/dev/null
  for i in $(seq 1 30); do
    kubectl -n $NS get pods -l job-name="$job" --no-headers 2>/dev/null | grep -q . || break
    sleep 10
  done
  return 1
}

launch() {  # $1 job, $2 session, $3 rates rpm, $4 durmin
  local job=$1 session=$2 rates=$3 durmin=$4
  kubectl -n $NS delete job "$job" --ignore-not-found >/dev/null
  sed -e "s/__JOBNAME__/$job/" -e "s/__SESSION__/$session/" \
      -e "s/__RATES__/$rates/" -e "s/__DURMIN__/$durmin/" -e "s/__ARM__/$LLMD_ARM/" \
      -e "s#__WCFG__#$WCFG#" \
      "$HERE/runner-exp66.template.yaml" | kubectl apply -f - >/dev/null
}

# --- collection --------------------------------------------------------------
# Envoy's file access logger buffers for about ten seconds, so copying the
# moment a job ends drops the tail of the condition -- and the loss looks like a
# routing failure rather than a copy that was too early. Wait for the size to
# stop moving, then take the slice this condition wrote.
# EXP-165. The first attempt ran with a predictor whose train() always failed; the EPP
# then predicted a constant 10 ms and llm-d was not SLO-aware at all, while every check
# above passed. So, some minutes into the run: the training server must have trained
# and never failed, and the EPP's predictions since the run started must not be 10 ms.
# Here-strings, not `echo "$log" | grep -q`: under pipefail, grep -q exits at the first
# match, echo dies of SIGPIPE and the pipeline reads as failed -- which made the
# "trained" test always fail and the "Critical error" test never fire.
verify_predictor_live() {  # $1 = EPP predicted-ttft sum, $2 = its count, both at run start
  local ip m log i
  for i in $(seq 1 60); do sleep 10; done   # 10 minutes in
  log=$(kubectl -n $LLMD_NS logs deploy/llmd-training-server --tail=5000 2>/dev/null)
  grep -q "Critical error in train" <<< "$log" && { say "ABORT: training server reports 'Critical error in train'"; return 1; }
  grep -q "model trained on" <<< "$log" || { say "ABORT: training server has not trained a model 10 minutes in"; return 1; }
  grep -q "for quantile $LLMD_Q" <<< "$log" || { say "ABORT: training server is not fitting quantile $LLMD_Q"; return 1; }
  ip=$(kubectl -n $LLMD_NS get pods -l app=llmd-router --field-selector=status.phase=Running -o go-template='{{range .items}}{{if not .metadata.deletionTimestamp}}{{.status.podIP}}{{end}}{{end}}')
  m=$(curl -sf -m 5 "http://$ip:9090/metrics" | awk -v s0="$1" -v c0="$2" '
      /^inference_objective_request_predicted_ttft_seconds_sum/{s=$2} /^inference_objective_request_predicted_ttft_seconds_count/{c=$2}
      END{ if (c-c0 > 0) printf "%.1f", 1000*(s-s0)/(c-c0); else print "none" }')
  case "$m" in none|"") say "ABORT: EPP made no TTFT predictions 10 minutes in"; return 1 ;; esac
  awk -v m="$m" 'BEGIN{exit !(m > 9.5 && m < 10.5)}' && { say "ABORT: EPP predicted TTFT averages ${m} ms, the untrained 10 ms constant"; return 1; }
  say "verified: predictor trained ($(grep -c 'model trained on' <<< "$log") model fits), EPP mean predicted TTFT since start ${m} ms"
}
epp_pred_ttft() {  # prints "sum count" of the EPP's predicted-TTFT histogram
  local ip; ip=$(kubectl -n $LLMD_NS get pods -l app=llmd-router --field-selector=status.phase=Running -o go-template='{{range .items}}{{if not .metadata.deletionTimestamp}}{{.status.podIP}}{{end}}{{end}}')
  curl -sf -m 5 "http://$ip:9090/metrics" | awk '/^inference_objective_request_predicted_ttft_seconds_sum/{s=$2} /^inference_objective_request_predicted_ttft_seconds_count/{c=$2} END{print s+0, c+0}'
}
verify_epp_commit() {
  local ip c i
  for i in $(seq 1 30); do
    ip=$(kubectl -n $LLMD_NS get pods -l app=llmd-router --field-selector=status.phase=Running -o go-template='{{range .items}}{{if not .metadata.deletionTimestamp}}{{.status.podIP}}{{end}}{{end}}')
    c=$(curl -sf -m 5 "http://$ip:9090/metrics" | grep -oE 'llm_d_epp_info\{[^}]*commit="[0-9a-f]+"' | grep -oE '[0-9a-f]{40}')
    [ -n "$c" ] && break
    sleep 5
  done
  [ "$c" = "644a885639ac64ca09d6f35af3a67fe61bcc2e31" ] || { say "ABORT: EPP reports commit '$c', want 644a885639ac..."; return 1; }
  say "verified: EPP commit $c"
}
collect() {  # $1 session, $2 envoy byte offset at condition start
  local session=$1 off=$2
  local dir a b i
  dir=$(ls -dt "$HOSTWORK"/results/*"${session}"* 2>/dev/null | head -1)
  [ -n "$dir" ] || { say "WARNING: no result dir for $session"; return 1; }

  a=$(stat -c%s "$ENVOY_LOG"); sleep 12
  for i in $(seq 1 10); do
    b=$(stat -c%s "$ENVOY_LOG")
    [ "$a" = "$b" ] && break
    a=$b; sleep 6
  done
  tail -c "+$(( off + 1 ))" "$ENVOY_LOG" > "$dir/envoy_access.log"
  local n; n=$(wc -l < "$dir/envoy_access.log")

  local eppip; eppip=$(kubectl -n $LLMD_NS get svc llmd-router -o jsonpath='{.spec.clusterIP}')
  curl -sf -m 10 "http://$eppip:9090/metrics" > "$dir/epp_metrics.txt" || say "WARNING: EPP metrics scrape failed"
  kubectl -n $LLMD_NS get cm llmd-epp-config -o jsonpath='{.data.config\.yaml}' > "$dir/epp_config.yaml"
  kubectl -n $LLMD_NS logs deploy/llmd-training-server --tail=2000 > "$dir/training_server.log" 2>/dev/null

  say "collected into $(basename "$dir"): envoy lines=$n"
}

# --- one condition -----------------------------------------------------------
condition() {  # $1 rate rpm, $2 session
  local rate=$1 session=$2
  say "=== condition $session rate=${rate}rpm"
  restart_engine            || return 1
  restart_predictor_stack   || return 1
  verify_predictor_empty    || return 1

  say "pre-run ${PRERUN_MIN}min at ${rate}rpm (discarded)"
  launch "bench-runner-exp109-prerun" "${session}_PRERUN" "$rate" "$PRERUN_MIN"
  wait_job "bench-runner-exp109-prerun" 30 || { say "pre-run failed"; return 1; }
  kubectl -n $NS delete job bench-runner-exp109-prerun --ignore-not-found >/dev/null

  local trained
  trained=$(kubectl -n $LLMD_NS logs deploy/llmd-training-server --tail=50 2>/dev/null \
            | grep -oE "only [0-9]+ samples" | tail -1 | grep -oE "[0-9]+")
  say "after pre-run: training server sample line = '${trained:-<training, not skipping>}'"

  drain
  local off; off=$(stat -c%s "$ENVOY_LOG")

  say "measure ${MEASURE_MIN}min at ${rate}rpm"
  launch "bench-runner-exp109" "$session" "$rate" "$MEASURE_MIN"
  wait_job "bench-runner-exp109" 60 || {
    say "measurement failed"; kubectl -n $NS logs job/bench-runner-exp109 --tail=60; return 1; }
  kubectl -n $NS logs job/bench-runner-exp109 --tail=400 2>/dev/null | grep -aE "Success:|rc=" | tail -3
  kubectl -n $NS delete job bench-runner-exp109 --ignore-not-found >/dev/null

  collect "$session" "$off"
  say "=== condition $session DONE"
}

# --- entry points ------------------------------------------------------------
case "${1:-}" in
  smoke)
    preflight || exit 1
    condition 2700 "exp66smoke_llmdslo_m1f" || exit 1
    say "SMOKE DONE"
    ;;
  # EXP-68 adds a single-rate entry so a chain can interleave this arm with the
  # FluidServe driver at one rate instead of running the whole sweep. Everything
  # else -- engine restart, predictor stack reset, the 3 min pre-run, the drain,
  # the 8 min measure -- is unchanged, so an llm-d condition here is the same
  # condition EXP-66 ran.
  one)
    preflight || exit 1
    condition "${2:?usage: one <rate-rpm> <session>}" "${3:?session}" || exit 1
    say "ONE DONE"
    ;;
  # EXP-71. The hour-long trace. llm-d had no trace path at all: WCFG above is a
  # static config and `condition` only knows a rate in rpm. This entry swaps both
  # for the dynamic pair -- the m1f workload config, because llm-d cannot express
  # an end-to-end budget and would otherwise read swe's 25 ms tier key as a
  # per-token target, and the trace whose class plan that config names.
  #
  # No pre-run here. The 3 min pre-run exists to give the predictor a warm start
  # at a rate the measured run will then hold; a trace whose rate moves between
  # 10.8 and 45.0 req/s has no such rate, and the trace carries its own 60 s
  # warmup segment. The predictor therefore learns during the measured hour,
  # which is what a deployment would do, and it is stated in the record rather
  # than hidden.
  full)
    session="${2:?usage: full <session> <variant>}"
    variant="${3:?usage: full <session> <variant>}"
    procs=12
    case "$variant" in
      onlychat25) DYN_TRACE=/work/traces/dynamic/canonical/dyn60_onlychat_b25112.csv
                  DYN_WCFG=/work/workload_configs/mix_dyn60_onlychat_b25112_t75fair.json; procs=36 ;;
      onlyswe)    DYN_TRACE=/work/traces/dynamic/canonical/dyn60_onlyswe_b1045.csv
                  DYN_WCFG=/work/workload_configs/mix_dyn60_onlyswe_b1045_t75rfair.json ;;
      onlydr)     DYN_TRACE=/work/traces/dynamic/canonical/dyn60_onlydr_b1045.csv
                  DYN_WCFG=/work/workload_configs/mix_dyn60_onlydr_b1045_t75fair.json ;;
      shift)      DYN_TRACE=/work/traces/dynamic/canonical/dyn60_shift_m2Am1B_b1045.csv
                  DYN_WCFG=/work/workload_configs/mix_dyn60_shift_m2Am1B_b1045_t75fair.json ;;
      # EXP-183 (2026-12-15): the 8 x Llama-3.1-8B fleet's 6.2x hour trace, standard and half
      # budgets, with the same fair workload files and 36 load processes as run_exp176_hour.sh.
      shift62)    DYN_TRACE=/work/traces/dynamic/canonical/dyn60_shift_m2Am1B_b1045_x620.csv
                  DYN_WCFG=/work/workload_configs/mix_dyn60_shift_m2Am1B_b1045_x620_t75fair.json; procs=36 ;;
      shift62h)   DYN_TRACE=/work/traces/dynamic/canonical/dyn60_shift_m2Am1B_b1045_x620.csv
                  DYN_WCFG=/work/workload_configs/mix_dyn60_shift_m2Am1B_b1045_x620_c25d50s38ftc2500d5000s3500fair.json; procs=36 ;;
      *) say "ABORT: unknown variant '$variant'"; exit 1 ;;
    esac
    [ -s "${HOSTWORK}${DYN_TRACE#/work}" ] && [ -s "${HOSTWORK}${DYN_WCFG#/work}" ] || { say "ABORT: missing $DYN_TRACE or $DYN_WCFG"; exit 1; }
    preflight || exit 1
    say "=== hour trace $session ($variant, ${DYN_WCFG##*/}, $procs load processes)"
    restart_engine            || exit 1
    python3 /home/nxclab/llumnix_reproduce/ms_dev/scripts/llmd_endpoints.py \
      || { say "ABORT: llm-d endpoints/InferencePool did not verify"; exit 1; }
    restart_predictor_stack   || exit 1
    verify_predictor_empty    || exit 1
    verify_epp_commit         || exit 1
    drain
    off=$(stat -c%s "$ENVOY_LOG")
    pred0=$(epp_pred_ttft)
    kubectl -n $NS delete job bench-runner-exp167llmd --ignore-not-found >/dev/null
    sed -e "s/__JOBNAME__/bench-runner-exp167llmd/" -e "s/__SESSION__/$session/" \
        -e "s/__ARM__/$LLMD_ARM/" \
        -e "s#__TRACE__#$DYN_TRACE#" -e "s#__WCFG__#$DYN_WCFG#" \
        -e "s/{ name: LOAD_PROCS, value: \"12\" }/{ name: LOAD_PROCS, value: \"$procs\" }/" \
        "$HERE/runner-exp71-llmd-dyn.template.yaml" | kubectl apply -f - >/dev/null
    kubectl -n $NS get job bench-runner-exp167llmd >/dev/null 2>&1 || { say "ABORT: runner Job was not created"; exit 1; }
    verify_predictor_live $pred0 || { kubectl -n $NS delete job bench-runner-exp167llmd --ignore-not-found >/dev/null; exit 1; }
    wait_job "bench-runner-exp167llmd" 120 || {
      say "hour trace failed"; kubectl -n $NS logs job/bench-runner-exp167llmd --tail=60; exit 1; }
    kubectl -n $NS logs job/bench-runner-exp167llmd --tail=400 2>/dev/null | grep -aE "Success:|rc=" | tail -3
    kubectl -n $NS delete job bench-runner-exp167llmd --ignore-not-found >/dev/null
    collect "$session" "$off"
    say "=== hour trace $session DONE"
    ;;
  rep)
    rep="${2:?usage: rep <n>}"
    preflight || exit 1
    for r in $RATES_RPM; do
      condition "$r" "${SESSION_PREFIX_BASE:-exp108}r${rep}_llmdslot75_t75fair" || { say "stopping at ${r}rpm"; exit 1; }
    done
    say "=== EXP-66 REPEAT ${rep} DONE $(date -u +%Y-%m-%d\ %H:%M:%S)Z"
    ;;
  *)
    echo "usage: $0 {smoke|one <rpm> <session>|full <session>|rep <n>}"; exit 2 ;;
esac
