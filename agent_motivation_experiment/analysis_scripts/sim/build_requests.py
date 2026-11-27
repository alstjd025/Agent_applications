"""Stage B of the simulator replay: one row per trace arrival, with exact prompt token ids.

Inputs (all read-only):
  RUN_DIR/metrics.csv, request_ids.jsonl, run_config.json,
  RUN_DIR/server_metrics/{scheduler_dispatch.log, engine_800?.jsonl},
  the trace csv named in run_config (class plan, one row per arrival),
  cache/prompts.pkl from build_prompts.py,
  cache/other_runs_chunks.parquet from collect_output_lengths.py (optional).

Outputs in OUT_DIR:
  requests.jsonl.gz   one JSON object per arrival (see FIELDS below)
  prompt_tokens.npy   uint32, all UNIQUE prompts' token ids concatenated
  prompt_offsets.npy  int64, len U+1; prompt p = tokens[offsets[p]:offsets[p+1]]
  prompt_keys.json    list of U base request ids (prompt p's workload request id)
  summary.json
Each request row carries `prompt_idx` into that table (many arrivals replay
the same prompt bytes, so the table is stored once). With the swe
`replay_marker` (EXP-162 and later single-class swe runs) swe prompts are keyed
by the full task_id, since each emission carries its own "[replay NN]" line.

Tokenisation: the Llumnix gateway (pkg/gateway/processor/
request_completion_convertor.go) encodes the completions prompt string with
the HF tokenizer and addSpecialTokens=true, and forwards the ids to vLLM. The
client's prompt string already starts with the literal "<|begin_of_text|>",
so the engine receives TWO BOS tokens (128000, 128000). Reproduced here with
tokenizers.Tokenizer(tokenizer.json).encode(prompt, add_special_tokens=True).

Usage: python build_requests.py RUN_DIR OUT_DIR
"""

import bisect
import collections
import datetime as dt
import gzip
import json
import os
import pickle
import re
import sys
import time

import numpy as np
import pandas as pd
from tokenizers import Tokenizer

AMX = "/home/nxclab/llumnix_reproduce/Agent_applications/agent_motivation_experiment"
TOKENIZER = ("/NHNHOME/huggingface/hub/models--meta-llama--Meta-Llama-3.1-70B-Instruct/"
             "snapshots/1605565b47bb9346c5515c34102e054115b4f98b/tokenizer.json")
# The gateway's --tokenizer-path per model (stack.json gateway_args). The 8B and
# 70B tokenizer.json files are byte-identical (md5 3ff6b653...), so the choice
# does not change any token id; it is kept per model so a future model is not
# silently tokenised with the wrong vocabulary.
TOKENIZERS = {
    "meta-llama/Meta-Llama-3.1-70B-Instruct": TOKENIZER,
    "meta-llama/Llama-3.1-8B-Instruct": (
        "/NHNHOME/huggingface/hub/models--meta-llama--Llama-3.1-8B-Instruct/"
        "snapshots/0e9e39f249a16976918f6564b8830bc894c89659/tokenizer.json"),
}
BLOCK = 16
TIER_CLASS = {"50": "chat", "100": "deepresearch", "25": "swe"}

_DISPATCH = re.compile(
    r"^I(\d\d)(\d\d) (\d\d):(\d\d):(\d\d)\.(\d+)\s+\d+ fluidserve\.go:\d+\] \[Schedule\] dispatch request "
    r"([0-9a-f-]+) fsplacement (.*)$")
# Policy-independent Llumnix dispatch line (utils.go), present for every routed
# request whatever the policy:  dispatch request <uuid> to neutral instance <id>
# for prefill, kv_cache_usage_ratio_projected: <r>
_GENERIC = re.compile(
    r"^I(\d\d)(\d\d) (\d\d):(\d\d):(\d\d)\.(\d+)\s+\d+ utils\.go:\d+\] \[Schedule\] dispatch request "
    r"([0-9a-f-]+) to (\S+) instance (\d+) for (\S+), kv_cache_usage_ratio_projected: ([0-9.eE+-]+)")
# PolyServe's per-request line (utils.go): dispatch request <uuid> prediction k=v ... inst=<id>
_POLY = re.compile(
    r"^I(\d\d)(\d\d) (\d\d):(\d\d):(\d\d)\.(\d+)\s+\d+ utils\.go:\d+\] \[Schedule\] dispatch request "
    r"([0-9a-f-]+) prediction (.*)$")
_META = re.compile(r'instanceID=(\d+), metadata=.*?api_server_port:(\d+)')


def cls_of(task_id):
    return "chat" if task_id.startswith("sg-") else "deepresearch" if task_id.startswith("sa-") else "swe"


def base_and_replay(task_id):
    i = task_id.rfind("__r")
    return task_id[:i], int(task_id[i + 3:])


def _ts(year, mo, d, H, M, S, frac):
    return dt.datetime(year, int(mo), int(d), int(H), int(M), int(S),
                       int(frac.ljust(6, "0")[:6]), tzinfo=dt.timezone.utc).timestamp()


def parse_dispatch(path, year):
    """Returns (fluidserve_rows, generic_rows, polyserve_rows, port_of)."""
    rows, gen, poly, port_of = [], [], [], {}
    with open(path) as f:
        for line in f:
            if "utils.go" in line and "dispatch request" in line:
                g = _GENERIC.match(line)
                if g:
                    *tt, uuid, itype, inst, phase, r = g.groups()
                    gen.append({"uuid": uuid, "gen_ts": _ts(year, *tt), "gen_inst": inst,
                                "gen_phase": phase, "kv_proj_ratio": float(r)})
                    continue
                g = _POLY.match(line)
                if g:
                    *tt, uuid, rest = g.groups()
                    kv = dict(x.split("=", 1) for x in rest.split() if "=" in x)
                    poly.append({"uuid": uuid, "poly_ts": _ts(year, *tt), **{"poly_" + k: v for k, v in kv.items()}})
                    continue
                raise ValueError("unparsed utils.go dispatch line: " + line[:200])
            if "fluidserve.go" in line and "dispatch request" in line:
                m = _DISPATCH.match(line)
                if not m:
                    raise ValueError("unparsed dispatch line: " + line[:200])
                mo, d, H, M, S, frac, uuid, rest = m.groups()
                ts = dt.datetime(year, int(mo), int(d), int(H), int(M), int(S),
                                 int(frac.ljust(6, "0")[:6]), tzinfo=dt.timezone.utc).timestamp()
                kv = dict(x.split("=", 1) for x in rest.split() if "=" in x)
                rows.append({"uuid": uuid, "sched_ts": ts, **kv})
            elif "refreshInstanceMetadata] instanceID=" in line:
                m = _META.search(line)
                if m:
                    port_of.setdefault(m.group(1), set()).add(int(m.group(2)))
    return pd.DataFrame(rows), pd.DataFrame(gen), pd.DataFrame(poly), port_of


def kv_capacity_from_capmem(path):
    """min over time of scheduler_fluidserve_cap_mem_tokens per instance; at the
    start (sharing ratio clamped to 1) it equals NumTotalGpuTokens * 0.95."""
    vals = collections.defaultdict(list)
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        for line in f:
            if "cap_mem_tokens" not in line:
                continue
            d = json.loads(line)
            for k, v in d.items():
                if k.startswith("scheduler_fluidserve_cap_mem_tokens|instance=") and v is not None and v > 0:
                    vals[k.split("=", 1)[1]].append(v)
    # Valid only when the minimum is a plateau (the same value in >= 2 samples):
    # that is the ratio-clamped-to-1 state. An instance that was never sampled
    # in that state has a minimum that is just a low point of a moving value.
    out = {}
    for i, v in vals.items():
        mn = min(v)
        out[i] = {"min": mn, "samples_at_min": sum(1 for x in v if x == mn)}
    return out


def engine_ports(sm_dir):
    """Ports of the engine metric files present (8000-8003 for the 70B TP2
    fleet, 8000-8007 for the 8B TP1 fleet)."""
    return sorted(int(n[len("engine_"):-len(".jsonl")]) for n in os.listdir(sm_dir)
                  if re.fullmatch(r"engine_\d+\.jsonl", n))


def engine_counters(sm_dir):
    out = {}
    for port in engine_ports(sm_dir):
        lines = open(os.path.join(sm_dir, f"engine_{port}.jsonl")).readlines()
        first = json.loads(lines[0])
        last = next(json.loads(l) for l in reversed(lines) if json.loads(l).get("ok"))
        agg = collections.Counter()
        for k, v in last.items():
            if k in ("t", "ok"):
                continue
            name, _, lab = k.partition("|")
            if not (name.endswith("_total") or name.endswith("_count")):
                continue
            fr = [x.split("=")[1] for x in lab.split(",") if x.startswith("finished_reason=")]
            agg[name + (":" + fr[0] if fr else "")] += v - first.get(k, 0.0)
        out[port] = {"first_t": first["t"], "last_t": last["t"], **dict(agg)}
    return out


def chain_hashes(ids):
    """Hash of every full 16-token block chained with its predecessor (vLLM-style)."""
    n = len(ids) // BLOCK
    a = np.asarray(ids[: n * BLOCK], dtype=np.uint32).reshape(n, BLOCK)
    hs, h = [], 0
    for i in range(n):
        h = hash((h, a[i].tobytes()))
        hs.append(h)
    return hs


def main(run_dir, out_dir):
    t_start = time.time()
    os.makedirs(out_dir, exist_ok=True)
    cache = os.path.join(out_dir, "cache")
    cfg = json.load(open(os.path.join(run_dir, "run_config.json")))
    wc = cfg["workload_config"]
    slo = wc["slo"]
    n_procs = int(cfg["load_procs"])
    max_tokens = int(cfg["max_tokens"])
    created = dt.datetime.fromisoformat(cfg["created_at"])

    # ---------------- client side -------------------------------------------------
    m = pd.read_csv(os.path.join(run_dir, "metrics.csv"), usecols=[
        "task_id", "agent", "start_time", "end_time", "first_token_latency", "input_tokens",
        "output_tokens", "stream_chunks", "is_rejected", "rejection_reason", "success",
        "is_server_terminated", "error_msg"])
    m = m[m.agent == "request"].drop(columns="agent").reset_index(drop=True)
    m = m.rename(columns={"output_tokens": "output_tokens_tiktoken"})
    assert m.task_id.is_unique
    rid = pd.read_json(os.path.join(run_dir, "request_ids.jsonl"), lines=True)
    rid["uuid"] = rid.request_id.str.replace("cmpl-", "", n=1)
    m = m.merge(rid[["task_id", "uuid"]], on="task_id", how="left")
    m["class"] = m.task_id.map(cls_of)
    bt = m.task_id.map(base_and_replay)
    m["base_id"] = [b for b, _ in bt]
    m["replay"] = [r for _, r in bt]
    print("client rows", len(m), "with uuid", m.uuid.notna().sum(), flush=True)

    # ---------------- prompts -> token ids ---------------------------------------
    P = pickle.load(open(os.path.join(cache, "prompts.pkl"), "rb"))
    prompts, pmeta = P["prompts"], P["meta"]
    keys = sorted(prompts)
    tk = Tokenizer.from_file(TOKENIZERS.get(cfg["model"], TOKENIZER))
    t0 = time.time()
    enc = tk.encode_batch([prompts[k] for k in keys], add_special_tokens=True)
    ids = [e.ids for e in enc]
    del enc
    lens = np.array([len(x) for x in ids], dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum(lens)])
    flat = np.empty(offsets[-1], dtype=np.uint32)
    for i, x in enumerate(ids):
        flat[offsets[i]:offsets[i + 1]] = x
    np.save(os.path.join(out_dir, "prompt_tokens.npy"), flat)
    np.save(os.path.join(out_dir, "prompt_offsets.npy"), offsets)
    json.dump(keys, open(os.path.join(out_dir, "prompt_keys.json"), "w"))
    pidx = {k: i for i, k in enumerate(keys)}
    print(f"tokenised {len(keys)} unique prompts, {offsets[-1]} tokens ({time.time()-t0:.0f}s)", flush=True)
    # With the swe replay marker (build_prompts.py), each swe emission is its own
    # prompt, keyed by the full task_id; otherwise every replay of a base id is
    # the same prompt bytes.
    swe_marker = bool(pmeta.get("swe_replay_marker", False))
    m["prompt_key"] = np.where((m["class"] == "swe") & swe_marker, m.task_id, m.base_id)
    m["prompt_idx"] = m.prompt_key.map(pidx)
    assert m.prompt_idx.notna().all(), "requests without a reconstructed prompt"
    m["prompt_tokens_recon"] = lens[m.prompt_idx.values]

    # ---------------- scheduler side ---------------------------------------------
    year = created.year  # klog lines carry no year; the run did not cross a new year
    disp, gen, poly, port_of = parse_dispatch(
        os.path.join(run_dir, "server_metrics", "scheduler_dispatch.log"), year)
    assert gen.uuid.is_unique
    if len(disp):
        log_format = "fluidserve_fsplacement"
    else:
        # PolyServe (and any policy without fsplacement lines): only routed
        # requests are logged; rejections are not written to this log at all.
        log_format = "generic_utils_go" + ("+polyserve_prediction" if len(poly) else "")
        disp = gen.rename(columns={"gen_ts": "sched_ts", "gen_inst": "inst"})[["uuid", "sched_ts", "inst"]].copy()
        disp["decision"] = "route"
    for c in ("prompt", "waited", "tier", "reason"):
        if c not in disp:
            disp[c] = np.nan
    disp["prompt"] = pd.to_numeric(disp.prompt)
    disp["waited_ms"] = pd.to_numeric(disp.waited).fillna(0.0)
    disp["class_sched"] = disp.tier.map(TIER_CLASS)
    disp = disp.merge(gen[["uuid", "gen_inst", "kv_proj_ratio"]], on="uuid", how="left")
    if len(poly):
        disp = disp.merge(poly, on="uuid", how="left")
    assert disp.uuid.is_unique
    routed_inst_mismatch = int(((disp.decision == "route") & disp.gen_inst.notna() & (disp.gen_inst != disp.inst)).sum())
    print("log format", log_format, "route lines whose utils.go instance differs:", routed_inst_mismatch, flush=True)
    inst_ids = sorted(port_of)
    port_map = {i: sorted(p) for i, p in port_of.items()}
    assert all(len(p) == 1 for p in port_map.values()), port_map
    inst_port = {i: p[0] for i, p in port_map.items()}
    print("decisions", disp.decision.value_counts().to_dict(), "instances->port", inst_port, flush=True)

    # routed: join by uuid (the uuid inside cmpl-<uuid>)
    routed = disp[disp.uuid.isin(set(m.uuid.dropna()))]
    other = disp[~disp.uuid.isin(set(m.uuid.dropna()))]
    print("dispatch lines matched by uuid", len(routed), "unmatched", len(other),
          other.decision.value_counts().to_dict(), flush=True)

    j = m.merge(disp, on="uuid", how="left")
    j["sched_arrival_ts"] = j.sched_ts - j.waited_ms / 1000.0
    d = (j.sched_arrival_ts - j.start_time).dropna()
    off_med = float(d.median())
    print(f"clock offset (sched arrival - client start) on uuid-joined rows: median {off_med*1e3:.2f} ms", flush=True)

    # unmatched dispatch lines (expected: every shed) -> match to client rows with
    # no uuid, by class + exact token count, then by time (Hungarian-free: in each
    # (class, tokens) group both lists are sorted in time and paired in order, and
    # each pair's residual is checked).
    cand = m[m.uuid.isna()].copy()
    cand["exp_sched_ts"] = cand.start_time + off_med
    oth = other.copy()
    oth["sched_arrival_ts"] = oth.sched_ts - oth.waited_ms / 1000.0
    pairs, unpaired_c, unpaired_s = [], 0, 0
    gc = cand.groupby(["class", "prompt_tokens_recon"])
    gs = oth.groupby(["class_sched", "prompt"])
    gkeys = set(gc.groups) | set(gs.groups)
    for key in gkeys:
        a = gc.get_group(key).sort_values("exp_sched_ts") if key in gc.groups else cand.iloc[:0]
        b = gs.get_group(key).sort_values("sched_arrival_ts") if key in gs.groups else oth.iloc[:0]
        if len(a) == len(b):
            pairs += list(zip(a.task_id.values, b.uuid.values))
        else:
            # time-nearest greedy within the group
            used = set()
            bt_ = b.sched_arrival_ts.values
            for tid, ts in zip(a.task_id.values, a.exp_sched_ts.values):
                best, bi = None, None
                for k_ in range(len(b)):
                    if k_ in used:
                        continue
                    r_ = abs(bt_[k_] - ts)
                    if best is None or r_ < best:
                        best, bi = r_, k_
                if bi is not None:
                    used.add(bi)
                    pairs.append((tid, b.uuid.values[bi]))
                else:
                    unpaired_c += 1
            unpaired_s += len(b) - len(used)
    pm = dict(pairs)
    # ambiguity: shed lines whose (class, tokens) group has another shed line
    # within 100 ms -- their pairing could be swapped without changing either
    # the class or the token count.
    amb = 0
    for key, b in gs:
        t_ = np.sort(b.sched_arrival_ts.values)
        if len(t_) > 1:
            close = np.zeros(len(t_), bool)
            dd = np.diff(t_) < 0.1
            close[1:] |= dd
            close[:-1] |= dd
            amb += int(close.sum())
    if pm:
        m.loc[m.uuid.isna(), "uuid"] = m.loc[m.uuid.isna(), "task_id"].map(pm)
    m["uuid_source"] = np.where(m.task_id.isin(pm), "matched_class_tokens_time",
                                np.where(m.uuid.notna(), "request_ids.jsonl", "none"))
    j = m.merge(disp, on="uuid", how="left")
    j["decision"] = j.decision.where(j.decision.notna(), np.where(
        j.is_rejected.astype(str) == "True", "rejected_not_logged", "not_logged"))
    j["sched_arrival_ts"] = j.sched_ts - j.waited_ms / 1000.0
    j["clock_resid_ms"] = (j.sched_arrival_ts - j.start_time) * 1e3
    print("shed matching: pairs", len(pm), "unpaired client", unpaired_c, "unpaired sched", unpaired_s, flush=True)

    # ---------------- trace row reconstruction ----------------------------------
    trace_path = cfg["trace_file"].replace("/work/", AMX + "/", 1)
    plan = pd.read_csv(trace_path)
    assert len(plan) == cfg["trace_arrivals"]
    pool_len = {}
    order = {"chat": {r: i for i, r in enumerate(pmeta["pool_order"]["chat"])},
             "swe": {r: i for i, r in enumerate(pmeta["pool_order"]["swe"])}}
    N = {"chat": len(pmeta["pool_order"]["chat"]), "swe": len(pmeta["pool_order"]["swe"]),
         "deepresearch": int(pmeta["pool_sizes"]["deepresearch"])}
    occ = {}
    for k in range(n_procs):
        sub = plan.iloc[k::n_procs]
        for c in ("chat", "deepresearch", "swe"):
            occ[(k, c)] = sub.index[sub["class"].values == c].to_numpy()
            pool_len[(k, c)] = len(range(k, N[c], n_procs))

    def trace_row(r):
        c = r["class"]
        g = int(r.base_id[3:]) if c == "deepresearch" else order[c][r.base_id]
        k, pos = g % n_procs, g // n_procs
        draw = (r.replay - 1) * pool_len[(k, c)] + pos
        lst = occ[(k, c)]
        return (int(lst[draw]) if draw < len(lst) else -1), k
    tr = j.apply(trace_row, axis=1, result_type="expand")
    j["trace_row"], j["worker"] = tr[0], tr[1]
    assert (j.trace_row >= 0).all() and j.trace_row.is_unique and len(j) == len(plan)
    j["trace_arrival_s"] = plan.arrival_s.values[j.trace_row.values]
    j["trace_segment"] = plan.segment.values[j.trace_row.values]
    # per-worker experiment_start (each load process has its own monotonic start)
    j["lag0"] = j.start_time - j.trace_arrival_s
    w0 = j.groupby("worker").lag0.min()
    j["client_lag_ms"] = (j.lag0 - j.worker.map(w0)) * 1e3

    # ---------------- output lengths --------------------------------------------
    eng = engine_counters(os.path.join(run_dir, "server_metrics"))
    j["instance_port"] = j.inst.map(inst_port)
    # "not_logged" = the client was served (not rejected) but the scheduler's
    # dispatch log has no line for it (the log lost lines: exp170 PolyServe 8B,
    # ~40% of routed requests). Such a request still completed in this run.
    # Zero in every run whose dispatch log is complete, so this changes nothing there.
    j["completed"] = j.decision.isin(["route", "not_logged"]) & (j.success.astype(str) == "True")
    j["cut_at_run_end"] = (j.decision == "route") & (j.is_server_terminated.astype(str) == "True")
    calib = {}
    for port in sorted(eng):
        s = j[(j.instance_port == port) & (j.decision == "route")]
        calib[port] = {"routed": int(len(s)), "completed": int(s.completed.sum()),
                       "cut_at_run_end": int(s.cut_at_run_end.sum()),
                       "sum_stream_chunks": int(s.stream_chunks.fillna(0).sum()),
                       "sum_prompt_sched": int(s.prompt.sum()) if s.prompt.notna().any() else None,
                       "sum_prompt_reconstructed": int(s.prompt_tokens_recon.sum()),
                       "engine_generation_tokens": eng[port].get("vllm:generation_tokens_total"),
                       "engine_prompt_tokens": eng[port].get("vllm:prompt_tokens_total"),
                       "engine_finished_stop": eng[port].get("vllm:request_success_total:stop"),
                       "engine_finished_length": eng[port].get("vllm:request_success_total:length"),
                       "engine_finished_abort": eng[port].get("vllm:request_success_total:abort"),
                       "engine_preemptions": eng[port].get("vllm:num_preemptions_total"),
                       "engine_prefix_hits": eng[port].get("vllm:prefix_cache_hits_total"),
                       "engine_prefix_queries": eng[port].get("vllm:prefix_cache_queries_total")}
        c = calib[port]
        c["gen_minus_chunks_per_routed"] = (c["engine_generation_tokens"] - c["sum_stream_chunks"]) / max(1, c["routed"])
    # Least squares gen_e = a * chunks_e + b * routed_e over the four engines.
    A = np.array([[calib[p]["sum_stream_chunks"], calib[p]["routed"]] for p in calib], float)
    y = np.array([calib[p]["engine_generation_tokens"] for p in calib], float)
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    fit = {"a_per_chunk": float(coef[0]), "b_per_request": float(coef[1]),
           "max_abs_resid_tokens": float(np.max(np.abs(A @ coef - y)))}
    print("calibration", json.dumps(calib, indent=0), fit, flush=True)

    # other runs (same trace/model/seed/config): per task_id served stream_chunks
    oth_path = os.path.join(cache, "other_runs_chunks.parquet")
    other_med, other_n, base_med = {}, {}, {}
    if os.path.exists(oth_path):
        o = pd.read_parquet(oth_path)
        g = o.groupby("task_id").stream_chunks
        other_med, other_n = g.median().to_dict(), g.size().to_dict()
        o["base_id"] = o.task_id.map(lambda t: base_and_replay(t)[0])
        base_med = o.groupby("base_id").stream_chunks.median().to_dict()
    # same-run replays of the same prompt that completed
    same_base = j[j.completed].groupby("base_id").stream_chunks.median().to_dict()

    def out_len(r):
        if r.completed:
            return int(r.stream_chunks), "this_run_chunks"
        if r.task_id in other_med:
            return int(round(other_med[r.task_id])), "other_runs_same_task_median"
        if r.base_id in same_base:
            return int(round(same_base[r.base_id])), "this_run_same_prompt_median"
        if r.base_id in base_med:
            return int(round(base_med[r.base_id])), "other_runs_same_prompt_median"
        return None, "unknown"
    ol = j.apply(out_len, axis=1, result_type="expand")
    j["output_chunks"], j["output_source"] = ol[0], ol[1]
    # output_tokens = observed non-empty chunks + a per-request constant, capped
    # at max_tokens. The constant is the aggregate (engine generation tokens -
    # client chunks) / routed requests over all four engines (about 3; per engine
    # 2.6-3.3). INFERENCE about why: the client drops empty-text SSE deltas, and
    # vLLM withholds the first len("<|eot_id|>")-1 = 9 characters while a stop
    # string is set, so the first ~2-3 tokens arrive as empty deltas; the EOS
    # step flushes the held-back text, so it is itself a non-empty chunk.
    tot_gen = sum(calib[p]["engine_generation_tokens"] for p in calib)
    # Engine totals cover every request an engine served, logged or not, so the
    # client-side sums are taken over the same set (routed + served-but-unlogged).
    # With a complete dispatch log this equals the per-port calib sums.
    served = j[j.decision.isin(["route", "not_logged"])]
    tot_chk = int(served.stream_chunks.fillna(0).sum())
    tot_rt = int(len(served))
    add = int(round((tot_gen - tot_chk) / tot_rt))
    fit["aggregate_gen_minus_chunks_per_routed"] = (tot_gen - tot_chk) / tot_rt
    j["output_tokens"] = [None if pd.isna(x) else int(min(max_tokens, int(x) + add)) for x in j.output_chunks]
    j["output_tokens_lower_bound"] = [
        int(min(max_tokens, int(ch) + add)) if (src == "unknown" and cut and not pd.isna(ch)) else None
        for src, cut, ch in zip(j.output_source, j.cut_at_run_end, j.stream_chunks)]
    j.loc[j.output_source == "unknown", "output_source"] = np.where(
        j.loc[j.output_source == "unknown", "cut_at_run_end"], "unknown_cut_at_run_end_lower_bound_only", "unknown")
    # How deterministic is a prompt's output length across runs? (validates the
    # substitution for requests this run did not complete)
    det = {}
    if other_med:
        cc = j[j.completed & j.task_id.isin(other_med)]
        dd = cc.stream_chunks - cc.task_id.map(other_med)
        det = {"requests_compared": int(len(cc)),
               "median_other_runs_observations": float(cc.task_id.map(other_n).median()),
               "exact_equal_fraction": float((dd == 0).mean()),
               "within_5pct_fraction": float(((dd.abs() / cc.task_id.map(other_med).clip(lower=1)) <= 0.05).mean()),
               "abs_diff_p99_chunks": float(dd.abs().quantile(0.99)),
               "by_class_exact_equal": {c: float((dd[cc["class"] == c] == 0).mean()) for c in ("chat", "deepresearch", "swe")}}

    # ---------------- prefix sharing --------------------------------------------
    j = j.sort_values(["start_time", "task_id"]).reset_index(drop=True)
    t0c = float(j.start_time.min())
    j["arrival_s"] = j.start_time - t0c
    j["sched_arrival_s"] = j.sched_arrival_ts - t0c
    j["sched_decision_s"] = j.sched_ts - t0c
    hcache = {}
    seen_all, seen_inst = set(), collections.defaultdict(set)
    hit_all, hit_inst = [], []
    for pi, inst, dec in zip(j.prompt_idx.values, j.inst.values, j.decision.values):
        hs = hcache.get(pi)
        if hs is None:
            hs = hcache[pi] = chain_hashes(flat[offsets[pi]:offsets[pi + 1]])
        a = 0
        while a < len(hs) and hs[a] in seen_all:
            a += 1
        hit_all.append(a * BLOCK)
        if dec == "route":
            si = seen_inst[inst]
            b_ = 0
            while b_ < len(hs) and hs[b_] in si:
                b_ += 1
            hit_inst.append(b_ * BLOCK)
            si.update(hs)
        else:
            hit_inst.append(None)
        seen_all.update(hs)
    j["prefix_hit_any_earlier"] = hit_all
    j["prefix_hit_same_instance"] = hit_inst
    print("prefix pass done", flush=True)

    # ---------------- write rows -------------------------------------------------
    inst_index = {i: k for k, i in enumerate(sorted(inst_port, key=lambda x: inst_port[x]))}
    nan = lambda v: None if (v is None or (isinstance(v, float) and np.isnan(v))) else v
    path = os.path.join(out_dir, "requests.jsonl.gz")
    with gzip.open(path, "wt", compresslevel=6) as f:
        for r in j.itertuples(index=False):
            c = r[j.columns.get_loc("class")]
            row = {
                "request_id": r.uuid, "task_id": r.task_id, "class": c,
                "arrival_s": round(r.start_time - t0c, 6),
                "client_start_epoch": r.start_time,
                "sched_decision_s": nan(round(r.sched_decision_s, 6)) if not pd.isna(r.sched_decision_s) else None,
                "sched_arrival_s": nan(round(r.sched_arrival_s, 6)) if not pd.isna(r.sched_arrival_s) else None,
                "sched_waited_ms": nan(r.waited_ms),
                "trace_row": int(r.trace_row), "trace_arrival_s": float(r.trace_arrival_s),
                "trace_segment": r.trace_segment, "load_worker": int(r.worker),
                "decision": r.decision,
                "client_rejection_reason": r.rejection_reason if isinstance(r.rejection_reason, str) else None,
                "shed_reason": r.reason if isinstance(getattr(r, "reason", None), str) else None,
                "uuid_source": r.uuid_source,
                "instance": r.inst if isinstance(r.inst, str) else None,
                "instance_port": None if pd.isna(r.instance_port) else int(r.instance_port),
                "instance_index": inst_index.get(r.inst) if isinstance(r.inst, str) else None,
                "prompt_tokens_sched": None if pd.isna(r.prompt) else int(r.prompt),
                "prompt_tokens": int(r.prompt_tokens_recon), "prompt_idx": int(r.prompt_idx),
                "prompt_key": r.prompt_key, "replay": int(r.replay),
                "output_tokens": nan(r.output_tokens), "output_chunks": nan(r.output_chunks),
                "output_tokens_lower_bound": nan(r.output_tokens_lower_bound),
                "output_source": r.output_source,
                "completed": bool(r.completed), "cut_at_run_end": bool(r.cut_at_run_end),
                "client_output_tokens_tiktoken": nan(r.output_tokens_tiktoken),
                "ttft_slo_ms": slo[c]["ttft_ms"], "tbt_slo_ms": slo[c]["tbt_ms"],
                "out_len_hint": slo[c]["out_len"],
                "prefix_hit_any_earlier": int(r.prefix_hit_any_earlier),
                "prefix_hit_same_instance": None if r.prefix_hit_same_instance is None or pd.isna(r.prefix_hit_same_instance) else int(r.prefix_hit_same_instance),
                "client_ttft_s": nan(r.first_token_latency),
                "client_e2e_s": nan(r.end_time - r.start_time),
            }
            f.write(json.dumps(row) + "\n")
    j.to_parquet(os.path.join(cache, "joined.parquet"), index=False)

    # ---------------- KV capacity per instance -----------------------------------
    capm = kv_capacity_from_capmem(os.path.join(run_dir, "server_metrics", "scheduler.jsonl"))
    tok_of = dict(zip(j.uuid, j.prompt_tokens_recon))
    first = gen.sort_values("gen_ts").groupby("gen_inst").head(1)
    intervals = {}
    for r in first.itertuples(index=False):
        n, rr = tok_of.get(r.uuid), r.kv_proj_ratio
        if n is None or rr <= 5e-5:
            continue
        intervals[r.gen_inst] = {"port": inst_port.get(r.gen_inst), "first_prompt_tokens": int(n),
                                 "kv_cache_usage_ratio_projected": rr,
                                 "implied_total_tokens_range": [n / (rr + 5e-5), n / (rr - 5e-5)]}
    kvcap = {
        "from_cap_mem_min_over_0.95": {i: {"port": inst_port.get(i), "cap_mem_min": v["min"],
                                           "samples_at_min": v["samples_at_min"],
                                           "valid_plateau": v["samples_at_min"] >= 2,
                                           "total_tokens": v["min"] / 0.95 if v["samples_at_min"] >= 2 else None,
                                           "blocks": v["min"] / 0.95 / BLOCK if v["samples_at_min"] >= 2 else None}
                                       for i, v in capm.items()},
        "first_dispatch_ratio_check": intervals,
        "method": ("total = min over the run of scheduler_fluidserve_cap_mem_tokens (= CMS NumTotalGpuTokens x "
                   "memory safety 0.95 / sharing ratio, ratio clamped to 1 at the start; fluidserve.go capMem) / 0.95; "
                   "assumes --fluidserve-memory-safety left at its default 0.95. Independent check: the first "
                   "dispatch to each instance logs kv_cache_usage_ratio_projected (4 decimals) for a numerator "
                   "equal to that request's prompt tokens, which bounds the total."),
    }
    vals = sorted({round(v["total_tokens"], 3) for v in kvcap["from_cap_mem_min_over_0.95"].values() if v["total_tokens"]})
    kvcap["instances_without_valid_cap_mem_plateau"] = [
        v["port"] for v in kvcap["from_cap_mem_min_over_0.95"].values() if not v["valid_plateau"]]
    kvcap["num_total_gpu_tokens_per_instance"] = vals[0] if len(vals) == 1 else vals
    if not capm:
        lo = max(v["implied_total_tokens_range"][0] for v in intervals.values())
        hi = min(v["implied_total_tokens_range"][1] for v in intervals.values())
        kvcap["num_total_gpu_tokens_per_instance"] = None
        kvcap["intersected_range_from_first_dispatches"] = [lo, hi]
        kvcap["584928_within_range"] = bool(lo <= 584928 <= hi)

    # ---------------- summary ----------------------------------------------------
    eq = j.prompt_tokens_recon == j.prompt
    mism = (j.prompt_tokens_recon - j.prompt)[j.prompt.notna() & ~eq]
    by = lambda col: {str(k): int(v) for k, v in j.groupby(col).size().items()}
    res = j.clock_resid_ms
    sumry = {
        "run": os.path.basename(run_dir.rstrip("/")),
        "arrivals": int(len(j)), "trace_rows": int(len(plan)),
        "counts_by_class": by("class"),
        "counts_by_class_decision": {f"{a}|{b}": int(v) for (a, b), v in j.groupby(["class", "decision"]).size().items()},
        "shed_reasons": {f"{a}|{b}": int(v) for (a, b), v in j[j.decision == "shed"].groupby(["class", "reason"]).size().items()},
        "dispatch_log_format": log_format,
        "not_logged_by_scheduler": int(j.decision.isin(["not_logged", "rejected_not_logged"]).sum()),
        "not_logged_by_class": {f"{a}|{b}": int(v) for (a, b), v in j[j.decision.isin(["not_logged", "rejected_not_logged"])].groupby(["class", "decision"]).size().items()},
        "route_lines_with_different_utils_go_instance": routed_inst_mismatch,
        "per_instance": {str(i): {"port": inst_port[i], "index": inst_index[i],
                                   "routed": int(((j.inst == i) & (j.decision == "route")).sum()),
                                   "shed_evaluated_on": int(((j.inst == i) & (j.decision == "shed")).sum())}
                          for i in inst_port},
        "instance_port_source": "scheduler_dispatch.log [refreshInstanceMetadata] api_server_port",
        "prompt_tokens_total_all_arrivals": int(j.prompt_tokens_recon.sum()),
        "prompt_tokens_total_routed": int(j.prompt_tokens_recon[j.decision == "route"].sum()),
        "unique_prompts": int(len(keys)), "unique_prompt_tokens": int(offsets[-1]),
        "token_validation": {
            "rows_with_sched_prompt": int(j.prompt.notna().sum()),
            "exact_equal": int(eq.sum()),
            "exact_equal_fraction": float(eq.sum() / max(1, j.prompt.notna().sum())),
            "exact_by_class": {c: float((eq[j["class"] == c]).mean()) for c in ("chat", "deepresearch", "swe")},
            "mismatch_count": int(len(mism)),
            "mismatch_values": {str(k): int(v) for k, v in mism.value_counts().head(20).items()},
            "routed_exact": float(eq[j.decision == "route"].mean()),
            "per_port_sum_reconstructed_routed_equals_engine_prompt_tokens_total": {
                str(p): calib[p]["sum_prompt_reconstructed"] == calib[p]["engine_prompt_tokens"] for p in calib},
            "shed_exact_after_matching": float(eq[j.decision == "shed"].mean()),
        },
        "swe_replay_marker": swe_marker,
        "bos": "two BOS tokens (128000,128000): literal <|begin_of_text|> in the prompt string + gateway encode(addSpecialTokens=true)",
        "clock": {
            "definition": "sched_arrival = scheduler decision timestamp (klog, UTC) - waited_ms; residual = sched_arrival - client start_time",
            "routed_uuid_joined": {q: float(np.nanpercentile(res[j.uuid_source == "request_ids.jsonl"], p))
                                   for q, p in (("p1_ms", 1), ("p50_ms", 50), ("p99_ms", 99), ("max_ms", 100))},
            "routed_min_ms": float(np.nanmin(res[j.uuid_source == "request_ids.jsonl"])),
            "shed_matched": {q: float(np.nanpercentile(res[j.uuid_source == "matched_class_tokens_time"], p))
                             for q, p in (("p1_ms", 1), ("p50_ms", 50), ("p99_ms", 99), ("max_ms", 100))},
            "scheduler_queue_waited_ms_buckets": {f"{int(k)}-{int(k)+499}": int(v) for k, v in
                                                  (j.waited_ms // 500 * 500).value_counts().sort_index().items()},
            "t0_client_epoch": t0c,
        },
        "shed_matching": {"pairs": len(pm), "unpaired_client": unpaired_c, "unpaired_sched": unpaired_s,
                          "shed_lines_with_same_class_tokens_neighbour_within_100ms": amb},
        "trace_alignment": {
            "client_lag_ms_vs_trace": {q: float(np.percentile(j.client_lag_ms, p)) for q, p in
                                       (("p50", 50), ("p99", 99), ("p999", 99.9), ("max", 100))},
            "worker_start_epoch_spread_s": float(w0.max() - w0.min()),
            "worker_start_epoch": {str(k): float(v) for k, v in w0.items()},
        },
        "output_tokens": {
            "client_output_tokens_column": "metrics.csv output_tokens = tiktoken cl100k count of the response text (estimate, not Llama tokens)",
            "chunks_definition": "metrics.csv stream_chunks = number of non-empty SSE text chunks the client received",
            "engine_calibration_per_port": {str(k): v for k, v in calib.items()},
            "fit_gen_tokens_eq_a_chunks_plus_b_requests": fit,
            "added_per_request": add, "max_tokens": max_tokens,
            "source_counts": by("output_source"),
            "unknown": int(j.output_tokens.isna().sum()),
            "unknown_by_class_decision": {f"{a}|{b}": int(v) for (a, b), v in j[j.output_tokens.isna()].groupby(["class", "decision"]).size().items()},
            "cross_run_determinism_this_run_vs_other_runs_median": det,
            "other_runs_used": int(o.run.nunique()) if os.path.exists(oth_path) else 0,
            "hit_max_tokens_cap": int((j.output_tokens >= max_tokens).sum()),
        },
        "prefix_sharing_block16": {},
        "kv_capacity": kvcap,
        "slo": slo,
        "elapsed_s": round(time.time() - t_start, 1),
    }
    for c in ("all", "chat", "deepresearch", "swe"):
        s = j if c == "all" else j[j["class"] == c]
        r_ = s[s.decision == "route"]
        sumry["prefix_sharing_block16"][c] = {
            "token_weighted_any_earlier": float(s.prefix_hit_any_earlier.sum() / s.prompt_tokens_recon.sum()),
            "mean_per_request_any_earlier": float((s.prefix_hit_any_earlier / s.prompt_tokens_recon).mean()),
            "routed_token_weighted_same_instance": float(r_.prefix_hit_same_instance.astype(float).sum() / r_.prompt_tokens_recon.sum()),
        }
    sumry["prefix_sharing_block16"]["definition"] = (
        "any_earlier: leading full 16-token blocks of a request's ids equal to a prefix of any earlier "
        "arrival (client start order, rejected included), no eviction; same_instance: only earlier "
        "requests routed to the same instance, no eviction (an upper bound on an infinite prefix cache)")
    sumry["prefix_sharing_block16"]["engine_observed_hit_rate"] = {
        str(p): calib[p]["engine_prefix_hits"] / calib[p]["engine_prefix_queries"] for p in calib}
    json.dump(sumry, open(os.path.join(out_dir, "summary.json"), "w"), indent=1, default=str)
    print(json.dumps(sumry, indent=1, default=str)[:6000])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
