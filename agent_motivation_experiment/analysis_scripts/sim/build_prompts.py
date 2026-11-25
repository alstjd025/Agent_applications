"""Stage A of the simulator replay: rebuild every request's prompt string.

Re-runs the workload's own task-generation code (read-only import, nothing is
sent anywhere) and renders each request's messages exactly as the completions
client did (`render_llama3_prompt` in workloads/swe_bench_coding/agent.py,
extracted by AST so the bytes come from that file, not from a copy).

Output: a pickle {base_request_id: prompt_string} for every base request id
that appears in the run's metrics.csv (task_id minus the trailing `__rNN`
replay suffix). The replay suffix does not change the prompt: no class in this
run uses the swe `replay_marker` (run_config has no `replay_marker`, default
False), and chat/deepresearch replays are literal.

Usage:
  HF_HUB_OFFLINE=1 HF_HOME=/NHNHOME/huggingface \
  python build_prompts.py RUN_DIR OUT_PKL
"""

import ast
import csv
import importlib.util
import json
import os
import pickle
import sys
import time
from types import SimpleNamespace

AMX = "/home/nxclab/llumnix_reproduce/Agent_applications/agent_motivation_experiment"
WL = os.path.join(AMX, "workloads")


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_render_fn():
    """Pull render_llama3_prompt and _LLAMA3_ROLE_MAP out of agent.py by AST.

    agent.py itself imports langchain/tiktoken/langgraph, which this
    environment does not have; the two definitions we need are pure Python.
    """
    src = open(os.path.join(WL, "swe_bench_coding", "agent.py"), encoding="utf-8").read()
    tree = ast.parse(src)
    keep = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "render_llama3_prompt":
            keep.append(node)
        elif isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "_LLAMA3_ROLE_MAP" for t in node.targets
        ):
            keep.append(node)
    assert len(keep) == 2, "agent.py layout changed"
    ns = {}
    exec(compile(ast.Module(body=keep, type_ignores=[]), "agent.py(extract)", "exec"), ns)
    return ns["render_llama3_prompt"]


# _deserialize_messages in all three delegates: system->SystemMessage,
# user->HumanMessage, assistant->AIMessage, anything else -> HumanMessage.
# langchain's .type for those classes is system / human / ai.
_TYPE_OF_ROLE = {"system": "system", "user": "human", "assistant": "ai"}


def to_msgs(serialized):
    return [SimpleNamespace(type=_TYPE_OF_ROLE.get(m.get("role", "user"), "human"),
                            content=m.get("content", "")) for m in serialized]


def base_id(task_id):
    i = task_id.rfind("__r")
    return task_id[:i] if i >= 0 else task_id


def main(run_dir, out_pkl):
    cfg = json.load(open(os.path.join(run_dir, "run_config.json")))
    wc = cfg["workload_config"]
    seed = int(cfg["seed"])
    render = load_render_fn()

    need = {"chat": set(), "deepresearch": set(), "swe": set()}
    with open(os.path.join(run_dir, "metrics.csv"), newline="") as f:
        for row in csv.DictReader(f):
            if row["agent"] != "request":
                continue
            t = row["task_id"]
            cls = "chat" if t.startswith("sg-") else "deepresearch" if t.startswith("sa-") else "swe"
            need[cls].add(base_id(t))
    print({k: len(v) for k, v in need.items()}, flush=True)

    out = {}

    # ---- chat: sharegpt_request_level_poisson.load_dataset -------------------
    t0 = time.time()
    sg = _load_module("sg_sharegpt", os.path.join(WL, "sharegpt_request_level_poisson", "sharegpt.py"))
    sub = dict(wc.get("chat_config") or {})
    raw = sg.download_sharegpt(sub.get("hf_repo", sg.DEFAULT_HF_REPO),
                               sub.get("hf_data_file", sg.DEFAULT_HF_DATA_FILE),
                               revision=sub.get("hf_revision", sg.DEFAULT_HF_REVISION))
    mht = sub.get("max_human_turns")
    records = sg.flatten_sharegpt(raw, int(sub.get("num_conversations", sg.DEFAULT_NUM_CONVERSATIONS)),
                                  int(sub.get("min_human_turns", sg.DEFAULT_MIN_HUMAN_TURNS)),
                                  int(mht) if mht else None,
                                  int(sub.get("sample_seed", seed)))
    del raw
    print(f"chat: {len(records)} flattened records ({time.time()-t0:.0f}s)", flush=True)
    order = {}
    for i, r in enumerate(records):
        order[r["request_id"]] = i
        if r["request_id"] in need["chat"]:
            out[r["request_id"]] = render(to_msgs(r["messages"]))
    chat_n = len(records)
    chat_order = [r["request_id"] for r in records]
    del records

    # ---- deepresearch: searcharena_request_level_poisson.load_dataset ---------
    t0 = time.time()
    sa = _load_module("sa_searcharena", os.path.join(WL, "searcharena_request_level_poisson", "searcharena.py"))
    sub = dict(wc.get("deepresearch_config") or {})
    pq = sa.download_search_arena(sub.get("hf_repo", sa.DEFAULT_HF_REPO),
                                  sub.get("hf_data_file", sa.DEFAULT_HF_DATA_FILE),
                                  revision=sub.get("hf_revision", sa.DEFAULT_HF_REVISION))
    questions, notes = sa.build_pools(
        pq, language=sub.get("language", sa.DEFAULT_LANGUAGE),
        note_min_chars=int(sub.get("note_min_chars", sa.DEFAULT_NOTE_MIN_CHARS)),
        note_max_chars=int(sub.get("note_max_chars", sa.DEFAULT_NOTE_MAX_CHARS)),
        question_max_chars=int(sub.get("question_max_chars", sa.DEFAULT_QUESTION_MAX_CHARS)))
    num_req = int(sub.get("num_requests", sa.DEFAULT_NUM_REQUESTS))
    # Spec i depends only on i (its own Random(seed*1_000_003+i)), so building
    # 0..max_needed is byte-identical to the run's 0..num_requests-1 prefix.
    max_idx = max(int(r[3:]) for r in need["deepresearch"]) if need["deepresearch"] else -1
    assert max_idx < num_req
    specs = sa.sample_request_specs(questions, notes, max_idx + 1,
                                    int(sub.get("k_min", sa.DEFAULT_K_MIN)),
                                    int(sub.get("k_max", sa.DEFAULT_K_MAX)),
                                    int(sub.get("sample_seed", seed)))
    print(f"deepresearch: {len(questions)} q / {len(notes)} notes, {len(specs)} specs "
          f"(run had {num_req}) ({time.time()-t0:.0f}s)", flush=True)
    for s in specs:
        if s["request_id"] in need["deepresearch"]:
            out[s["request_id"]] = render(to_msgs(sa.assemble_messages(s, questions, notes)))
    del specs, questions, notes

    # ---- swe: codingagent_request_level_poisson.load_transcript ---------------
    sub = dict(wc.get("swe_config") or {})
    path = sub["transcript_file"].replace("/work/", AMX + "/", 1)
    swe_n = 0
    swe_order = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("messages") and rec.get("request_id"):
                swe_n += 1
                swe_order.append(rec["request_id"])
                if rec["request_id"] in need["swe"]:
                    out[rec["request_id"]] = render(to_msgs(rec["messages"]))
    print(f"swe: {swe_n} transcript records", flush=True)

    missing = {c: sorted(need[c] - set(out))[:5] for c in need}
    nmiss = {c: len(need[c] - set(out)) for c in need}
    print("missing:", nmiss, missing, flush=True)
    meta = {"pool_sizes": {"chat": chat_n, "deepresearch": num_req, "swe": swe_n},
            "missing": nmiss,
            "pool_order": {"chat": chat_order, "swe": swe_order}}
    with open(out_pkl, "wb") as f:
        pickle.dump({"prompts": out, "meta": meta}, f, protocol=5)
    print("wrote", out_pkl, len(out), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
