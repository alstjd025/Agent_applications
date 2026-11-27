"""Controlled batch-shape load for calibrating the BLIS step-time model (EXP-180).

Sends requests straight to one vLLM engine port (no gateway, no cluster scheduler) with prompts
given as token ids, so the batch the engine runs is set by the cell, not by a workload. Prompts
are random token ids drawn per request, so no two requests share a cached prefix unless a cell
asks for it. Every cell's start, the moment all its requests had produced a first token, and its
end are written with time.monotonic_ns(), the clock the engine's step log uses (same host).

Cell kinds (one JSON object per line in the plan file):
  decode   {"kind":"decode","n":N,"ctx":L,"window_s":20}
           N concurrent streams with L-token prompts; once every stream has its first token the
           engine runs pure-decode steps; after window_s the streams are closed (vLLM aborts them).
  prefill  {"kind":"prefill","p":P,"hit":H,"reps":3}
           one request at a time: a warm-up request puts an H-token prefix in the prefix cache,
           then a request with that prefix plus P new tokens and max_tokens 2.
  mixed    {"kind":"mixed","n":N,"ctx":L,"p":P,"interval_s":T,"window_s":30}
           a decode background as above plus a P-token prefill request every T seconds.
  shared   {"kind":"shared","n":N,"prefix":S,"uniq":U,"window_s":20}
           a warm-up request puts an S-token prefix in the prefix cache; then N streams whose prompts
           are that prefix plus U tokens of their own. The batch reads N x (S + U) logical context
           tokens from about S + N x U physical ones (EXP-180 third round).
  hetero   {"kind":"hetero","n":N,"ctx_lo":A,"ctx_hi":B,"window_s":20}
           N streams with prompt lengths drawn uniformly from [A, B], no shared prefix.
  chain    {"kind":"chain","turns":K,"first":F,"step":S,"out":O}
           one session: turn i sends the previous turn's prompt plus S new tokens (prefix reuse as in
           an agentic transcript), O output tokens per turn.
Between cells the script waits until the engine reports no running or waiting request.

usage: profile_sweep.py --url http://IP:PORT --model NAME --plan plan.jsonl --out cells.jsonl [--seed 0]
"""
import argparse
import asyncio
import json
import random
import time

import aiohttp

VOCAB_LO, VOCAB_HI = 1000, 120000   # ordinary text tokens of the Llama-3 vocabulary, no special ids


def now():
    return time.monotonic_ns()


class Engine:
    def __init__(self, url, model, session):
        self.url, self.model, self.s = url, model, session

    def body(self, ids, max_tokens, stream):
        return {"model": self.model, "prompt": ids, "max_tokens": max_tokens, "temperature": 0.0,
                "ignore_eos": True, "stream": stream}

    async def complete(self, ids, max_tokens):
        async with self.s.post(f"{self.url}/v1/completions", json=self.body(ids, max_tokens, False)) as r:
            j = await r.json()
            if r.status != 200:
                raise RuntimeError(f"HTTP {r.status}: {str(j)[:200]}")
            return j

    async def stream_until_cancelled(self, ids, max_tokens, first_evt, state):
        """Open a stream, set first_evt on the first token, read until cancelled or finished."""
        try:
            async with self.s.post(f"{self.url}/v1/completions", json=self.body(ids, max_tokens, True)) as r:
                if r.status != 200:
                    state["errors"] += 1
                    first_evt.set()
                    return
                async for line in r.content:
                    if line.startswith(b"data: ") and line[6:].strip() != b"[DONE]":
                        state["tokens"] += 1
                        if not first_evt.is_set():
                            first_evt.set()
        except asyncio.CancelledError:
            raise
        except Exception:
            state["errors"] += 1
            first_evt.set()

    async def itl_counter(self):
        """(sum, count) of vllm:inter_token_latency_seconds, the engine's own token-gap histogram."""
        async with self.s.get(f"{self.url}/metrics") as r:
            txt = await r.text()
        sm = cnt = None
        for ln in txt.splitlines():
            if ln.startswith("vllm:inter_token_latency_seconds_sum"):
                sm = float(ln.rsplit(" ", 1)[1])
            elif ln.startswith("vllm:inter_token_latency_seconds_count"):
                cnt = float(ln.rsplit(" ", 1)[1])
        return sm, cnt

    async def idle(self, timeout=600):
        t0 = time.time()
        while time.time() - t0 < timeout:
            async with self.s.get(f"{self.url}/metrics") as r:
                txt = await r.text()
            run = wait = None
            for ln in txt.splitlines():
                if ln.startswith("vllm:num_requests_running"):
                    run = float(ln.rsplit(" ", 1)[1])
                elif ln.startswith("vllm:num_requests_waiting"):
                    wait = float(ln.rsplit(" ", 1)[1])
            if run == 0 and wait == 0:
                return True
            await asyncio.sleep(0.5)
        return False


def prompt(rng, n):
    return [rng.randrange(VOCAB_LO, VOCAB_HI) for _ in range(n)]


async def decode_background(eng, rng, n, ctx, first_timeout=600, prompts=None):
    st = {"tokens": 0, "errors": 0}
    evts = [asyncio.Event() for _ in range(n)]
    if prompts is None:
        prompts = [prompt(rng, ctx) for _ in range(n)]
    tasks = [asyncio.create_task(eng.stream_until_cancelled(p, 6000, e, st)) for p, e in zip(prompts, evts)]
    t_all = None
    try:
        await asyncio.wait_for(asyncio.gather(*(e.wait() for e in evts)), first_timeout)
        t_all = now()
    except asyncio.TimeoutError:
        pass
    return tasks, st, t_all


async def stop(tasks):
    for t in tasks:
        t.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


async def run_cell(eng, cell, rng):
    row = dict(cell, t_start=now())
    k = cell["kind"]
    if k == "decode":
        tasks, st, t_all = await decode_background(eng, rng, cell["n"], cell["ctx"])
        row["t_all_first"] = t_all
        a = await eng.itl_counter()
        await asyncio.sleep(cell.get("window_s", 20))
        row["t_window_end"] = now()
        b = await eng.itl_counter()
        if None not in a + b and b[1] > a[1]:
            row["engine_itl_ms"] = (b[0] - a[0]) / (b[1] - a[1]) * 1e3
        await stop(tasks)
        row.update(stream_tokens=st["tokens"], errors=st["errors"])
    elif k in ("shared", "hetero"):
        if k == "shared":
            pre = prompt(rng, cell["prefix"])
            await eng.complete(pre, 1)
            await eng.idle()
            prompts = [pre + prompt(rng, cell["uniq"]) for _ in range(cell["n"])]
        else:
            prompts = [prompt(rng, rng.randint(cell["ctx_lo"], cell["ctx_hi"])) for _ in range(cell["n"])]
        tasks, st, t_all = await decode_background(eng, rng, cell["n"], 0, prompts=prompts)
        row["t_all_first"] = t_all
        a = await eng.itl_counter()
        await asyncio.sleep(cell.get("window_s", 20))
        row["t_window_end"] = now()
        b = await eng.itl_counter()
        if None not in a + b and b[1] > a[1]:
            row["engine_itl_ms"] = (b[0] - a[0]) / (b[1] - a[1]) * 1e3
        await stop(tasks)
        row.update(stream_tokens=st["tokens"], errors=st["errors"])
    elif k == "prefill":
        reps = []
        for _ in range(cell.get("reps", 3)):
            pre = prompt(rng, cell["hit"]) if cell["hit"] else []
            if pre:
                await eng.complete(pre, 1)
                await eng.idle()
            ids = pre + prompt(rng, cell["p"])
            t0 = now()
            j = await eng.complete(ids, 2)
            reps.append({"t0": t0, "t1": now(), "prompt_tokens": j.get("usage", {}).get("prompt_tokens")})
            await eng.idle()
        row["reps"] = reps
    elif k == "mixed":
        tasks, st, t_all = await decode_background(eng, rng, cell["n"], cell["ctx"])
        row["t_all_first"] = t_all
        sent = []
        t_end = time.time() + cell.get("window_s", 30)
        side = []
        while time.time() < t_end:
            side.append(asyncio.create_task(eng.complete(prompt(rng, cell["p"]), 8)))
            sent.append(now())
            await asyncio.sleep(cell["interval_s"])
        row["t_window_end"] = now()
        await asyncio.gather(*side, return_exceptions=True)
        await stop(tasks)
        row.update(prefill_sent=sent, stream_tokens=st["tokens"], errors=st["errors"])
    elif k == "chain":
        ids = prompt(rng, cell["first"])
        turns = []
        for _ in range(cell["turns"]):
            t0 = now()
            j = await eng.complete(ids, cell["out"])
            turns.append({"t0": t0, "t1": now(), "prompt_tokens": j.get("usage", {}).get("prompt_tokens")})
            ids = ids + prompt(rng, cell["out"]) + prompt(rng, cell["step"])
        row["turns"] = turns
    row["idle"] = await eng.idle()
    row["t_end"] = now()
    return row


async def main(a):
    rng = random.Random(a.seed)
    cells = [json.loads(x) for x in open(a.plan) if x.strip()]
    conn = aiohttp.TCPConnector(limit=0, force_close=False)
    async with aiohttp.ClientSession(connector=conn, timeout=aiohttp.ClientTimeout(total=None)) as s:
        eng = Engine(a.url, a.model, s)
        await eng.idle()
        with open(a.out, "a") as out:
            for i, c in enumerate(cells):
                row = await run_cell(eng, c, rng)
                row["i"] = i
                out.write(json.dumps(row) + "\n")
                out.flush()
                print(f"[{time.strftime('%H:%M:%S')}] {a.url} cell {i + 1}/{len(cells)} {c} "
                      f"{(row['t_end'] - row['t_start']) / 1e9:.1f}s errors={row.get('errors', 0)}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    asyncio.run(main(ap.parse_args()))
