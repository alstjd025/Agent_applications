"""Replay a measured run's per-instance requests straight onto the engines (EXP-180).

Reads a BLIS pinned-replay input (pinned_input.py: id, inst, arrival_us at the scheduler decision,
exact prompt token ids, output length) and sends every request whose arrival falls before --minutes
to engine port 8000+inst at its recorded time (a window starting --start-min, shifted to start now), streaming, with max_tokens = output length and
ignore_eos, so each engine receives the same prompts at the same moments with the same output
lengths as in the measured run, without the gateway or the cluster scheduler. Writes, per request,
send time, first-token time and last-token time on time.monotonic_ns() (the engine step log's clock).

usage: engine_replay.py --ip IP --model NAME --pinned pinned.jsonl [--start-min 0] --minutes 15 --out replay.jsonl
"""
import argparse
import asyncio
import json
import time

import aiohttp


async def one(s, url, model, r, t0, out):
    await asyncio.sleep(max(0.0, t0 + r["arrival_us"] / 1e6 - time.monotonic()))
    body = {"model": model, "prompt": r["input"], "max_tokens": r["output_len"], "temperature": 0.0,
            "ignore_eos": True, "stream": True}
    rec = {"id": r["id"], "inst": r["inst"], "arrival_us": r["arrival_us"], "sent": time.monotonic_ns(),
           "first": None, "last": None, "chunks": 0, "error": None}
    try:
        async with s.post(f"{url}/v1/completions", json=body) as resp:
            if resp.status != 200:
                rec["error"] = f"HTTP {resp.status}"
            else:
                async for line in resp.content:
                    if line.startswith(b"data: ") and line[6:].strip() != b"[DONE]":
                        t = time.monotonic_ns()
                        rec["chunks"] += 1
                        rec["first"] = rec["first"] or t
                        rec["last"] = t
    except Exception as e:
        rec["error"] = repr(e)[:200]
    out.write(json.dumps(rec) + "\n")


async def main(a):
    reqs = []
    with open(a.pinned) as f:
        for line in f:
            r = json.loads(line)
            lo = a.start_min * 60e6
            if a.inst is not None and r["inst"] != a.inst:
                continue
            if lo <= r["arrival_us"] < lo + a.minutes * 60e6:
                r["arrival_us"] -= int(lo)
                reqs.append(r)
    print(f"{len(reqs)} requests in the first {a.minutes} min", flush=True)
    conn = aiohttp.TCPConnector(limit=0)
    async with aiohttp.ClientSession(connector=conn, timeout=aiohttp.ClientTimeout(total=None)) as s:
        with open(a.out, "w") as out:
            t0 = a.t0_ns / 1e9 if a.t0_ns else time.monotonic() + 2.0
            out.write(json.dumps({"t0_monotonic_ns": int(t0 * 1e9), "start_min": a.start_min}) + "\n")
            await asyncio.gather(*(one(s, f"http://{a.ip}:{8000 + r['inst']}", a.model, r, t0, out) for r in reqs))
    print("done", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ip", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--pinned", required=True)
    ap.add_argument("--start-min", type=float, default=0)
    ap.add_argument("--inst", type=int, default=None, help="only this instance's requests (one process per engine)")
    ap.add_argument("--t0-ns", type=int, default=None, help="shared start (time.monotonic_ns) so per-engine processes stay aligned")
    ap.add_argument("--minutes", type=float, default=15)
    ap.add_argument("--out", required=True)
    asyncio.run(main(ap.parse_args()))
