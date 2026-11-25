"""Stream tbt_events.jsonl (5 GB) and keep per-request chunk summaries.

Never loads the file whole: each line's head (before "chunk_events") is
JSON-parsed, and the first/last chunk offsets are found by string search.

Output CSV columns: task_id, start_time, chunk_count, first_chunk_ms,
last_chunk_ms, sum_delta_chars, output_tokens_tiktoken.

Usage: python scan_tbt.py RUN_DIR OUT_CSV
"""

import csv
import json
import re
import sys

_OFF = re.compile(rb'"arrival_offset_ms": ([0-9.eE+-]+|null)')
_CH = re.compile(rb'"delta_chars": ([0-9]+)')


def main(run_dir, out_csv):
    n = 0
    with open(f"{run_dir}/tbt_events.jsonl", "rb") as f, open(out_csv, "w", newline="") as g:
        w = csv.writer(g)
        w.writerow(["task_id", "start_time", "chunk_count", "first_chunk_ms",
                    "last_chunk_ms", "sum_delta_chars", "output_tokens_tiktoken"])
        for line in f:
            k = line.find(b', "chunk_events": ')
            head = json.loads(line[:k] + b"}") if k >= 0 else json.loads(line)
            body = line[k:] if k >= 0 else b""
            offs = _OFF.findall(body)
            first = offs[0].decode() if offs else ""
            last = offs[-1].decode() if offs else ""
            chars = sum(int(x) for x in _CH.findall(body))
            w.writerow([head["task_id"], head["start_time"], head.get("chunk_count"),
                        first, last, chars, head.get("output_tokens")])
            n += 1
            if n % 10000 == 0:
                print(n, flush=True)
    print("rows", n)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
