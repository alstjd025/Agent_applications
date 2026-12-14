# Per-request (it, ot, ct) of selected Chutes chute_ids, read remotely column by column.
# Each row group is retried on its own; finished row groups are checkpointed so a rerun resumes.
import os, sys, time, numpy as np, pandas as pd, pyarrow as pa, pyarrow.parquet as pq, pyarrow.compute as pc, fsspec
from concurrent.futures import ThreadPoolExecutor
URL = "https://harvardsys-datasets.s3.us-east-1.amazonaws.com/2026_chutes_anonymized/chutes_trace.parquet"
OUT = sys.argv[1]; IDS = pa.array(sys.argv[2:])
CK = OUT + ".parts"; os.makedirs(CK, exist_ok=True)
def pf():
    return pq.ParquetFile(fsspec.open(URL, block_size=2**20).open())
n = pf().metadata.num_row_groups
def one(f, g):
    t = f.read_row_group(g, columns=["chute_id"])
    mask = pc.is_in(t.column("chute_id"), value_set=IDS)
    if not pc.any(mask).as_py():
        return pd.DataFrame(columns=["chute_id", "it", "ot", "ct"])
    return f.read_row_group(g, columns=["chute_id", "it", "ot", "ct"]).filter(mask).to_pandas()
def work(rgs):
    f = pf()
    for g in rgs:
        p = f"{CK}/{g:05d}.parquet"
        if os.path.exists(p): continue
        for k in range(8):
            try:
                one(f, g).to_parquet(p + ".tmp"); os.replace(p + ".tmp", p); break
            except Exception as e:
                time.sleep(2 ** k); f = pf()
        else:
            print("GAVE UP row group", g, flush=True)
with ThreadPoolExecutor(16) as ex:
    list(ex.map(work, [list(range(i, n, 16)) for i in range(16)]))
done = sorted(x for x in os.listdir(CK) if x.endswith(".parquet"))
print("row groups done", len(done), "of", n, flush=True)
if len(done) == n:
    d = pd.concat([pd.read_parquet(f"{CK}/{x}") for x in done])
    d.to_parquet(OUT); print(len(d), d.groupby("chute_id").size().to_dict())
