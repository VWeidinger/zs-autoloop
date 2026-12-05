"""CPU-only start-up micro-benchmark (no GPU): what does reading the workload files cost, and what would
a cache of the already-filtered plans cost to read?  usage: bench_startup.py <out.json> <files...>"""
import json
import os
import pickle
import sys
import time

import orjson

out, files = sys.argv[1], sys.argv[2:]
res = []
for f in files:
    r = dict(file=f, bytes=os.path.getsize(f))
    t = time.perf_counter()
    raw = open(f, "rb").read()
    r["read_s"] = time.perf_counter() - t
    t = time.perf_counter()
    run = orjson.loads(raw)
    r["orjson_s"] = time.perf_counter() - t
    del raw
    t = time.perf_counter()
    blob = pickle.dumps(run, protocol=pickle.HIGHEST_PROTOCOL)
    r["pickle_dumps_s"] = time.perf_counter() - t
    r["pickle_bytes"] = len(blob)
    t = time.perf_counter()
    pickle.loads(blob)
    r["pickle_loads_s"] = time.perf_counter() - t  # what the main process pays per file (ProcessPool IPC)
    plans = run["parsed_plans"]
    r["n_plans"] = len(plans)
    keep = [p for p in plans if not p["timeout"] and not p["invalid_hint"] and not p["zero_card"]][:10000]
    small = dict(parsed_plans=keep, database_stats=run["database_stats"])
    blob2 = pickle.dumps(small, protocol=pickle.HIGHEST_PROTOCOL)
    t = time.perf_counter()
    pickle.loads(blob2)
    r["cache_10k_loads_s"] = time.perf_counter() - t
    r["cache_10k_bytes"] = len(blob2)
    res.append(r)
    print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
    del run, plans, keep, small, blob, blob2
json.dump(res, open(out, "w"), indent=1)
