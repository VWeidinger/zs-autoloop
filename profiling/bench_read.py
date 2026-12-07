"""CPU-only: replicate read_workload_runs' file loading (ProcessPoolExecutor(10) + orjson), measure
time in the pool, and time spent in cyclic GC in the main process; optionally with GC disabled.
usage: bench_read.py <mode: gc|nogc> <files...>"""
import concurrent.futures
import gc
import sys
import time

sys.path.insert(0, "/mnt/labstore/vweidinger/profile_zs/code/src")
from ldb_models.training.dataset.dataset_creation import read_fn  # noqa: E402

mode, files = sys.argv[1], sys.argv[2:]
gct = {0: 0.0, 1: 0.0, 2: 0.0}
gcn = {0: 0, 1: 0, 2: 0}
_t = [0.0]


def cb(ph, info):
    if ph == "start":
        _t[0] = time.perf_counter()
    else:
        gct[info["generation"]] += time.perf_counter() - _t[0]
        gcn[info["generation"]] += 1


gc.callbacks.append(cb)
if mode == "nogc":
    gc.disable()
t = time.perf_counter()
with concurrent.futures.ProcessPoolExecutor(max_workers=10) as ex:
    runs = list(ex.map(read_fn, files))
t_pool = time.perf_counter() - t
n = sum(len(r["parsed_plans"]) for r in runs)
# the same python-level loop read_workload_runs runs afterwards (filter + annotate)
t = time.perf_counter()
kept = []
for fi, r in enumerate(runs):
    per = []
    for i, p in enumerate(r["parsed_plans"]):
        if p["timeout"] or p["invalid_hint"] or p["zero_card"]:
            continue
        p["run_file_id"] = fi
        p["run_file_pos"] = i
        per.append(p)
    kept.extend(per[:10000])
t_loop = time.perf_counter() - t
t = time.perf_counter()
pos = [[p["run_file_id"], p["run_file_pos"]] for p in kept]  # what record_split does
t_split = time.perf_counter() - t
print(f"mode={mode} files={len(files)} plans={n} kept={len(kept)} pool+unpickle={t_pool:.1f}s "
      f"filter_loop={t_loop:.1f}s record_split_like={t_split:.1f}s "
      f"gc_seconds={ {k: round(v, 1) for k, v in gct.items()} } gc_count={gcn}", flush=True)
