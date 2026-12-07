"""Compare all scalar per-step values in the offline wandb files of two runs (what the loop's gates read).
usage: compare_wandb.py <run_a> <run_b>"""
import glob
import json
import sys

from wandb.proto import wandb_internal_pb2
from wandb.sdk.internal.datastore import DataStore


def history(run):
    rows = {}
    ds = DataStore()
    ds.open_for_scan(glob.glob(f"{run}/wandb/offline-run-*/run-*.wandb")[0])
    while (data := ds.scan_data()) is not None:
        rec = wandb_internal_pb2.Record()
        rec.ParseFromString(data)
        if rec.WhichOneof("record_type") != "history":
            continue
        items = {(i.key or "/".join(i.nested_key)): json.loads(i.value_json) for i in rec.history.item}
        rows.setdefault(rec.history.step.num, {}).update(items)
    return rows


a, b = history(sys.argv[1]), history(sys.argv[2])
skip = ("_timestamp", "_runtime", "_wandb")
same, diff, only = 0, [], {"a": set(), "b": set()}
for step in sorted(set(a) | set(b)):
    ra, rb = a.get(step, {}), b.get(step, {})
    for k in sorted(set(ra) | set(rb)):
        if k.startswith(skip) or k.endswith("_time"):
            continue
        if k not in ra or k not in rb:
            only["b" if k not in ra else "a"].add(k)
        elif isinstance(ra[k], (dict, str, list)):  # images, tables, artifact paths
            continue
        elif ra[k] == rb[k] or str(ra[k]) == str(rb[k]):
            same += 1
        else:
            diff.append((step, k, ra[k], rb[k]))
print(f"steps {sorted(a)} vs {sorted(b)}: {same} scalar values identical, {len(diff)} different")
for d in diff[:30]:
    print("  DIFF", *d)
print("only in a:", sorted(only["a"])[:20], "\nonly in b:", sorted(only["b"])[:20])
