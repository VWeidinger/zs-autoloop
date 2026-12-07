"""Bitwise comparison of two profiling runs: per-epoch stats (model csv) and final test predictions.
usage: compare_runs.py <run_a> <run_b>"""
import csv
import glob
import os
import sys

csv.field_size_limit(sys.maxsize)

a, b = sys.argv[1], sys.argv[2]


def epoch_csv(run):
    f = glob.glob(f"{run}/models/*.csv")
    return list(csv.DictReader(open(f[0]))) if f else []


ea, eb = epoch_csv(a), epoch_csv(b)
keys = ["mean_train_loss", "mean_rmse", "epoch_val_loss", "epoch_val_median_q_error_50", "epoch_val_median_q_error_95"]
print(f"epoch stats: {len(ea)} vs {len(eb)} epochs")
for i, (ra, rb) in enumerate(zip(ea, eb)):
    for k in keys:
        same = ra.get(k) == rb.get(k)
        print(f"  epoch {i} {k:32s} {'IDENTICAL' if same else 'DIFF'}  {ra.get(k)}  {rb.get(k)}")

print("final test predictions (evaluation/*_test_pred.csv):")
n_files = n_diff = 0
for fa in sorted(glob.glob(f"{a}/evaluation/*_test_pred.csv")):
    fb = os.path.join(b, "evaluation", os.path.basename(fa))
    if not os.path.exists(fb):
        print(f"  missing in b: {os.path.basename(fa)}")
        continue
    ra, rb = list(csv.DictReader(open(fa))), list(csv.DictReader(open(fb)))
    diff = sum(1 for x, y in zip(ra, rb) if x["prediction"] != y["prediction"]) + abs(len(ra) - len(rb))
    n_files += 1
    n_diff += diff > 0
    print(f"  {os.path.basename(fa):55s} rows {len(ra):6d}  differing predictions {diff}")
print(f"summary: {n_files - n_diff}/{n_files} prediction files bitwise identical")
