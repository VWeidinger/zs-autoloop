# e013-outcol-prune

## Step 1 - where selection fails (subplex step 1)

AP loses 138.06 s on Index Scan vs Seq Scan with 0% decisive-node cardinality errors over 10x.
PO-index loses 47.40 s on Merge Join vs Hash Join with only 4.7% such errors. These are model biases
rather than failures inherited from PostgreSQL cardinalities.

## Step 2 - what the model does there (subplex step 2 = step4 code)

The reference AP curve is flat near 756 ms over 86--24,644 ms and underpredicts long scans 4.2x.
The PO-index curve puts 25.0% of predictions at the same 741-ms mass. Both slices receive propagated
output-column representations that can dominate the weak physical signal.

## Step 3 - why: which input or training cause (subplex step 3)

Multiplying output-column n_distinct by 10 moves 34.8% of reference predictions despite a true
effect near zero; it moves 55.2% of Index Scans and 47.8% of Merge Joins
(`invariance_monotonicity.csv`). E010 worsens the overall violation to 48.3%, so this cause is
independent of its useful subtree supervision.

## Change

Enable the existing `apply_outcol_pruning` flag on otherwise unchanged plain Zero-Shot. It removes
unrealistic projected columns before graph construction, reducing the spurious output-statistics
path while retaining filter-column statistics. The default remains off.

## Predicted framework change

| step | quantity (file) | now | predicted | refuted if |
|---|---|---:|---:|---:|
| 1 | AP Index-vs-Seq / PO-idx Merge-vs-Hash lost s | 138.06 / 47.40 | <110 / <40 | >150 / >55 |
| 2 | AP long-scan bias / PO-idx 741-ms mass (`curve.txt`) | 4.2x / 25.0% | <3.3x / <18% | >4.5x / >30% |
| 3 | output n_distinct x10 violations, all / Index Scan | 34.8% / 55.2% | <25% / <40% | >40% / >60% |
| - | score / IMDB q50 guard | 1.808 / 1.251 | <1.75 / <1.751 | >1.90 / >1.751 |

## Smoke test

One CPU epoch with `apply_outcol_pruning` on 8/2 non-IMDB Seznam train/validation plans completed
training, checkpointing, and 10-plan prediction (exit 0).
