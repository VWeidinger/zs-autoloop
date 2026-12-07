# e016-skip-aggregate

## Step 1 - where selection fails (subplex step 1)

AP loses 138.06 s on Index Scan vs Seq Scan with no decisive-node cardinality errors over 10x.
JOB-complex loses 224.94 s on loop-vs-Hash nodes. Both contain aggregate-less scan subplans even
though every reference training root is a Simple Aggregate.

## Step 2 - what the model does there (subplex step 2 = step4 code)

The reference AP curve plateaus near 756 ms over 86--24,644 ms and has 71.1% of predictions at the
741-ms mass. JOB-complex Index Scans plateau near 776 ms over 0.024--34,368 ms. Wrapping the same
scan in an aggregate changes the estimate by +0.676 dex, exposing root-token dependence.

## Step 3 - why: which input or training cause (subplex step 3)

Scan roots have table-size elasticity 0.0002 versus 0.587 true because only aggregate roots are
labelled. The verified step-6 report shows the no-aggregate model tracks scan table size at
0.42--0.47 versus 0.52--0.59 true. Removing the top aggregate should create the missing labelled
scan/join roots without adding test data.

## Change

Enable the existing `skip_top_aggregation` flag on otherwise unchanged Zero-Shot. This is an
architecture/training-view intervention on the diagnosed root-support cause; the default stays off.

## Predicted framework change

| step | quantity (file) | now | predicted | refuted if |
|---|---|---:|---:|---:|
| 1 | AP Index-vs-Seq / JOB-cx loop-vs-Hash lost s | 138.06 / 224.94 | <100 / <210 | >145 / >260 |
| 2 | AP 741-ms mass / JOB-cx Index-Scan plateau | 71.1% / 0.024--34,368 ms | <20% / endpoint <1,000 ms | >50% / endpoint >10,000 ms |
| 3 | Seq-Scan table-size elasticity | 0.0002 (truth 0.587) | 0.35--0.75 | <0.15 or >1.0 |
| - | score / IMDB q50 guard | 1.808 / 1.251 | <1.75 / <1.751 | >1.90 / >1.751 |

## Smoke test

One CPU epoch with `skip_top_aggregation` on 8/2 non-IMDB Seznam train/validation plans completed
training, checkpointing, and 10-plan prediction (exit 0).
