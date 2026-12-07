# e020-true-card-upper

## Step 1 - where selection fails (subplex step 1)

JOB/JOB-complex lose 119.19/224.94 s on loop-vs-Hash pairs and 75.6/90.5% of decisive nodes have a
cardinality error over 10x. AP/PO-index have only 0/4.7%, providing the model-bias control.

## Step 2 - what the model does there (subplex step 2 = step4 code)

E000 JOB/JOB-complex Index Scans stay near 136 ms over 0.003--9,749 and 0.024--34,368 ms; long scans
are 4.4x/4.8x low. AP's historical 756-ms floor occurs without cardinality errors.

## Step 3 - why: which input or training cause (subplex step 3)

The reference oracle-card intervention removes only 0.6--1.0% of population SSE overall but 25--33%
for Merge Join. Decisive-node card errors are far more concentrated than global SSE, so selection is
the necessary upper-bound measurement.

## Change

Use `PostgresTrueCardDetail` for both training and evaluation with the otherwise exact e000 recipe.
This diagnostic is not a deployable candidate and uses no IMDB information for checkpoint selection.

## Predicted framework change

| step | quantity (file) | now | predicted | refuted if |
|---|---|---:|---:|---:|
| 1 | JOB / JOB-cx loop-vs-Hash lost s | 119.19 / 224.94 | <90 / <180 | both unchanged ±10% |
| 2 | long JOB / JOB-cx Index-Scan bias | 4.4x / 4.8x under | <3.5x / <3.8x | either worse |
| 3 | oracle-card SSE gain, global / Merge Join | 0.6--1.0% / 25--33% | selection gain concentrated at MJ/loops | no pair-specific gain |
| - | AP and PO-index ratios | 1.507 / 1.367 | within 10% (bias control) | >20% gain attributed to cards |

## Smoke test

One CPU epoch with `PostgresTrueCardDetail` on a tiny non-IMDB workload completed training,
validation, checkpointing, and 10-plan prediction.
