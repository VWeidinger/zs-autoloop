# e023-card-free

## Step 1 - where selection fails (subplex step 1)

JOB/JOB-complex lose 119.19/224.94 s on loop-vs-Hash and 75.6/90.5% of decisive nodes have >10x
card error. AP/PO-index have 0/4.7%, so the per-benchmark ladder can separate robustness from bias.

## Step 2 - what the model does there (subplex step 2 = step4 code)

E000 JOB/JOB-complex Index Scans stay near 136 ms over five to six runtime decades and long scans are
4.4x/4.8x low. The wrong-card slices dominate the decisive loop alternatives.

## Step 3 - why: which input or training cause (subplex step 3)

Lookup est-card elasticity is 0.054 versus 0.432 true, yet wrong PostgreSQL cards are extreme at the
costliest picks. The parsed input has table/column statistics and predicate literals but default
Zero-Shot omits literals; a model independent of est_card tests whether direct selectivity learning is
less brittle. No histogram/MCV feature is available in parsed_plans3.

## Change

Add `PostgresCardFreeDetail`: remove `est_card` and `est_children_card`, retain width, operator,
table and column statistics, and encode unseen literals with a deterministic 16-bin character-bigram
sketch. Synthetic hash scaling is fixed and data-independent; defaults are unchanged.

## Predicted framework change

| step | quantity (file) | now | predicted | refuted if |
|---|---|---:|---:|---:|
| 1 | JOB / JOB-cx loop-vs-Hash lost s | 119.19 / 224.94 | one improves >15% | both worsen >25% |
| 2 | wrong-card long Index-Scan bias | 4.4x / 4.8x under | at least 0.2 dex closer | both farther |
| 3 | prediction response to est_card x100 | nonzero; lookup elasticity 0.054 | exactly invariant / 0 | nonzero |
| - | AP/PO-index control / q50 guard | 1.507/1.367 / 1.251 | report trade-off / <1.751 | q50 >1.751 |

## Smoke test

Three focused tests pass: no cardinality-derived feature, stable normalized unseen-literal encoding,
and data-independent statistics. One CPU epoch completed train/validation/checkpoint/prediction (exit 0).
