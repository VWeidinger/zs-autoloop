# e046-loop-input-control

## Step 1 - where selection fails (subplex step 1)

With true cards, `(Index) Nested Loop vs Hash Join` loses 92.12 s in e020 and 238.24 s in e036.
The selected loop side is 4.4x low against a calibrated Hash side in e036, making repeated lookup
pricing the largest identified component of model loss (`summary.json`, `card_attribution.txt`).

## Step 2 - what the model does there (subplex step 2 = step4 code)

E020/e036 JOB-complex Index Scans have slopes 0.049/0.026 rather than expanding with runtime; e036's
estimates occupy only 93--893 ms and are 6.0x low on the long slice (`curve.csv`). Explicit loop count
should widen this curve even before adding the rare large-table examples.

## Step 3 - why: which input or training cause (subplex step 3)

The parser folds loop multiplicity into cardinality. `input_gap.txt` still finds a 2.112x Actual-Loops
runtime split and exact-input model/oracle q50 2.234/1.088. Raw `est_loops` failed in e005 because it was
linearly scaled, trained on estimated cards, and had no big-table lookup support. This control instead
uses exact true-tier loops and a log decomposition, but retains the default training roots with zero
point lookups into >=1 GB tables.

## Change

Branch `agent/e046-loop-input-control` changes only the featurization to
`PostgresTrueCardDetailLogLoops`: total true cardinality plus `log10(num_loops)` and
`log10(1 + rows_per_loop)`. Training remains `workload_200k_s1`, so comparison with e044 isolates the
interaction with rich lookup labels and comparison with e020/e036 isolates the input design.

## Predicted framework change

| step | quantity (file) | now, seed 9 / 10 | predicted | refuted if |
|---|---|---:|---:|---:|
| 1 | true-card (I)NL-vs-Hash lost s (`summary.json`) | 92.12 / 238.24 | <83 / <214 | either higher |
| 1 | total model loss (`card_attribution.txt`) | 312.1 / 442.0 s | >=5% lower both | either higher |
| 2 | JOB-cx Index-Scan slope (`curve.csv`) | 0.049 / 0.026 | >0.08 both | <=0.03 either |
| 3 | Actual-Loops runtime separator (`input_gap.txt`) | 2.112x | <1.8x | >=2.1x |
| 3 | exact-input model/oracle q50 (`input_gap.txt`, seed 9) | 3.194 / 1.088 | model <2.9, oracle <=1.15 | model >=3.2 |
| - | PostgreSQL/repaired-card score; IMDB q50 | 1.603--1.606 / 1.413--1.443 | PG mean <=1.68; q50 <=1.751 | PG mean >1.75 or guard fails |

## Smoke test

The focused tests prove that 1x1,000 and 1,000x1 rows have distinct decompositions and that the feature
is opt-in. Eleven tests including loader regressions pass. A one-epoch CPU non-IMDB run completed
training, validation, checkpointing, and 43,328 predictions.
