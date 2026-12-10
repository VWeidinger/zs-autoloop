# e045-lookup-data-control

## Step 1 - where selection fails (subplex step 1)

E020/e036 lose 92.12/238.24 s on true-card `(Index) Nested Loop vs Hash Join` decisions. E036's
selected loop side is 4.4x low while Hash is correct, and this pair dominates its 442.0 s model loss
(`report/summary.json`, `card_attribution.txt`). This cell tests whether labels alone explain that loss.

## Step 2 - what the model does there (subplex step 2 = step4 code)

The JOB-complex Index-Scan slopes are only 0.049/0.026 in the two true-card seeds; e036 remains 6.0x
low on long scans with a 14.0% prediction mass (`curve.csv`). E035 already showed that complex roots
alone collapse the slope to 0.087; candidate-plan hint support is the untested data contribution.

## Step 3 - why: which input or training cause (subplex step 3)

Default roots contain no point lookup into a >=1 GB table. Complex plus hint-index roots add 313+122=435,
with 17--23 us per-loop labels closer to IMDB's 31--34 us. However the baseline input still folds loops
into total cardinality, so it cannot distinguish one lookup returning 1,000 rows from 1,000 one-row lookups.
E036 `input_gap.txt` leaves Actual Loops as a 2.112x separator. This is the data-only cell of the 2x2.

## Change

Branch `agent/e045-lookup-data-control` keeps the exact `PostgresTrueCardDetail` representation and adds
only `complex_workload_200k_s1` and `workload_200k_s1_full_hints_idx` to the e020/e036 recipe. Comparing
it with e044 isolates whether lookup support can help without an explicit loop decomposition.

## Predicted framework change

| step | quantity (file) | now, seed 9 / 10 | predicted | refuted if |
|---|---|---:|---:|---:|
| 1 | true-card (I)NL-vs-Hash lost s (`summary.json`) | 92.12 / 238.24 | change <20% both | both fall >20% |
| 1 | total model loss (`card_attribution.txt`) | 312.1 / 442.0 s | not lower >15% both | >15% lower both |
| 2 | JOB-cx Index-Scan slope (`curve.csv`) | 0.049 / 0.026 | <0.08 both | >0.12 both |
| 3 | labelled >=1 GB point lookups (step 7 coverage) | 0 | 435 | workload expansion missing |
| 3 | exact-input model/oracle q50 (`input_gap.txt`) | 3.194 / 1.088 seed 9 | model >2.8, oracle unchanged | model <2.7 |
| - | PostgreSQL/repaired-card score; IMDB q50 | 1.603--1.606 / 1.413--1.443 | PG mean <=1.68; q50 <=1.751 | PG mean >1.75 or guard fails |

## Smoke test

A CPU quick run with the true-card data-only configuration trained for three epochs on a non-IMDB
hint-index workload, validated, and produced 1,984 predictions on a non-IMDB complex workload.
