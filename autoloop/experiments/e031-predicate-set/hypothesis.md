# e031-predicate-set

## Step 1 - where selection fails (subplex step 1)

JOB/JOB-complex loop-vs-Hash losses are 119.19/224.94 s with 75.6/90.5% >10x card error.
True cards remove most of this regret, but a deployable model must extract fallback selectivity
evidence from filter operators and column statistics already present at the decisive scans.

## Step 2 - what the model does there (subplex step 2 = step4 code)

JOB/JOB-complex Index Scans are nearly flat near 136 ms across five to six runtime decades and
long scans are 4.4x/4.8x low. Card-free training with the current predicate tree loses six of seven
benchmarks, so this run tests representation rather than deleting PG cards.

## Step 3 - why: which input or training cause (subplex step 3)

Step 7 finds only 1.7% labelled T2-d4 twins while unlabelled-only twins cover 37.7% and 73.8% of
SSE. Card-free exact-input spread is 8.11x and omitted card partial R2 is 0.380, evidence that the
current encoding did not turn column statistics into selectivity. E000 input-gap q50 2.256 versus
oracle 1.100 shows model-use headroom; feature-gap JIT is a separate regime marker.

## Change

Behind `predicate_set_encoding` on `agent/e031-predicate-set`, omit logical AND/OR tree nodes and
pool each atomic predicate state directly into its plan node. Each item retains its operator plus
inlined column statistics; cards remain present. This tests whether tree message passing hides the
available selectivity evidence.

## Predicted framework change

| step | quantity (file) | now | predicted | refuted if |
|---|---|---:|---:|---:|
| 1 | JOB / JOB-cx loop-vs-Hash lost s | 119.19 / 224.94 | <110 / <205 | >150 / >270 |
| 2 | JOB / JOB-cx long Index-Scan bias | 4.4x / 4.8x under | both <4.0x | either >5.5x |
| 3 | exact-input model q50 / lookup est-card elasticity | 2.256 / 0.054 | <2.10 / >0.08 | >3.0 / ~0 |
| - | score / q50 guard | 1.808 / 1.251 | <1.76 / <1.751 | >1.95 / >1.751 |

## Smoke test

The set-routing unit test confirms two atomic predicates connect directly and the logical node is
absent. A one-epoch CPU run completed training and validation with q50 1.932.
