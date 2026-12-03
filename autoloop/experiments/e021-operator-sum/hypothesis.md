# e021-operator-sum

## Step 1 - where selection fails (subplex step 1)

AP loses 138.06 s on Index-vs-Seq with 0% >10x card error. PO-index loses 47.40 s on Merge-vs-Hash
with 4.7%, so both are architecture/readout failures rather than bad-card inheritance.

## Step 2 - what the model does there (subplex step 2 = step4 code)

AP is flat near 756 ms over 86--24,644 ms, with 71.1% at 741 ms and 4.2x long-scan bias. PO-index
is flat near 762 ms through 733 ms and has 25.0% at the same mass.

## Step 3 - why: which input or training cause (subplex step 3)

Step 6 finds negative implied self cost on 45.9% of edges and strong inversions on 4.1%; scan-root
table elasticity is 0.002 versus 0.52 true. A single unconstrained root decoder can cancel physical
work learned in descendants, while SUMO's positive operator sum is much stronger on AP/PO.

## Change

Behind `operator_sum_readout`, decode every physical node state through the shared decoder and
softplus, then sum contributions by plan root. Predicate/stat nodes are excluded. The plain
Zero-Shot encoder and default root-only path are unchanged.

## Predicted framework change

| step | quantity (file) | now | predicted | refuted if |
|---|---|---:|---:|---:|
| 1 | AP Index-vs-Seq / PO-idx Merge-vs-Hash lost s | 138.06 / 47.40 | <100 / <40 | >150 / >55 |
| 2 | AP / PO-idx 741-ms mass | 71.1% / 25.0% | <20% / <15% | >50% / >25% |
| 3 | Seq-scan table elasticity / strong inversions | 0.002 / 4.1% | >0.20 / <2% | <0.05 / >5% |
| - | score / q50 guard | 1.808 / 1.251 | <1.78 / <1.751 | >1.95 / >1.751 |

## Smoke test

The root-assignment unit test passes. One CPU epoch completed training, validation, checkpointing,
and 10-plan prediction; the initial batch-shape defect was fixed before commit and the rerun exited 0.
