# e026-child-attention-repl

## Step 1 - where selection fails (subplex step 1)

PO-index loses 47.40 s on Merge-vs-Hash with only 4.7% >10x card error. E022 cut this to
27.00 s and the ratio 1.367 -> 1.284, but wrong pair count rose 19 -> 24; its 1.615 score is
10.5% below e000 and requires seed 10.

## Step 2 - what the model does there (subplex step 2 = step4 code)

E022 changed the PO-index low-runtime slope from approximately zero to 0.40, but the first segment
extended 733 -> 3,640 ms, residual rose 0.125 -> 0.392 dex, and a new 4,467-ms mass appeared.
The tail correction rather than global calibration is the replication target.

## Step 3 - why: which input or training cause (subplex step 3)

The nearest emitted causal measure changed Hash-Join propagated-card elasticity 0.199 -> 0.465
against 0.160 truth. E022 input-gap model q50/q90 is 7.065/1,180.8 versus oracle
1.100/10.185; missing-feature groups still carry 22.9% of runtime and JIT remains a regime marker.
Attention changed existing child-message use, but calibration and seed stability are open.

## Change

Exact seed-10 replication of e022 on `agent/e026-child-attention-repl`: parent-conditioned convex
attention replaces sum aggregation only on intra-plan child edges.

## Predicted framework change

| step | quantity (file) | now | predicted | refuted if |
|---|---|---:|---:|---:|
| 1 | PO-idx Merge-vs-Hash lost s | 47.40 ref / 27.00 e022 | <35 | >47.40 |
| 2 | PO-idx low-runtime slope / dominant mass | ~0 / 25.0% ref | >0.10 / <10% | <0.05 / >25% |
| 3 | Hash-Join propagated-card elasticity | 0.199 ref / 0.465 e022; truth 0.160 | 0.15--0.65 | >0.80 |
| - | score / PO-idx / q50 | 1.615 / 1.284 / 1.267 e022 | <1.72 / <1.32 / <1.751 | >1.90 / >1.45 / >1.751 |

## Smoke test

Both attention CPU tests pass on this branch, including permutation invariance and convexity; the
original branch completed a one-epoch CPU training smoke.
