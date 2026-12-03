# e022-child-attention

## Step 1 - where selection fails (subplex step 1)

PO-index loses 47.40 s on Merge-vs-Hash with only 4.7% >10x card error. JOB and JOB-complex also
lose 119.19/224.94 s on loop-vs-Hash, but their high card-error shares separate that input failure.

## Step 2 - what the model does there (subplex step 2 = step4 code)

PO-index is flat near 762 ms through 733 ms, with slope approximately zero over 3.8 runtime decades.
The join alternatives are therefore compressed before their physical differences can affect ranking.

## Step 3 - why: which input or training cause (subplex step 3)

On Hash Join, table count moves the estimate +0.14 dex/SD while truth moves -0.28; children-card
response is only 0.03 versus 0.21 true. The current magnitude-growing child sum is a direct structural
candidate for the wrong plan-size response.

## Change

For intra-plan edges only, preserve each physical child and learn a parent-conditioned softmax
attention over children. The convex aggregation is permutation-invariant and cannot grow merely from
child count. All other message passes and the default sum/pad path remain unchanged.

## Predicted framework change

| step | quantity (file) | now | predicted | refuted if |
|---|---|---:|---:|---:|
| 1 | PO-idx Merge-vs-Hash lost s | 47.40 | <35 | >55 |
| 2 | PO-idx low-runtime slope / plateau end | ~0 / 733 ms | >0.10 / <500 ms | <=0.02 / >900 ms |
| 3 | Hash Join table-count response (est / truth) | +0.14 / -0.28 | <=+0.05 | >+0.15 |
| - | PO-idx ratio / q50 guard | 1.367 / 1.251 | <1.30 / <1.751 | >1.50 / >1.751 |

## Smoke test

Two attention tests pass, including permutation invariance and convexity. One CPU epoch completed
training, validation, checkpointing, and 10-plan prediction with exit 0.
