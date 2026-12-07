# e010-subplan-w1

## Step 1 - where selection fails (subplex step 1)

Reference AP loses 138.06 s on 95 wrong picks, chiefly Index-vs-Seq with 0% >10x card error.
Weight-10 subtree supervision cut that regret to 98.60 s but raised JOB-complex loop-vs-Hash regret
from 224.94 s to 334.36 s. This is a supervision-strength trade-off, not a missing-input result.

## Step 2 - what the model does there (subplex step 2 = step4 code)

Weight 10 removed the complex 741-ms mass (31.8% to 1.5%) and moved the endpoint to 24 ms, but its
curve L1 worsened 0.147 to 0.315 dex. E000 still has an 11.8% mass near 129 ms on JOB-complex and
flat Index Scans, leaving room for a lower-dose subtree signal.

## Step 3 - why: which input or training cause (subplex step 3)

Interior subplans are never targets: training q50 is 1.053 on roots versus 2.421 on interiors
(`training_evidence.txt`). E003 moved Seq-Scan size elasticity from 0.0002 to 0.557 (truth 0.587),
confirming the mechanism, but its 10x auxiliary loss over-weighted context-free subtree labels.

## Change

Reuse the tested optional subtree-runtime loss at weight 1 instead of 10. The default remains off;
this is a dose test of the confirmed supervision mechanism.

## Predicted framework change

| step | quantity (file) | now | predicted | refuted if |
|---|---|---:|---:|---:|
| 1 | AP Index-vs-Seq / JOB-cx loop-vs-Hash lost s | 138.06 / 224.94 | <120 / <270 | >150 / >300 |
| 2 | complex mass near dominant floor (`curve.txt`) | 11.8% e000 | <8% | >12% |
| 3 | Seq-Scan table-size elasticity (`comparison.csv`) | 0.381 e000 | >0.45 | <0.30 |
| - | score / IMDB q50 guard | 1.808 / 1.303 | <1.78 / <1.751 | >1.90 / >1.751 |

## Smoke test

The weighted-loss unit test passed. One CPU epoch produced nonzero plan and weight-1 subtree losses,
then completed validation, checkpointing, and prediction with exit 0.
