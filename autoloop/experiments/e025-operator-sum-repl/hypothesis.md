# e025-operator-sum-repl

## Step 1 - where selection fails (subplex step 1)

Reference AP loses 138.06 s on Index-Scan-vs-Seq-Scan with 0% >10x card error. E021 cut this
to 10.74 s and AP wrong picks 95 -> 53, but JOB-complex loop-vs-Hash regret rose
224.94 -> 235.92 s. Its 1.619 score is 10.3% below e000 and therefore requires seed 10.

## Step 2 - what the model does there (subplex step 2 = step4 code)

E021 replaced AP's 756-ms plateau over 86--24,644 ms with slope 0.937; the 741-ms mass fell
71.1% -> 4.7%. Complex curve L1 worsened 0.147 -> 0.303 dex, so replication must preserve the
AP shape change without treating one seed's margins as a result.

## Step 3 - why: which input or training cause (subplex step 3)

Positive node costs moved Seq-Scan table elasticity 0.0002 -> 0.534 (truth 0.587) and complex
strong inversions 4.6% -> 0. E021's input-gap q50/q90 improved 2.256/3,624.5 -> 2.127/242.8
with the oracle fixed at 1.100/10.185, while JIT runtime-at-risk stayed 0.1550 -> 0.1545.
Thus the proposed cause is use of existing inputs, not a missing feature.

## Change

Exact seed-10 replication of e021 on `agent/e025-operator-sum-repl`: decode every physical node
through one positive head and sum contributions by root. No recipe or data change is introduced.

## Predicted framework change

| step | quantity (file) | now | predicted | refuted if |
|---|---|---:|---:|---:|
| 1 | AP Index-vs-Seq lost s | 138.06 ref / 10.74 e021 | <50 | >100 |
| 2 | AP 741-ms mass / slope | 71.1% / 0.001 ref | <15% / >0.50 | >30% / <0.20 |
| 3 | Seq / lookup-Index table elasticity | 0.0002 / 0.046 ref | 0.25--0.80 / <1.20 | Seq <0.10 |
| - | score / q50 guard | 1.619 e021 / 1.251 ref | <1.72 / <1.751 | >1.90 / >1.751 |

## Smoke test

The copied e021 implementation passes its root-assignment/operator-sum CPU unit test on this branch;
the original branch also completed a one-epoch CPU train/validation/prediction smoke.
