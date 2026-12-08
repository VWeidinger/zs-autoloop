# e043-operator-sum-true

## Step 1 - where selection fails (subplex step 1)

True cards remove most JOB regret but expose seed-sensitive operator bias: e020/e036 PO
`Index Nested Loop vs Hash Join` loses 41.22/139.87 s and AP `Index Scan vs Seq Scan` loses
11.13/36.58 s at only 0--1.9% decisive >10x card error (`report/summary.json`).

## Step 2 - what the model does there (subplex step 2 = step4 code)

Operator sum has a replicated structural effect under estimated cards: AP Index-vs-Seq loss falls
206.39 -> 10.74/20.82 s, AP slope becomes 0.94/0.87, and PO INL-vs-Hash loss becomes 4.03/5.17 s.
It worsens JOB-complex to 7.37 because wrong cards remain; true-card supervision isolates whether the
readout gain and cardinality gain are complementary.

## Step 3 - why: which input or training cause (subplex step 3)

Operator sum raises Seq-Scan table-size elasticity 0.0002 -> 0.534/0.329 and removes strong inversions,
showing better use of existing inputs rather than a missing feature. E036 exact-input model/oracle q50
2.234/1.088 independently shows model-use headroom. True cards address the separate 76.7/81.0%
wrong-card JOB/JOB-complex mechanism.

## Change

Branch `agent/e043-operator-sum-true` ports the replicated, positive per-operator sum readout from e021/e025
onto current `main` and changes only the featurization to `PostgresTrueCardDetail`. The readout remains
behind `operator_sum_readout`; analysis reports true, PostgreSQL, and MCV card tracks separately.

## Predicted framework change

| step | quantity (file) | now | predicted | refuted if |
|---|---|---:|---:|---:|
| 1 | true-card PO INL-vs-Hash loss (`summary.json`) | 41.22 / 139.87 s | <25 s both | either >80 s |
| 1 | true-card AP Index-vs-Seq loss | 11.13 / 36.58 s | <25 s both | either >50 s |
| 2 | AP slope (`curve.csv`) | 0.99 / 0.77 true-card | >0.85 both | either <0.65 |
| 3 | Seq-Scan table-size elasticity (`counterfactual`) | 0.329--0.534 operator sum | 0.25--0.75 both | <0.15 or >0.9 |
| - | PostgreSQL-card / MCV score; q50 guard | 1.603--1.606 / 1.413--1.443 | <=1.62 / <=1.50 | PG >1.72 or q50 >1.751 |

## Smoke test

The focused CPU operator-sum test passes. A CPU one-epoch non-IMDB run exercised true cards plus the
sum readout through forward/backward and validation metrics; the generic tiny-slice plotting path was not changed.
