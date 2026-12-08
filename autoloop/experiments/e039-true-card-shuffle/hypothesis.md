# e039-true-card-shuffle

## Step 1 - where selection fails (subplex step 1)

True-card training is stable on deployable score (e020/e036: 1.603/1.606 with PostgreSQL cards), but
its costly operator tails are not: PO `Index Nested Loop vs Hash Join` loss is 41.22/139.87 s and AP
`Index Scan vs Seq Scan` is 11.13/36.58 s (`report/summary.json`). The target is this cross-seed tail
variance, while preserving the deployable-card gain.

## Step 2 - what the model does there (subplex step 2 = step4 code)

E020/e036 JOB-complex Index-Scan slopes vary from 0.247 to 0.026, with e036 placing 14.0% at one
prediction mass (`tmp/step4/.../subplex_job_complex_w_optimal_w_idxs/curve.csv`). The true-card recipe
therefore has stable aggregate scores but unstable small-slice shapes and decisive tails.

## Step 3 - why: which input or training cause (subplex step 3)

Zero-Shot repeats the same 152,000-plan batch order every epoch (`REVIEW.md`, section G). E036's
decoded-input q50/oracle is 2.234/1.088, so model use—not absent input—leaves headroom. Reordering is
predicted to reduce optimizer-path dependence and tail variance, not change input coverage or elasticities.

## Change

On `agent/e039-true-card-shuffle`, add only `shuffle_train_data` to the replicated e020/e036
`PostgresTrueCardDetail` recipe. `SeededEpochSampler` makes the reshuffle reproducible per seed.

## Predicted framework change

| step | quantity (file) | now | predicted | refuted if |
|---|---|---:|---:|---:|
| 1 | PO INL-vs-Hash loss, seed spread (`summary.json`) | 41.22--139.87 s | both <90 s | either >140 s |
| 1 | PostgreSQL-card / MCV score (`card_injection_score.csv`) | 1.603--1.606 / 1.413--1.443 | <=1.65 / <=1.50 both | either PG >1.72 |
| 2 | JOB-cx Index-Scan slope (`curve.csv`) | 0.247 / 0.026 | both >0.05 | either <0.01 |
| 3 | exact-input model/oracle q50 (`input_gap.txt`) | 2.234 / 1.088 e036 | model <2.5, oracle unchanged | model >3.0 |
| - | true-card IMDB q50 guard | 1.132 / 1.135 | <=1.751 | >1.751 |

## Smoke test

The current sampler regression suite passes on CPU; the model string resolves to
`PostgresTrueCardDetail` with `shuffle_train_data=True`. This is the existing e036 code path with only
the tested sampler enabled.
