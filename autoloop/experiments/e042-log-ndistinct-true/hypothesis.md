# e042-log-ndistinct-true

## Step 1 - where selection fails (subplex step 1)

With PostgreSQL test cards, true-card models still score 1.603/1.606 and leave JOB/JOB-complex near
1.8--2.1/7.0--7.4. E000's loop-vs-Hash decisive pairs lose 108.46/182.19 s and 76.7/81.0% have >10x
card errors (`report/summary.json`); unstable transferred column statistics can amplify those bad cards.

## Step 2 - what the model does there (subplex step 2 = step4 code)

E036's JOB-complex Index Scans are nearly flat (slope 0.026), 6.0x low in the long slice, and 14.0%
share one estimate (`curve.csv`). The model is not simply following runtime-relevant scan size and can
instead be driven by out-of-range statistics.

## Step 3 - why: which input or training cause (subplex step 3)

Linear `n_distinct` scaling gives IMDB join columns inputs up to 4,200 units; clipping changes e000
JOB/JOB-complex predictions 3.8/4.5x while true Seq-Scan elasticity is about 0.01 (`REVIEW.md` D4).
E036 counterfactual invariance violations are 30.0% overall and 34.0% for Index Scans
(`invariance_monotonicity.csv`). Its input gap shows a p10--p90 join-n_distinct span of 1,474.7 units.

## Change

Branch `agent/e042-log-ndistinct-true` applies signed `log1p(abs(x))` after robust scaling to every
`n_distinct` column/filter input. PostgreSQL's negative ratio convention is preserved, default behaviour
is unchanged, and true-card training remains the base.

## Predicted framework change

| step | quantity (file) | now | predicted | refuted if |
|---|---|---:|---:|---:|
| 1 | PostgreSQL-card score (`card_injection_score.csv`) | 1.603--1.606 | <1.56 mean | >1.68 mean |
| 1 | PG-card JOB-cx ratio (`card_injection.csv`) | 6.95--7.26 | <6.5 mean | >7.5 mean |
| 2 | JOB-cx Index-Scan slope / long bias (`curve.csv`) | 0.026 / 6.0x under | >0.08 / <4.5x | slope <=0 or bias >7x |
| 3 | n_distinct invariance, all / Index Scan (`invariance_monotonicity.csv`) | 30.0% / 34.0% | <20% / <25% | either worsens |
| - | MCV score; true-card q50 guard | 1.413--1.443; 1.135 | <=1.50; <=1.751 | MCV >1.58 or guard fails |

## Smoke test

The signed-log and mandatory loader regression tests pass (11 tests). A CPU one-epoch non-IMDB run
completed forward/backward and validation metrics with `use_log_ndistinct`; tiny-slice plotting was left unchanged.
