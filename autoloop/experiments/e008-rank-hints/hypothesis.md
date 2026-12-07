# e008-rank-hints

## Step 1 - where selection fails (subplex step 1)

E000 makes 90/108 wrong JOB picks and loses 108.46 s on INL/NL-vs-Hash decisive pairs. The issue is
the relative order of alternatives of one SQL, while ordinary QLoss spends most supervision on
absolute runtime across unrelated queries.

## Step 2 - what the model does there (subplex step 2 = step4 code)

E000's JOB Index Scans are flat around 136 ms over 6.5 decades and long scans are 4.4x low
(`subplex_job_w_optimal_w_idxs/curve.txt`), compressing runtime differences between candidate plans.

## Step 3 - why: which input or training cause (subplex step 3)

The e000 `discrete_comparison.csv` counterfactual barely reacts when Hash Join is relabelled as Nested
Loop (+0.002 dex) or vice versa (-0.011 dex), while the observed true Nested-vs-Hash effect is
-0.245 dex. Full hints provide 50 alternatives per SQL, but e006 still uses only pointwise QLoss.

## Change

On the same PG-optimal plus full-hint roots as e006, optimize equal-weight Log1pQLoss and LambdaLoss
within 16-plan SQL groups. Tied groups contribute differentiable zero instead of NaN; two focused
tests cover the guard. Default Zero-Shot behavior is unchanged.

## Predicted framework change

| step | quantity (file) | now | predicted | refuted if |
|---|---|---:|---:|---:|
| 1 | JOB wrong picks / loop-vs-Hash lost s (`summary.json`) | 90 / 108.46 | <75 / <80 | >90 / >115 |
| 2 | JOB long Index-Scan underprediction (`curve.txt`) | 4.4x | <3.0x | >4.5x |
| 3 | Hash-to-NL / NL-to-Hash causal effect (`discrete_comparison.csv`) | +0.002/-0.011 dex | <-0.05/>+0.05 dex | both within 0.02 dex |
| - | JOB ratio / IMDB q50 guard | 2.065 / 1.303 | <1.85 / <1.751 | >2.35 / >1.751 |

## Smoke test

`pytest` for tied and informative Lambda groups passed (2 tests). One CPU epoch on 64 non-IMDB SQL
groups completed with nonzero regression and ranking losses, checkpointing, and prediction (exit 0).
