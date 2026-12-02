# e007-complex-hints

## Step 1 - where selection fails (subplex step 1)

The reference has 21 wrong JOB-complex picks and ratio 6.931. INL-vs-Hash and NL-vs-Hash lose
123.75 s and 101.19 s; selected decisive subtrees are underpredicted by 0.941 dex and 90.5% have
>10x cardinality error. E000 still loses 84.99+97.20=182.19 s on these two pairs.

## Step 2 - what the model does there (subplex step 2 = step4 code)

E000 `subplex_job_complex_w_optimal_w_idxs/curve.txt` shows long subplans underpredicted 5.4x;
Index Scans are flat near 136 ms across 0.024--34,368 ms and long ones are 4.8x low.

## Step 3 - why: which input or training cause (subplex step 3)

At T2-d4, 60.5% of complex subplans have no training twin and only 1.7% have a labelled twin
(`training_evidence.txt`). The baseline trains only PG-optimal roots, whereas
`full_qo_complex_workload_200k_s1` supplies complete alternative many-join plans. The same e000
counterfactual gives lookup Index/Index-Only est-card elasticity 0.054/0.021 vs 0.432/0.390 true.

## Change

Add only the non-IMDB full complex-QO candidate workload to ordinary root QLoss training. This
isolates context-matched training coverage from e006's general hinted workload.

## Predicted framework change

| step | quantity (file) | now | predicted | refuted if |
|---|---|---:|---:|---:|
| 1 | JOB-cx INL/NL-vs-Hash lost s (`summary.json`) | 182.19 | <140 | >200 |
| 2 | JOB-cx long-subplan underprediction (`curve.txt`) | 5.4x | <3.5x | >5.5x |
| 3 | lookup Index/IOS est-card elasticity (`comparison.csv`) | 0.054/0.021 | >0.15/>0.10 | both <0.08 |
| - | JOB-cx ratio / IMDB q50 guard | 6.469 / 1.303 | <5.8 / <1.751 | >7.2 / >1.751 |

## Smoke test

One CPU epoch on 798 valid non-IMDB complex candidate plans completed training, validation,
checkpointing, and prediction with exit 0.
