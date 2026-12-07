# e006-hint-context

## Step 1 - where selection fails (subplex step 1)

The reference `report/summary.json` has 82/108 wrong JOB picks. `Index Nested Loop vs Hash Join`
and `Nested Loop vs Hash Join` lose 69.67 s and 49.52 s; 75.6% of decisive nodes have a >10x
cardinality error. Seed-9 e000 still loses 62.71+45.75=108.46 s on these pairs.

## Step 2 - what the model does there (subplex step 2 = step4 code)

In e000 `subplex_job_w_optimal_w_idxs/curve.txt`, Index Scans are flat at about 136 ms from
0.003--9,749 ms. The 214 long scans are underpredicted 4.4x and carry 54.6% of runtime.

## Step 3 - why: which input or training cause (subplex step 3)

The step-7 `training_evidence.txt` says only 1.7% of complex IMDB subplans have a labelled T2-d4
twin; 37.7% have only unlabelled twins and they carry 73.8% of SSE. Round-1 scan-only labels fixed
AP but raised JOB-complex loop-vs-Hash regret, showing that labels need their join context. In e000
`comparison.csv`, lookup Index-Scan est-card elasticity is 0.054 vs 0.432 true.

## Change

Train the unchanged Zero-Shot QLoss on non-IMDB `workload_200k_s1_full_hints_idx` roots in addition
to PG-optimal roots. These are complete alternative plans, so the added supervision retains loop and
join context. Branch `agent/e006-hint-context` changes no default behavior.

## Predicted framework change

| step | quantity (file) | now | predicted | refuted if |
|---|---|---:|---:|---:|
| 1 | JOB INL/NL-vs-Hash lost s (`summary.json`) | 108.46 | <85 | >115 |
| 2 | JOB long Index-Scan underprediction (`curve.txt`) | 4.4x | <3.0x | >4.5x |
| 3 | lookup Index-Scan est-card elasticity (`comparison.csv`) | 0.054 | >0.15 | <0.08 |
| - | JOB ratio / IMDB q50 guard | 2.065 / 1.303 | <1.95 / <1.751 | >2.35 / >1.751 |

## Smoke test

One CPU epoch on 4,047 valid non-IMDB hinted plans (64 SQL groups) completed training, validation,
checkpointing, and prediction with exit 0.
