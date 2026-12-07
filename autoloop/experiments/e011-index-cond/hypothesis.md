# e011-index-cond

## Step 1 - where selection fails (subplex step 1)

AP has 95 wrong reference picks and loses 138.06 s on Index-vs-Seq with no >10x cardinality error.
E000 is worse at 131 wrong picks and 206.39 s lost, so the model cannot reliably identify when an
index predicate makes an Index Scan preferable.

## Step 2 - what the model does there (subplex step 2 = step4 code)

The reference AP curve is flat near 756 ms from 86--24,644 ms. In e000 JOB, lookup-heavy Index
Scans remain flat near 136 ms across 0.003--9,749 ms and long scans are underpredicted 4.4x.

## Step 3 - why: which input or training cause (subplex step 3)

The default filter encoding includes only the comparison operator, although parsed plans already
mark `is_index_cond`. Step 6 finds lookup Index/IOS est-card elasticity 0.054/0.021 vs 0.432/0.390
true, and the verified report identifies missing lookup/index statistics as a cause. The condition
role is a cheap existing discriminator for that slice.

## Change

Use existing default-off `PostgresEstWithIsIndexCond`. On this branch only, categorical encoding also
accepts the lowercase boolean keys already present in the official feature-statistics file; focused
tests preserve the existing title-case path. Default featurization behavior is unchanged.

## Predicted framework change

| step | quantity (file) | now | predicted | refuted if |
|---|---|---:|---:|---:|
| 1 | AP Index-vs-Seq lost s (`summary.json`) | 206.39 e000 | <140 | >190 |
| 2 | JOB long Index-Scan underprediction (`curve.txt`) | 4.4x | <3.2x | >4.5x |
| 3 | lookup Index/IOS est-card elasticity (`comparison.csv`) | 0.054/0.021 | >0.15/>0.08 | both <0.06 |
| - | AP ratio / IMDB q50 guard | 1.728 / 1.303 | <1.45 / <1.751 | >1.70 / >1.751 |

## Smoke test

Boolean encoding and JIT compatibility tests passed (8 passed, 5 skipped). One CPU epoch with
`PostgresEstWithIsIndexCond` completed training, validation, checkpointing, and prediction (exit 0).
