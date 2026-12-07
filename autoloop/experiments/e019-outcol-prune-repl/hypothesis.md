# e019-outcol-prune-repl

## Step 1 - where selection fails (subplex step 1)

Reference AP loses 138.06 s on Index-vs-Seq with 0% >10x card error. E013 reduced this to 54.76 s
and scored 1.617, but worsened JOB and JOB-light and has only seed 9.

## Step 2 - what the model does there (subplex step 2 = step4 code)

The reference AP curve is flat near 756 ms and 4.2x low on long scans. E013 changed the AP slopes to
0.73/1.47 and crossed to 2.2x overprediction; PO-index curves were missing after the extraction crash.

## Step 3 - why: which input or training cause (subplex step 3)

Output n_distinct x10 moves 34.8% of reference predictions and 55.2% of Index Scans although truth
moves about 0. E013's after-value is missing, so its gain is not yet causally explained.

## Change

Replicate e013 at seed 10. The flag-local fallback permits an extracted interior join with no known
parent projection to use an empty output set instead of asserting or inventing statistics. Full-root
training behavior is unchanged; a focused interior-join test passes.

## Predicted framework change

| step | quantity (file) | now | predicted | refuted if |
|---|---|---:|---:|---:|
| 1 | AP Index-vs-Seq lost s | 138.06 ref; 54.76 e013 | <90 | >140 |
| 2 | AP long-scan bias | 4.2x under ref; 2.2x over e013 | within 3x | >4.5x either way |
| 3 | output n_distinct x10 violations all / Index | 34.8% / 55.2% ref | <25% / <40% | >40% / >60% |
| - | score / q50 guard | 1.617 / 1.226 e013 | <1.72 / <1.751 | >1.804 / >1.751 |

## Smoke test

The original one-epoch CPU smoke passed. The new extracted-interior-join regression test passes and
returns an empty root projection, enabling subplex annotation without changing ordinary training roots.
