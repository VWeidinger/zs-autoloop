# e018-complex-hints-repl

## Step 1 - where selection fails (subplex step 1)

Reference JOB-complex loses 224.94 s on loop-vs-Hash and 90.5% of decisive nodes have >10x card
error. E007 scored 1.570, but its loop-vs-Hash regret was 188.18 s versus 182.19 s for e000; AP lost
only 8.43 s and supplied the unexpected gain.

## Step 2 - what the model does there (subplex step 2 = step4 code)

E000 long JOB-complex subplans are 5.4x low and Index Scans plateau near 136 ms over
0.024--34,368 ms. E007 worsened the long-subplan bias to 5.8x while collapsing AP regret.

## Step 3 - why: which input or training cause (subplex step 3)

Only 1.7% of complex T2-d4 twins are labelled. Adding complex candidate roots changed ranking
margins but lookup Index/IOS elasticity reached only 0.130/0.001 versus 0.432/0.390 true, so it did
not teach the intended cardinality response.

## Change

Exact seed-10 replication of e007: default roots plus non-IMDB full complex-QO roots, unchanged
plain Zero-Shot architecture on `agent/e018-complex-hints-repl`.

## Predicted framework change

| step | quantity (file) | now | predicted | refuted if |
|---|---|---:|---:|---:|
| 1 | AP / JOB-cx loop-vs-Hash lost s | 8.43 / 188.18 e007 | <50 / 140--230 | AP >100 |
| 2 | JOB-cx long-subplan underprediction | 5.8x e007 | >4.5x (failed mechanism repeats) | <3.5x |
| 3 | lookup Index/IOS est-card elasticity | 0.130/0.001 e007 | <0.20/<0.10 | >0.30/>0.20 |
| - | score / q50 guard | 1.570 / 1.196 e007 | <1.72 / <1.751 | >1.804 / >1.751 |

## Smoke test

The exact e007 recipe previously completed one CPU epoch on 798 valid non-IMDB complex candidates,
including validation, checkpointing, and prediction. This run changes only the seed.
