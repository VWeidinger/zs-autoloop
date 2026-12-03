# e015-subplan-w2

## Step 1 - where selection fails (subplex step 1)

E010 weight 1 leaves 90.76 s of JOB and 165.06 s of JOB-complex loop-vs-Hash regret. Those nodes
still have 74.4% and 85.0% cardinality errors over 10x, so the remaining costly tail is the clearest
place where stronger subtree supervision might buy ranking signal.

## Step 2 - what the model does there (subplex step 2 = step4 code)

On E010 JOB-complex, long Index Scans compress to slope 0.44 over 113--34,368 ms; Index Nested Loops
from 6,323--72,635 ms are 5.9x underpredicted and nearly plateau at ~3,000 ms. Weight 2 tests whether
the response can be strengthened before the harmful weight-10 regime seen in e003.

## Step 3 - why: which input or training cause (subplex step 3)

E010 lookup Index/Index-Only response to the coupled loops+card intervention is only 0.060/0.207
versus 0.569/0.615 true (`comparison.csv`). Subtree labels contain this non-IMDB runtime signal;
weight 2 should increase its use, while weight 10 previously over-weighted context-free labels.

## Change

Use the tested optional subtree-runtime loss at weight 2.0. This changes only the dose relative to
e010, remains below the refuted weight 10, and leaves the default off.

## Predicted framework change

| step | quantity (file) | now | predicted | refuted if |
|---|---|---:|---:|---:|
| 1 | JOB / JOB-cx loop-vs-Hash lost s | 90.76 / 165.06 e010 | <90 / <160 | >120 / >230 |
| 2 | JOB-cx Index-Scan slope / long-INL bias | 0.44 / 5.9x e010 | >0.50 / <4.8x | <0.35 / >7x |
| 3 | lookup Index / IOS loops+card elasticity | 0.060 / 0.207 e010 | >0.12 / >0.25 | <0.05 / <0.15 |
| - | score / IMDB q50 guard | 1.808 / 1.251 | <1.72 / <1.751 | >1.90 / >1.751 |

## Smoke test

One CPU epoch on 8/2 non-IMDB Seznam train/validation plans completed training, checkpointing, and
10-plan prediction (exit 0). Plan loss was 7.48 and weighted subtree loss was 18.17.
