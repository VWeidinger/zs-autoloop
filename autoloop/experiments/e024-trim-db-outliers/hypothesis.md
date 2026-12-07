# e024-trim-db-outliers

## Step 1 - where selection fails (subplex step 1)

AP/PO-index model-bias pairs lose 138.06/47.40 s, while JOB/JOB-complex wrong-card loop pairs lose
119.19/224.94 s. Rare tails, rather than wrong-pick counts, dominate all four benchmarks.

## Step 2 - what the model does there (subplex step 2 = step4 code)

E000 compresses JOB/JOB-complex Index Scans near 136 ms across 5--6 decades and underpredicts long
ones 4.4x/4.8x. Such a flat compromise is compatible with conflicting runtime scales in training.

## Step 3 - why: which input or training cause (subplex step 3)

Step 7 T2-d3 offsets put seznam at -0.303 dex and airline at +0.286 dex relative to peers, a 3.88x
span; IMDB is near zero. The trim removes 20,100/152,760 labelled roots (13.2%). For 100 complex
Index Scans, `evidence_for` has 8 T2-d4 twins and no labelled twins before trimming; the trimmed query
tests whether support remains while the opposing label-scale extremes disappear.

## Change

Train the exact e000 model on the 17 default non-IMDB databases excluding both symmetric offset
outliers, seznam and airline. No workload is added, no test score chose the direction, and model code
is unchanged.

## Predicted framework change

| step | quantity (file) | now | predicted | refuted if |
|---|---|---:|---:|---:|
| 1 | total AP+PO-idx decisive regret | 185.46 s | <155 s | >200 s |
| 2 | JOB/JOB-cx long Index-Scan bias | 4.4x/4.8x under | both <4.2x | either >5.5x |
| 3 | T2-d3 offset span / Index T2-d4 twins | 3.88x / 8 of 100 | <=2.12x / >=7 | <5 twins |
| - | score / q50 guard | 1.804 / 1.303 e000 | <1.72 / <1.751 | >1.90 / >1.751 |

## Smoke test

The unchanged baseline code has completed CPU smoke tests in prior rounds. The explicit 17-file
selection expands to existing non-IMDB files only; harness validation checks every path and leakage guard.
