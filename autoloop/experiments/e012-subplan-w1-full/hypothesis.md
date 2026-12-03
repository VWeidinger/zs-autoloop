# e012-subplan-w1-full

## Step 1 - where selection fails (subplex step 1)

The reference loses 138.06 s on AP Index Scan vs Seq Scan and 224.94 s on JOB-complex
loop-vs-Hash choices. E010 weight-1 subtree supervision reduced these to 74.65 s and 165.06 s,
respectively, while improving all seven benchmark ratios and the geometric score by 9.7%. This is
the only round-2 score gain whose named subplex mechanism also moved.

## Step 2 - what the model does there (subplex step 2 = step4 code)

In `e010/.../curve.txt`, the JOB-complex dominant mass fell to 2.7%, but long Index Scans still
compress to slope 0.44 over 113--34,368 ms and long Index Nested Loops remain 5.9x underpredicted.
The replication should preserve the removed floor and the reduced costly-tail regret across seeds.

## Step 3 - why: which input or training cause (subplex step 3)

Only 1.7% of reference T2-d4 training twins are labelled roots; 37.7% have only unlabelled twins
and carry 73.8% of SSE. E010 directly changed the predicted cause: Seq-Scan table-size elasticity
moved from 0.0002 to 0.588, equal to the 0.587 truth (`comparison.csv`).

## Change

Promote the exact optional weight-1 subtree QLoss from e010 to two new seeds and 40 epochs. No new
factor is introduced. The default remains unchanged and the branch contains the tested e003/e010
implementation.

## Predicted framework change

| step | quantity (file) | now | predicted | refuted if |
|---|---|---:|---:|---:|
| 1 | AP Index-vs-Seq / JOB-cx loop-vs-Hash lost s (`summary.json`) | 138.06 / 224.94 ref | <110 / <220 each seed | >140 / >260 either seed |
| 2 | JOB-cx dominant mass / long INL bias (`curve.txt`) | 29.5% / 6.6x ref | <8% / <7x | >15% / >9x |
| 3 | Seq-Scan table-size elasticity (`comparison.csv`) | 0.0002 ref; 0.588 e010 | 0.40--0.80 | <0.25 or >1.0 |
| - | score / IMDB q50 guard | 1.808 / 1.251 | <1.72 / <1.751 each seed | >1.85 or >1.751 |

## Smoke test

One CPU epoch on 8/2 non-IMDB Seznam train/validation plans completed training, checkpointing, and
10-plan prediction (exit 0). Plan loss was 7.48 and weighted subtree loss was 9.08.
