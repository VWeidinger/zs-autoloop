# e015-subplan-w2: analysis

## Verdict

**Refuted as a dose improvement:** weight 2 worsened the score by 6.8% against weight 1, missed
the score and lookup-elasticity predictions, and won 4 / lost 3 benchmarks against the pp3
reference. It did improve the targeted JOB-complex tail, but not through the complete cause named
in Step 3.

| benchmark | reference | e010 weight 1 | e015 weight 2 | vs reference | vs e010 |
|---|---:|---:|---:|---:|---:|
| JOB-light | 1.077 | 1.042 | 1.216 | +13.0%, worse | +16.7% |
| JOB | 2.353 | 2.126 | 2.221 | -5.6%, better | +4.5% |
| JOB-complex | 6.928 | 6.077 | 4.604 | -33.6%, better | -24.2% |
| AP | 1.507 | 1.267 | 1.739 | +15.4%, worse | +37.2% |
| AP-aggregate | 1.473 | 1.338 | 1.667 | +13.2%, worse | +24.5% |
| PO | 1.186 | 1.070 | 1.058 | -10.8%, better | -1.1% |
| PO-index | 1.367 | 1.268 | 1.284 | -6.1%, better | +1.2% |

The geometric-mean score was **1.743**, missing the <1.72 prediction. This is 3.6% better than
the 1.808 reference, within the stated ~5% noise band, but 6.8% worse than e010's 1.633. IMDB
200k q50 was 1.246 versus 1.251 reference, below the 1.751 guard.

## Step 1 - where selection changed

The predicted JOB loop-vs-Hash regret (`Index Nested Loop vs Hash Join` plus `Nested Loop vs Hash
Join`) rose from **90.76 to 117.20 s**. It missed the <90 s target, although it stayed just below
the >120 s refutation threshold and the historical reference's 119.19 s. The pair count stayed at
28 and wrong picks changed only 78 -> 77. Optimal-only overestimation rose 48 -> 57 while
both-sided errors fell 14 -> 7; the decisive-node >10x-cardinality-error share rose 74.4% ->
77.9%. Against the reference, the flip balance weakened from 42 better / 29 worse, net -35.36 s,
to 39 better / 31 worse, net -20.65 s.

JOB-complex loop-vs-Hash regret fell from **165.06 to 90.55 s**, meeting the <160 s prediction
and beating the 224.94 s historical reference. The nine pair instances were unchanged, but
`Index Nested Loop vs Hash Join` fell 90.43 -> 54.59 s and `Nested Loop vs Hash Join` fell
74.63 -> 35.96 s. Wrong picks stayed at 20, median selected-side error improved -0.663 ->
-0.522 dex, and the >10x-cardinality-error share fell 85% -> 80%. Against the reference, flips
improved from 6 better / 6 worse, net -46.28 s, to 7 better / 5 worse, net -126.09 s. In
particular, steps 22 and 26 changed from unchanged / +34.74 s worse under e010 to -37.54 /
-2.24 s better under e015, together explaining 74.51 s of the e010-relative gain.

## Step 2 - how the model's behaviour changed

The two predicted quantities split. The all-Index-Scan long-runtime slope collapsed from **0.444**
over 113--34,368 ms to **0.105** over 0.204--34,368 ms: nearly the whole range became a ~141 ms
plateau. This missed the >0.50 target and crossed the <0.35 refutation threshold. The historical
reference was even flatter at ~776 ms, but weight 2 clearly regressed from weight 1. Index-Scan
curve residual rose 0.535 -> 0.636 dex and spread widened 3.3x -> 4.2x.

Conversely, long Index-Nested-Loop bias improved from **5.90x to 4.67x underprediction** over
approximately 6.2--72.7 s, meeting the <4.8x target. Its high-runtime plateau moved only from
~2,989 ms above 1,529 ms to ~3,140 ms above 2,102 ms. The full JOB-complex curve residual also
worsened 0.518 -> 0.548 dex, so the useful loop-tail correction came with broader scan collapse.

## Step 3 - whether the cause moved

The preregistered coupled loops+card elasticity did not strengthen as predicted. On lookup
Index Scans it moved only **0.060 -> 0.080**, missing >0.12; on lookup Index-Only Scans it moved
**0.207 -> 0.203**, missing >0.25 and moving in the wrong direction. Neither crossed its refutation
threshold, but both remain far below the true 0.569 / 0.615 response. Wrong-sign shares improved
21.7% -> 6.3% and 2.7% -> 1.0%, yet the response magnitude remained weak.

Thus the change did not act through the complete cause named in Step 3. The long-loop bias and two
JOB-complex tail choices improved, but the expected lookup response did not; the Index-Scan curve
instead became less responsive.

## Explanation

Doubling subtree-loss weight was not a monotone improvement over weight 1. It lifted enough
high-runtime loop predictions to fix the costly JOB-complex steps 22 and 26 and reduce the long-INL
bias, producing the large JOB-complex gain. But it did not teach the predicted loops+card
elasticity and flattened Index Scans across five decades. The nominal reference-score gain is
therefore not confirmation of the hypothesis.

The side effects are costly tails rather than merely more mistakes. AP wrong picks rose 116 -> 136
and Index-vs-Seq regret rose 74.65 -> 205.76 s; AP-aggregate Index-vs-Seq regret rose 90.61 ->
217.77 s. JOB-light wrong picks were nearly unchanged, 40 -> 39, but one `Nested Loop vs Nested
Loop` choice lost 167.54 s. These tails explain why the large JOB-complex win did not survive the
geometric mean. Retain weight 1 pending its seed replication; do not promote weight 2.

## Framework value

The score alone presents a modest 1.743 result. Subplex showed that it combines a 24.2%
JOB-complex gain over e010 with 37.2% AP and 24.5% AP-aggregate regressions, and that the apparent
loop improvement came from two tail flips while the named lookup elasticity missed. It also exposed
the new five-decade Index-Scan plateau and the single JOB-light tail, which benchmark-level ratios
cannot distinguish from broad degradation.

The remaining limitation is comparator-relative attribution: `flips_*.csv` compares each model only
with the historical reference, so the e010 -> e015 statement changes must be reconstructed from two
reports. The existing e006 proposal in `SUBPLEX_FEEDBACK.md` already requests a comparator-aware
flip and decisive-pair report; no duplicate proposal is needed.
