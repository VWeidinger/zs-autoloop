# e034-complex-data: analysis

## Verdict
Refuted: adding complex roots taught the unseen filter-operator costs but did not make them selection-limiting; JOB/JOB-complex worsened 30.6%/15.0% versus e000 instead of improving by >10%, and the run was 1 better / 3 worse / 3 same against the fixed Zero-Shot reference.

## Step 1 - where selection changed
The registered thresholds were JOB <1.858 and JOB-complex <5.822 (10% below e000's 2.065/6.469). The after-values were 2.696/7.438. All ratios are selected/optimal runtime:

| benchmark | e000 | e034 | fixed reference | verdict vs reference |
|---|---:|---:|---:|---|
| JOB-light | 1.160 | 1.086 | 1.077 | same |
| JOB | 2.065 | 2.696 | 2.353 | worse |
| JOB-complex | 6.469 | 7.438 | 6.928 | worse |
| AP | 1.728 | 1.367 | 1.507 | better |
| AP-aggregate | 1.642 | 1.462 | 1.473 | same |
| PO | 1.158 | 2.927 | 1.186 | worse |
| PO-index | 1.222 | 1.355 | 1.367 | same |

JOB wrong picks fell 90 -> 81, but selected time rose 320.77 -> 418.89 s. Loop-vs-Hash regret fell only 108.46 -> 98.16 s, while Index-Nested-Loop-vs-Nested-Loop rose 22.12 -> 45.64 s, Nested-Loop-vs-Index-Nested-Loop reached 43.58 s, and Index-vs-Seq rose 5.85 -> 33.66 s. JOB-complex wrong picks rose 21 -> 23 and loop-vs-Hash regret rose 182.19 -> 241.17 s; decisive nodes with >10x card error rose 81.0% -> 91.3%.

The side effects were larger than the filter target. AP wrong picks fell 131 -> 74 and Index-vs-Seq regret 206.39 -> 102.43 s. Conversely, PO wrong picks fell 49 -> 34 but two costly `cast_info` choices made Index-Nested-Loop-vs-Hash regret explode 3.95 -> 466.24 s; this pair has 0% >10x decisive-card error. Score worsened 1.804 -> 2.087 (+15.7%), behind PostgreSQL 1.616 and SUMO 1.476.

## Step 2 - how the model's behaviour changed
On the benchmark subplans, the hard-join response became more compressed. JOB's long-runtime slope fell 0.46 -> 0.34; its Index-Scan plateau remained across 0.003--9,749 ms (slope -0.00 -> 0.02) and long-scan bias worsened 4.4x -> 4.9x under. JOB-complex's long-runtime slope fell 0.40 -> 0.26; its Index-Scan plateau still covered 0.024--34,368 ms (slope -0.00 -> 0.02), while the all-operator long bias stayed 5.4x under. E020 with true cards reaches 0.72 for the JOB-complex long slope and 0.25 for long Index Scans, so complex roots did not reproduce the cardinality mechanism.

On the closer-to-training IMDB complex subplans, curve L1 improved only 0.219 -> 0.209 dex, while the low-runtime plateau extended from 99.7 to 239 ms. This small in-distribution calibration gain therefore did not transfer to the benchmark ranking tails.

## Step 3 - whether the cause moved
The data gap was real: `workload_200k_s1` contains no LIKE, IN, or IS NULL, while the added complex workload contains LIKE in 24% and IN in 29% of queries with the same 16% >10x join-cardinality-error rate. The filter stage shows that training acted on this gap. E000/e020 price LIKE at about 4--6 ns/row; e034 moved to 22.4 ns/row versus 30.4 measured (NOT LIKE 31.1 versus 38.3). It over-corrected IN to 19.0 versus 6.47 measured, and IS (NOT) NULL remained indistinguishable from zero.

Those learned costs were not the cause of better ranking. In matched errors, LIKE has q50 1.51 both with and without the operator, IN is 1.51 versus 1.55, and IS NULL is worse at 1.75 versus 1.63. Against the decoded input, exact-input model q50 worsened 2.256 -> 2.510 while the oracle stayed 1.100; filter `n_distinct` response also fell 0.054 -> 0.046 dex/SD versus 0.445 true. Thus the operator-price gap moved, but selectivity/cardinality use and hard-join ordering did not. All step-3 stages completed after the rerun; the raw `Filter` residual partial R2 stayed only 0.012 -> 0.012.

The IMDB 200k q50 is 1.234, 0.986x the 1.251 reference and below the 1.751 guard. Accuracy passed while selection degraded, consistent with the tail diagnosis.

## Explanation
Complex roots taught Zero-Shot realistic LIKE/NOT-LIKE unit costs, confirming that the missing training support was measurable. Predicates are largely shared by every candidate of a SQL statement, however, so correcting their common cost barely changes plan margins. The added roots instead changed unrelated operator margins: AP improved, but the already compressed JOB/JOB-complex scan/loop curves worsened and PO acquired two catastrophic no-cardinality-error Index-Nested-Loop tails. The change therefore acted on the named local filter cause but not on a cause of the requested selection gain. Do not promote complex roots alone; target estimated-card robustness and rare operator tails directly.

## Framework value
The score alone says only that e034 is worse. Subplex showed that (1) the intended filter costs were in fact learned, (2) fewer JOB and PO wrong picks hid much larger tail regret, (3) the hard-join curves compressed rather than approaching e020, and (4) the PO collapse was a model-bias tail with correct cardinalities, not the filter/cardinality mechanism. No required framework output was missing after the input-gap rerun. Its remaining limit is seed stability: filter-check, curve, and flip evidence explain this checkpoint but cannot determine whether the unrelated PO tail repeats without another seed.
