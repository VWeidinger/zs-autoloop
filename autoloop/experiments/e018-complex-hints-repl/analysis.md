# e018-complex-hints-repl: analysis

## Verdict

**Refuted as a replication.** Seed 10 retained a nominal score gain, 1.804 e000 -> 1.680
(-6.9%), and had 5 better / 1 worse / 1 same benchmarks against the historical reference, but AP
regret crossed the predeclared >100 s refutation line and JOB-complex regressed. The failed lookup
response did reproduce, so the remaining score gain is not a confirmed effect of the named cause.

| benchmark | reference | e007 seed 9 | e018 seed 10 | vs reference | vs e007 |
|---|---:|---:|---:|---|---:|
| JOB-light | 1.077 | 1.202 | 1.032 | better | -14.2% |
| JOB | 2.353 | 2.302 | 2.385 | same | +3.6% |
| JOB-complex | 6.928 | 6.645 | 8.037 | worse | +20.9% |
| AP | 1.507 | 1.030 | 1.462 | better | +42.0% |
| AP-aggregate | 1.473 | 1.076 | 1.069 | better | -0.6% |
| PO | 1.186 | 1.032 | 1.036 | better | +0.5% |
| PO-index | 1.367 | 1.120 | 1.181 | better | +5.5% |

The score worsened 1.570 -> 1.680 (+7.0%) from e007 but met the predicted <1.72 bound. IMDB
200k q50 was 1.245, versus 1.196 for e007 and 1.251 for the reference; it passes the 1.751 guard.

## Step 1 - where selection changed

The predicted AP total regret changed **143.95 s reference -> 8.42 s e007 -> 131.14 s e018**,
missing <50 s and crossing the explicit >100 s refutation threshold. Wrong picks rose 44 -> 100
(reference 95). Index-Scan-vs-Seq-Scan regret accounted for 128.81 s, versus 4.21 s in e007 and
138.06 s in the reference. Relative to e007, 128 AP statements changed choice: 36 became faster and
92 slower, adding 122.72 s. Steps 3--8 alone added 68.41 s.

JOB-complex loop-vs-Hash regret changed **224.94 s reference -> 188.18 s e007 -> 201.19 s e018**
(139.78 s Index Nested Loop vs Hash plus 61.41 s Nested Loop vs Hash). This is inside the predicted
140--230 s band for repetition of the failure, but wrong picks rose 22 -> 26 and the benchmark ratio
worsened 6.645 -> 8.037. Of 29 choices changed from e007, 7 became faster, 9 slower and 13 had the
same runtime, adding 75.40 s overall. Steps 28 and 22 added 39.14 and 37.54 s while step 30 saved
37.81 s. Selected-only underestimates rose 14 -> 17, and decisive-node >10x cardinality errors rose
86.4% -> 88.5% (90.5% reference).

## Step 2 - how the model's behaviour changed

The predicted JOB-complex long-subplan bias changed **6.6x under reference -> 5.8x e007 -> 6.3x
e018** over 572--72,668 ms. It therefore met the predicted >4.5x failed-mechanism range and did not
meet the <3.5x refutation condition. The Index-Scan curve remained a six-decade plateau: its fitted
level/slope changed from about 776 ms/0.00 in the reference to 141 ms/0.02 in e007 and 208 ms/-0.01
in e018 over 0.024--34,368 ms. Long Index Scans remained 5.2x under. The all-operator curve residual
worsened 0.248 -> 0.272 dex from e007, while its dominant mass moved from 13.1% at 102 ms to 6.0% at
204 ms. The scale changed across seeds; the missing runtime response did not.

## Step 3 - whether the cause moved

| lookup est-card causal elasticity | historical reference | e000 | e007 | e018 | truth | prediction |
|---|---:|---:|---:|---:|---:|---|
| Index Scan | -0.001 | 0.054 | 0.130 | -0.00002 | 0.432 | <0.20 |
| Index Only Scan | 0.000 | 0.021 | 0.001 | 0.00008 | 0.390 | <0.10 |

Both e018 elasticities are effectively zero and meet the prediction that e007's failed mechanism
would repeat; neither approaches the >0.30/>0.20 refutation thresholds. Wrong-sign intervention
shares also rose from 16.3%/42.3% in e007 to 52.0%/46.0%. Complex candidate roots therefore did not
teach the lookup-cardinality response, and the score did not move through the cause named in Step 3.

Both new gap stages completed. Against the decoded real input, exact-input model q50 worsened from
2.256 in e000 to 3.193 in e018 while the leave-one-out oracle stayed 1.100; the model is far from the
information limit. `feature_gap.txt` identifies JIT as a regime marker (`jit_present` runtime at risk
0.157; `jit_total_ms` 0.103), not the cause, and hash spill as derivable (0.071). These residual gaps
do not explain the seed-dependent AP reversal or restore the missing elasticity.

## Explanation

The exact training recipe changes ranking offsets substantially across seeds without learning the
intended response. Seed 9 happened to put AP close to optimal, but seed 10 restored nearly all of the
historical AP tail and made JOB-complex worse than the reference. The persistent plateau, 6.3x long
tail and zero causal lookup elasticities explain why adding complex roots cannot be credited with a
context-safe scan/loop fix.

AP-aggregate and PO remained strong in both seeds, and e018 improved JOB-light enough to retain a
1.680 aggregate score. Those effects are broad margin/checkpoint effects rather than the predicted
cardinality mechanism. The explicit AP refutation threshold and the 7.0% cross-seed score spread rule
out promotion of complex roots alone.

## Framework value

The score alone would call both seeds wins over e000. Subplex showed instead that the largest e007
benefit was not reproducible, localized e018's regressions to AP Index-vs-Seq and JOB-complex
loop-vs-Hash choices, and verified that the causal lookup response collapsed to zero. The decoded-input
oracle further showed that this is chiefly a model/training-use gap, not an input-resolution ceiling.

Subplex still emits flips only against the fixed historical reference, so the parent-seed flip counts
had to be reconstructed from candidate predictions; the existing e006 feedback already requests a
`--compare-model` report. It also cannot give per-run labelled-support attribution for the added roots,
which is already covered by the e002 feedback proposal. No new framework output was missing or failed.
