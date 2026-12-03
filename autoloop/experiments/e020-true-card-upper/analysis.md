# e020-true-card-upper: analysis

## Verdict

**Confirmed for the named JOB/JOB-complex mechanism, with the AP bias control refuted:** the
true-card diagnostic scored 1.249 versus 1.808 (-30.9%, 6 better / 0 worse), and the predicted
loop-vs-Hash and long-Index-Scan failures moved strongly, but AP improved 26.9% despite 0% of its
reference decisive nodes having a >10x cardinality error. This is an upper bound, not a deployable
model.

| preregistered quantity | before | after | prediction | result |
|---|---:|---:|---:|---|
| JOB loop-vs-Hash lost seconds | 119.19 | 20.49 | <90 | pass |
| JOB-complex loop-vs-Hash lost seconds | 224.94 | 21.51 | <180 | pass |
| JOB long Index-Scan bias | 4.4x under | fitted post-break bias 1.55x under; old band absent | <3.5x | pass |
| JOB-complex long Index-Scan bias | 4.8x under | fitted post-break bias 1.22x under; old band absent | <3.8x | pass |
| oracle-card SSE removed, all / Merge Join | preregistered 0.6--1.0% / 25--33%; stored reference 1.22% / 32.89% | approximately 0 / 0 | gain concentrated at joins/loops | saturated; pair-specific gain passes |
| AP / PO-index ratio | 1.507 / 1.367 | 1.101 / 1.329 | within 10% | AP control fails; PO-index passes |

Both stages recorded in `stages_status.json` succeeded; the counterfactual artifacts are also present.

## Step 1 - where selection changed

JOB wrong picks fell 82 -> 46. The selected-loop/Hash decisive pairs fell from 33 picks and
119.19 s regret (18 Index Nested Loop vs Hash, 69.67 s; 15 Nested Loop vs Hash, 49.52 s) to 13
picks and 20.49 s (7/12.01 s and 6/8.48 s). Against the reference, 58 statements improved, 15
worsened and 35 stayed the same, for -159.22 selected seconds. Of that gain, reference
Index-Nested-Loop-vs-Hash and Nested-Loop-vs-Hash failures contributed 54.17 and 41.10 s: 95.26 s,
or 60% of the net gain.

JOB-complex wrong picks fell 21 -> 6. Its selected-loop/Hash pairs fell from 12 picks and 224.94 s
regret (3/123.75 s and 9/101.19 s) to 2 Nested-Loop-vs-Hash picks and 21.51 s; no
Index-Nested-Loop-vs-Hash failure remained. The flips were 18 better, 3 worse and 9 same for
-274.25 s. The two reference loop-vs-Hash groups contributed 112.93 + 97.46 = 210.39 s, 77% of
that gain. Median selected-plan error improved from -0.941 to -0.535 dex.

The residual decisive-node `share_card_err_over_1dex` is 65.2% on JOB and 83.3% on JOB-complex,
down from 75.6%/90.5%. This diagnostic still measures the original PostgreSQL estimate error,
not the true-card value consumed by e020, so remaining failures are still enriched for bad PG cards.

| benchmark | reference | e020 | relative | wrong picks, ref -> e020 | verdict |
|---|---:|---:|---:|---:|---|
| JOB-light | 1.077 | 1.021 | -5.2% | 50 -> 34 | better |
| JOB | 2.353 | 1.329 | -43.5% | 82 -> 46 | better |
| JOB-complex | 6.928 | 1.869 | -73.0% | 21 -> 6 | better |
| AP | 1.507 | 1.101 | -26.9% | 95 -> 65 | better |
| AP-aggregate | 1.473 | 1.062 | -27.9% | 86 -> 63 | better |
| PO | 1.186 | 1.206 | +1.7% | 35 -> 33 | same |
| PO-index | 1.367 | 1.329 | -2.7% | 64 -> 40 | better |

IMDB 200k median Q-error is 1.132, below both the 1.251 reference and the 1.751 guard.

## Step 2 - how the model's behaviour changed

On same-seed e000, JOB Index Scans were flat near 136 ms across 0.003--9,749 ms, with the long
271--9,687 ms band 4.36x under. E020 is flat only to 160 ms and then has slope 0.740; its fitted
post-break `bias2_x` is 0.645 (1.55x under), and the old long underprediction band is no longer
detected. The trade-off is a 96.2x overprediction band on 0.006--73.5 ms scans.

JOB-complex Index Scans changed from flat near 136 ms across 0.024--34,368 ms, with the long band
4.80x under, to a break at 57 ms followed by slope 0.247 and `bias2_x=0.822` (1.22x under). Thus the
bias target passed, but a 2.29x slope-compression effect remains across 57--34,368 ms and short scans
are overpredicted 20.9x. True cards fix the costly level error much more than the response slope.

The unexpected AP gain is visible in the curve: e000 flattened above 3,801 ms, whereas e020 has an
all-operator slope of 0.99. AP Index-Scan-vs-Seq-Scan regret fell 138.06 -> 11.13 s, although the
reverse direction rose 5.87 -> 17.52 s. This is a real model/calibration change, not evidence that
AP's reference failures were caused by >10x decisive-node cardinality errors.

## Step 3 - whether the cause moved

The reference oracle-card intervention removed 1.223% of global complex-workload squared log error
and 32.888% for Merge Join, consistent with the preregistered concentration despite the global value
being slightly above its 0.6--1.0% range. For e020 these values are numerically zero
(`6.4e-11` globally, `-2.5e-10` for Merge Join): `PostgresTrueCardDetail` already consumes the true
cardinality, so swapping the unused PG estimate to truth cannot change its predictions. Its
counterfactual PG `est_card(root)` elasticity is likewise exactly zero.

The cause is therefore established by the input and selection changes rather than that saturated
oracle. In `input_gap`, exact distinct inputs rose 52,541 -> 54,643 and runtime in identical-input
groups with >=3x spread fell 5.39% -> 1.60%; the exact-input oracle Q50 improved 1.100 -> 1.088.
At selection time, the reference loop-vs-Hash groups supplied 60%/77% of the JOB/JOB-complex runtime
gain, directly matching the cardinality-error concentration named in the hypothesis.

The change did not generally improve how Zero-Shot uses its inputs: complex-subplan model Q50 at
exact input resolution worsened 2.256 -> 3.194 while the oracle improved. Missing-feature evidence
also remains: JIT is still the top regime marker (15.0% runtime at risk), and derivable hash-spill
risk rose 4.7% -> 8.3%. True cards remove one important selection bottleneck, not the structural,
training-support, JIT or spill gaps.

## Explanation

The JOB gain acted through the named cause. Replacing inaccurate PostgreSQL cardinalities in both
training and evaluation separates plans that previously looked alike, removes most long-scan level
bias, and reverses the expensive loop-over-Hash choices. This yields the largest gains exactly where
reference decisive-node card errors were concentrated: JOB and JOB-complex.

The experiment is not a clean decomposition of all score loss. AP crossed the preregistered >20%
control boundary even though its decisive card-error share was zero. Training on true cards changed
the learned scan calibration globally, giving AP a near-unit slope; the design cannot separate this
training effect from the evaluation-time information advantage. PO remains unchanged, and short
scan plus global complex-subplan calibration worsened. The next-round lesson is to target robust
cardinality use or card-free selectivity, not to treat 1.249 as an attainable candidate score.

## Framework value

The score alone says only that an oracle model is strong. Subplex showed that the gain lands on the
predicted loop-vs-Hash failures (95.26/210.39 s recovered), that long Index-Scan bias rather than
slope is mostly repaired, and that short-scan and general subplan calibration become worse. It also
exposed the failed AP control, preventing the 30.9% score gain from being interpreted wholly as the
cost of PostgreSQL cardinality error.

Subplex falls short for a true-card featurization: step 6 perturbs PG `est_card`, which the model no
longer consumes, so the zero elasticity/oracle effect is tautological and there is no direct
benchmark-level intervention on the actual-card feature. The AP gain also cannot be split into
train-on-true versus test-on-true effects. A feature-schema-aware true-card intervention and
candidate-rank counterfactual are proposed in `SUBPLEX_FEEDBACK.md`.
