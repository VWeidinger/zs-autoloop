# e007-complex-hints: analysis

## Verdict

**Inconclusive.** The score improved from 1.808 to 1.570 (-13.2%) with 6 better / 1 worse
benchmarks against the reference, but the targeted JOB-complex regret, long-subplan bias, and
lookup elasticities all missed their predictions. The gain therefore did not act through the named
cause.

| benchmark | reference | e000 seed-9 | e007 | vs reference |
|---|---:|---:|---:|---|
| JOB-light | 1.077 | 1.160 | 1.202 | worse |
| JOB | 2.353 | 2.065 | 2.302 | better |
| JOB-complex | 6.928 | 6.469 | 6.645 | better |
| AP | 1.507 | 1.728 | 1.030 | better |
| AP-aggregate | 1.473 | 1.642 | 1.076 | better |
| PO | 1.186 | 1.158 | 1.032 | better |
| PO-index | 1.367 | 1.222 | 1.120 | better |

The geometric-mean score also improved 1.804 -> 1.570 (-13.0%) against the like-for-like e000
proxy. IMDB 200k q50 was 1.196 versus 1.251 reference and 1.303 e000, below the 1.751 guard.
The predicted JOB-complex ratio target failed: 6.469 -> 6.645, not <5.8, although it remained
4.1% better than the historical reference.

## Step 1 - where selection changed

The predicted combined `Index Nested Loop vs Hash Join` and `Nested Loop vs Hash Join` regret
worsened from **182.19 to 188.18 s**, missing the <140 s target. It remained below the historical
reference's 224.94 s and did not cross the >200 s refutation threshold. The pair count rose from
8 in e000 to 12, matching the reference count: INL-vs-Hash changed 84.99 -> 138.44 s and
NL-vs-Hash 97.20 -> 49.74 s. Thus one loop alternative improved, but the other lost more.

JOB-complex wrong picks rose 21 -> 22. Diagnoses changed from 10 selected-only underestimates and
11 both-sided errors to 14 and 8; median selected-side error improved slightly -1.445 -> -1.353
dex, while the >10x decisive-cardinality-error share worsened 81.0% -> 86.4%. Against e000, 11
statements changed choice: five became faster, six slower, for **9.55 s net added**. Step 15 saved
58.93 s, but steps 30 and 20 added 37.81 and 28.17 s. Against the historical reference, e007 had
5 better / 5 worse / 20 unchanged statements and saved 15.48 s net.

The overall score gain occurred elsewhere. AP Index-vs-Seq regret collapsed 206.39 -> 4.21 s and
wrong picks 131 -> 44; AP-aggregate's same pair fell 209.59 -> 6.33 s and wrong picks 147 -> 52.
PO wrong picks fell 49 -> 19 and PO-index 51 -> 36. Conversely, relative to e000, JOB-light, JOB,
and JOB-complex ratios worsened by 3.6%, 11.5%, and 2.7%.

## Step 2 - how the model's behaviour changed

The targeted JOB-complex long-subplan underprediction worsened from **5.4x to 5.8x** (552--72,668
ms), missing the <3.5x prediction and crossing the predeclared >5.5x refutation threshold. The
historical reference was worse still at 6.6x, but the added complex roots did not improve the
seed-matched behaviour.

The lookup shape also remained collapsed. The Index-Scan plateau stayed across 0.024--34,368 ms;
its fitted level moved 136 -> 141 ms and slope -0.00 -> 0.02. Its long-runtime bias worsened
4.8x -> 5.6x. The all-operator mass point grew from 11.8% near 129 ms to 13.1% near 102 ms, while
curve mean absolute residual improved only 0.258 -> 0.248 dex. Complex-root labels therefore
changed the prediction scale slightly without teaching the targeted tail response.

## Step 3 - whether the cause moved

| complex-workload counterfactual | e000 | e007 | truth | prediction | result |
|---|---:|---:|---:|---:|---|
| lookup Index Scan est-card elasticity | 0.054 | 0.130 | 0.432 | >0.15 | missed |
| lookup Index Only Scan est-card elasticity | 0.021 | 0.001 | 0.390 | >0.10 | missed |

Index Scan sensitivity increased but remained a 3.3x under-reaction; Index Only Scan moved in the
wrong direction and was effectively ignored. Wrong-sign intervention shares also worsened from
10.3% to 16.3% and 17.3% to 42.3%, respectively. The strict refutation condition (both <0.08) was
not met because Index Scan reached 0.130, but neither predicted threshold passed. The change did
not act through the named restoration of lookup-cardinality response.

## Explanation

Adding non-IMDB complex candidate roots substantially changed rankings, but ordinary root QLoss did
not turn their context into the predicted lookup elasticity. The unchanged plateau, worse tail bias,
and increased loop-vs-Hash regret explain why JOB-complex regressed against e000 despite being
slightly better than the historical reference. This rejects the proposed causal path from
context-matched roots through scan response to loop selection.

The score gain instead came from broad operator-margin changes: expensive AP Index-vs-Seq errors
almost disappeared, and PO/PO-index also improved. Subplex does not tie those changes to the named
Step-3 quantity; they may be learned root/operator offsets or checkpoint variation. Because the
gain exceeds the approximate 5% noise band but its predicted mechanism failed, it is inconclusive
and should not be promoted without replication and a causal target for the AP/PO effect.

## Framework value

The 1.570 score and 6/1 benchmark count suggest a strong win, but subplex showed that the intended
JOB-complex mechanism failed: both elasticity targets missed, the long-node detector crossed its
refutation threshold, and loop-vs-Hash regret rose. It also localized the unexpected benefit to
costly AP/PO decisive pairs rather than uniform calibration. This prevents a false confirmation
based on the aggregate score.

The framework could not provide an after value for labelled-twin coverage from the newly added
workload, nor intervene on the added workload's learned effect at each decisive margin. The existing
e002 proposal in `SUBPLEX_FEEDBACK.md` requests per-run workload-support attribution, and the e001
proposal requests decisive-pair counterfactual margins; together they cover the missing evidence.
