# e011-index-cond: analysis

## Verdict

**Inconclusive.** The score improved from 1.808 to 1.546 (-14.5%) with 7 better / 0 worse
benchmarks against the reference, and the Step-1 and Step-2 targets moved, but the predicted lookup
est-card elasticities did not. The gain therefore cannot be attributed to the named Step-3 cause.

## Step 1 - where selection changed

The same-seed proxy comparison is e000; the historical reference is included because e011 has no
formal parent.

| benchmark | reference | e000 | e011 | verdict vs reference |
|---|---:|---:|---:|---|
| JOB-light | 1.077 | 1.160 | 1.043 | better |
| JOB | 2.353 | 2.065 | 1.890 | better |
| JOB-complex | 6.928 | 6.469 | 5.440 | better |
| AP | 1.507 | 1.728 | 1.168 | better |
| AP-aggregate | 1.473 | 1.642 | 1.133 | better |
| PO | 1.186 | 1.158 | 1.109 | better |
| PO-index | 1.367 | 1.222 | 1.339 | better |

The predicted AP Index-Scan-vs-Seq-Scan regret fell from 206.39 s in e000 (138.06 s in the
reference) to **39.53 s**, passing the <140 s prediction. AP wrong picks fell 131 -> 98, although
that remains slightly above the reference's 95. The dominant diagnosis changed from 51 selected-plan
underestimates in e000 to 92 optimal-plan overestimates in e011; median selected/optimal decisive-node
errors moved from -0.078/+0.176 dex to +0.183/+0.427 dex. Thus the model changed which side it
miscalibrated, rather than becoming uniformly accurate.

Against the reference, AP had 69 better, 72 worse and 81 unchanged statements, but saved 96.19 s
net. The ratio gain is therefore a costly-tail gain rather than a higher statement win rate. The
same Index-vs-Seq regret fell from 209.59 to 38.26 s on AP-aggregate. JOB wrong picks fell 90 -> 70
and JOB-complex 21 -> 19 versus e000; Index-Nested-Loop-vs-Hash regret fell 62.71 -> 49.68 s on JOB
and 84.99 -> 67.31 s on JOB-complex. PO-index lost much of e000's gain (1.222 -> 1.339), with
Merge-vs-Hash regret rising 9.69 -> 39.57 s, though it remains 2.0% better than the reference ratio.

## Step 2 - how the model's behaviour changed

In e000, the JOB curve reported Index Scans systematically underpredicted by 4.4x from 271 to
9,687 ms (214 nodes, 54.6% runtime share). E011 emitted no qualifying long-runtime Index-Scan
underprediction band; the detector requires a >=2x fitted bias with >=85% misses in one direction.
This nominally passes the predicted <3.2x target.

It did **not** fix the underlying response curve. The Index-Scan plateau remained over the same
0.003--9,749 ms range, its fitted level changed only 136 -> 134 ms, its slope -0.00 -> 0.02, and its
plateau effect worsened 13.2x -> 16.8x. The 129 ms mass shrank from 31.9% to 21.9%. Across all
operators, long nodes were still underpredicted 3.2x; Index-Nested-Loop long-runtime bias improved
from 8.8x to 6.3x. The targeted detector disappeared because fewer tail nodes missed consistently,
not because lookup scans acquired the correct runtime shape.

## Step 3 - whether the cause moved

| complex-workload counterfactual | e000 | e011 | truth | prediction | result |
|---|---:|---:|---:|---:|---|
| lookup Index Scan est-card elasticity | 0.054 | 0.085 | 0.432 | >0.15 | missed |
| lookup Index Only Scan est-card elasticity | 0.021 | 0.012 | 0.390 | >0.08 | missed |

Index Scan sensitivity rose by only 0.031 and remained a 5.1x under-reaction; Index Only Scan moved
in the wrong direction and remained effectively ignored. The strict predeclared refutation condition
(both <0.06) was not met because Index Scan reached 0.085, but neither predicted causal threshold was
met. Step 3 has no intervention that toggles the newly exposed `is_index_cond` role itself, so it
cannot distinguish a learned categorical offset from checkpoint variation or another correlated
response.

## Explanation

The feature changed rankings substantially and removed costly AP and loop-tail choices, producing a
gain well beyond the approximate 5% noise band. It did not act through the proposed mechanism of
making lookup-scan estimates respond correctly to cardinality: both lookup elasticity targets failed,
and the six-decade Index-Scan plateau persisted. A plausible alternative is a direct condition-role
offset that moves rank margins without learning runtime scaling, but the available counterfactuals do
not test that feature. Consequently the score, AP regret and detector gains are real observations,
but the causal hypothesis is inconclusive and needs replication before promotion.

The IMDB 200k median q-error is 1.268 versus 1.251 for the reference, below the 1.751 guard. The AP
ratio target also passed (1.728 -> 1.168, predicted <1.45). Remaining failures include the flat lookup
curve, 6.3x long Index-Nested-Loop underprediction, and the PO-index regression relative to e000.

## Framework value

Subplex showed what the 7/0 score hid: AP gained by removing expensive tails despite 72 statement
regressions and nearly unchanged wrong-pick count versus the reference; the declared elasticity cause
did not move enough; and the lookup plateau remains. That prevents a false confirmation based on the
score alone. The framework fell short because Step 3 cannot toggle `is_index_cond` or report its
effect on decisive rank margins. A feature-aware categorical intervention is proposed in
`SUBPLEX_FEEDBACK.md`.
