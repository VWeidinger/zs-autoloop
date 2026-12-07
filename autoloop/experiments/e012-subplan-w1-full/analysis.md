# e012-subplan-w1-full: analysis

## Verdict

**Refuted as a full-run promotion:** both seeds reproduced the predicted curve and elasticity changes,
but neither met the score target, both lost AP and AP-aggregate, and seed 11 crossed the JOB-complex
regret and score refutation thresholds. Seed 10 won 2 / lost 2 benchmarks and seed 11 won 3 / lost
3; the mean won 2 / lost 3 against the pp3 reference.

| benchmark | reference | e010 parent | seed 10 | seed 11 | mean vs reference |
|---|---:|---:|---:|---:|---|
| JOB-light | 1.077 | 1.042 | 1.044 | 1.052 | 1.048, better |
| JOB | 2.353 | 2.126 | 2.144 | 2.187 | 2.165, better |
| JOB-complex | 6.928 | 6.077 | 7.043 | 8.899 | 7.971, worse |
| AP | 1.507 | 1.267 | 1.623 | 1.615 | 1.619, worse |
| AP-aggregate | 1.473 | 1.338 | 1.667 | 1.667 | 1.667, worse |
| PO | 1.186 | 1.070 | 1.175 | 1.195 | 1.185, same |
| PO-index | 1.367 | 1.268 | 1.377 | 1.315 | 1.346, same |

The scores were **1.831 / 1.891** (mean 1.861), missing the predicted <1.72 per seed and
worse than the 1.808 reference and 1.633 parent; seed 11 also crossed the >1.85 refutation line.
IMDB 200k q50 was 1.220 / 1.217, below the 1.751 guard in both seeds.

## Step 1 - where selection changed

The AP `Index Scan vs Seq Scan` regret was 138.06 s in the reference and 74.65 s in e010, but
rose to **173.66 / 174.49 s**. Both seeds therefore missed <110 s and crossed the >140 s
refutation threshold. AP wrong picks were 95 reference / 116 parent / **125 / 118**. Relative to
the reference, 56 / 57 statements improved and 86 / 80 worsened, adding a net 33.07 / 30.56 s.
Selected-plan underestimation accounted for 80 / 71 wrong picks, compared with 63 in e010; the
median selected-side error also worsened from -0.121 dex to -0.220 / -0.154 dex. The AP regression
is therefore the return of costly underestimated Index Scans, not merely more harmless ties.

For JOB-complex, combined `Index Nested Loop vs Hash Join` and `Nested Loop vs Hash Join` regret
was 224.94 s in the reference and 165.06 s in e010. Seed 10 reached **200.85 s**, meeting <220 s,
whereas seed 11 reached **321.97 s**, crossing >260 s. Wrong picks were 21 reference / 20 parent /
**21 / 27**. Seed 10 changed eight statements for the better and seven for the worse, adding
6.05 s net; seed 11 improved four and worsened eight, adding 106.62 s. In seed 11, steps 28 and 26
alone added 39.14 and 34.74 s, and `Index Nested Loop vs Hash Join` regret rose from 90.43 s in
e010 to 215.54 s. Its 88.9% decisive-node >10x cardinality-error share shows that subtree labels
did not make the remaining loop tail robust to optimizer cardinality errors.

## Step 2 - how the model's behaviour changed

The reference JOB-complex dominant mass was 29.5% near 741 ms and e010 reduced it to 2.7% near
2,818 ms. The full seeds had **4.1% near 1.0 ms / 2.7% near 14.1 ms**, meeting the predicted <8%
and staying below the >15% refutation line. The reference long Index-Nested-Loop bias was 6.6x
under and e010 was 5.9x; the seeds were **5.6x / 5.9x under**, also meeting <7x and avoiding >9x.
Thus both prespecified Step-2 quantities replicated, although the residual mass moved to very low
predictions rather than disappearing.

The passing aggregate curve targets did not protect selection tails. Seed 10's JOB-complex curve
still underpredicted long Nested Loops by 8.4x, and seed 11 flattened Index Nested Loops around
1,778 ms over 2,079--72,668 ms. On AP, e010's curve residual was 0.123 dex; it worsened to
0.171 / 0.132 dex, with seed 10 underpredicting long Index Scans by 2.1x and seed 11 becoming
nearly flat above 4,144 ms. Those local failures match the Step-1 AP and seed-11 loop regressions.

## Step 3 - whether the cause moved

The change did act through the named missing-subplan-supervision cause. Seq-Scan table-size
elasticity was 0.0002 in the reference and 0.588 in e010, against 0.587 true. It remained
**0.448 / 0.525** in the two full seeds: both are inside the predicted 0.40--0.80 interval and far
from the <0.25 or >1.0 refutation bounds. Wrong-sign intervention shares were only 0% / 1%.
With unchanged inputs and direct interior-node labels, this is a replicated causal effect of subtree
supervision, but it is not sufficient for stable plan selection.

## Explanation

Weight-1 subtree supervision reproducibly restores Seq-Scan size response and suppresses the large
JOB-complex prediction mass. It did not reproduce the proxy's decisive-regret improvement: both
new seeds again underestimated expensive AP Index Scans, and one seed severely underestimated
cardinality-miss Index Nested Loops. Consequently AP and AP-aggregate lost in both runs,
JOB-complex varied from nearly reference-level to 28.5% worse, and every mean benchmark ratio was
worse than e010 despite the preserved mechanism.

The score loss therefore does not refute the supervision mechanism itself; it refutes the claim
that this mechanism alone is a robust promotion. The aggregate mass, bias, and Seq-Scan elasticity
targets were too weak to constrain the rare decisive tails. Do not promote or combine weight 1 on
the strength of e010: the next round should target context/cardinality robustness and require
cross-seed decisive regret, not merely global curve shape.

## Framework value

The mean score alone would label e012 worse and hide that the intended supervision pathway
replicated in both seeds. Subplex separated that real causal change from the failed outcome: the
floor share, long-INL bias, and Seq-Scan elasticity all passed, while decisive-pair analysis located
the failure in expensive AP Index Scans and a seed-specific loop tail. It also showed that wrong-pick
counts and global curve summaries are inadequate proxies for regret.

All prespecified quantities were available. Subplex still cannot link an individual decisive flip
to its causal elasticity intervention, so the Step-3-to-Step-1 link remains aggregate; the existing
decisive-pair counterfactual proposal in `SUBPLEX_FEEDBACK.md` already covers this limitation.
