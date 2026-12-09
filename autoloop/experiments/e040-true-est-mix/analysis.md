# e040-true-est-mix: analysis

## Verdict

**Refuted.** The true-card two-seed mean is 1.343 and wins 5/2 benchmarks against the historical
PostgreSQL-card Zero-Shot reference, but that is not the deployment track. With PostgreSQL cards the
scores are 1.619/1.758 (mean 1.689), crossing the preregistered >1.68 refutation line and worsening
the fixed true-card-trained mean of 1.605. The named curve response also moves in the wrong direction.

The true-card benchmark ratios are:

| benchmark | reference | e020/e036 mean | mix s9 / s10 | mix mean verdict |
|---|---:|---:|---:|---|
| JOB-light | 1.077 | 1.017 | 1.051 / 1.024 | 1.037, better |
| JOB | 2.353 | 1.335 | 1.552 / 1.606 | 1.579, better |
| JOB-complex | 6.928 | 1.739 | 1.516 / 1.778 | 1.647, better |
| AP | 1.507 | 1.140 | 1.067 / 1.101 | 1.084, better |
| AP-aggregate | 1.473 | 1.063 | 1.216 / 1.481 | 1.349, better |
| PO | 1.186 | 1.369 | 1.293 / 1.507 | 1.400, worse |
| PO-index | 1.367 | 1.381 | 1.349 / 1.519 | 1.434, worse |

Against the two fixed-order true-card seeds, the true-card score itself worsens from 1.271 to 1.343
(+5.7%). The deployable-card results below are kept separate from this oracle-input score.

## Step 1 - where selection changed

The registered PostgreSQL-card score changes from 1.603/1.606 for e020/e036 to **1.619/1.758**;
its mean worsens 5.2% to 1.689 instead of reaching <1.56. PostgreSQL-card JOB score changes from
3.93/3.572 to **3.651/4.481** (mean 4.066, target <3.5). JOB-complex is the one deployable gain:
7.26/6.947 becomes **5.932/7.692**, improving the mean from 7.104 to 6.812, but missing <6.5 and
remaining seed-dependent. PostgreSQL-card ratios for s9/s10 are JOB-light 1.193/1.019, JOB
2.248/2.611, JOB-complex 5.932/7.692, AP 1.069/1.101, AP-aggregate 1.216/1.481, PO 1.103/1.166,
and PO-index 1.279/1.336.

The MCV-corrected score is **1.474/1.585** (mean 1.530), versus 1.443/1.413 before (mean 1.428).
It misses the <=1.50 retention target, although its mean stays below the >1.58 refutation line.

The standard Step-1 reports, which use true cards, show that the diagnosed failures were not removed.
JOB wrong picks rise from 46/49 to 79/78, while loop-vs-Hash loss rises from 20.49/36.27 s to
77.71/62.95 s. JOB-complex wrong picks rise from 6/6 to 17/17 and loop-vs-Hash loss from
21.51/22.95 s to 55.19/45.35 s. The decisive-node >10x-card-error shares remain high at
64.6/69.2% on JOB and 76.5/76.5% on JOB-complex. Thus the favorable true-card aggregate ratios do
not correspond to fewer cardinality-sensitive Step-1 failures.

## Step 2 - how the model's behaviour changed

The registered JOB-complex Index-Scan global slope/mass was 0.049/9.5% for e020 and 0.026/14.0%
for e036. The mix produces **0.020/22.2%** and **0.013/26.1%**. Both seeds miss the predicted
>0.05 slope and <15% mass: coherent endpoint exposure makes the dominant mass larger and the global
response flatter. The literal refutation conjunction (slope <=0 and mass >20%) does not fire because
both fitted slopes are slightly positive, but the predicted framework movement is absent.

Curve L1 improves from 0.268/0.256 dex to 0.198/0.083 dex. This is global calibration, not the
registered cardinality response: seed 9 is flat to 242 ms before a 0.319 post-break slope, and seed
10 remains nearly flat with a 0.013 global slope.

## Step 3 - whether the cause moved

For seed 9, exact-input model/oracle q50 changes from **2.234/1.088** in e036 to
**2.357/1.100**. This is within the predicted model <2.6 bound and leaves the oracle essentially
unchanged, but the model-use gap worsens rather than improves. The runtime share in identical-input
groups with >=3x spread also rises from 1.6% to 3.6%.

The model's decoded response to `est_card` increases only from 0.285 to 0.320 dex/SD while truth is
1.159; subplex still labels the input ignored (response ratio 0.276). The missing-feature scan is
also unchanged in kind: `jit_present` remains the leading regime marker and its runtime at risk moves
0.1511 to 0.1550; derivable hash-spill risk moves 0.0550 to 0.0685. All registered seed-9 Step-3
stages succeeded. Under the proxy policy seed 10 has Steps 1-2 but no causal artifacts.

The change therefore did not act through the named cause. Exposure to both card endpoints neither
improved exact-input model use nor sharpened the true-card Index-Scan response, even though one seed's
PostgreSQL-card JOB-complex choices improved.

The IMDB 200k q50 guard passes at 1.177/1.188, below the 1.751 limit.

## Explanation

A per-plan 50/50 choice teaches two coherent endpoint distributions, but it does not constrain the
model between them or force stable selected-versus-optimal margins. It buys a modest mean
PostgreSQL-card JOB-complex gain, while JOB worsens and seed 10 loses that JOB-complex gain. The
larger Index-Scan mass and nearly unchanged cardinality elasticity explain why the deployment gap
does not close consistently. MCV retention also worsens, so the effect is not robust to the improved
cardinality regime.

Do not promote or combine the binary mix. Keep fixed-order true-card training as the base; a future
card-robustness intervention must directly improve the decoded cardinality response and decisive
rank margins rather than merely sample the two endpoints.

## Framework value

The 1.343 true-card score and 5/2 benchmark count alone make the mix look successful. Subplex's
card injection shows that the deployable score is 1.689 and crosses the registered refutation line;
the curve shows more mass and less response; the decoded-input report shows no improvement in model
use. It also isolates the limited positive result: PostgreSQL-card JOB-complex improves by 4.1% in
the mean, but not consistently across seeds.

The framework falls short because `card_injection` emits ratios but no standard flips, decisive
nodes, or lost seconds, so its deployable regression cannot be localized directly; the ordinary
Step-1 report uses true cards. Step 3 is also absent for seed 10. Concrete proposals for
card-injection Step-1 output and all-seed causal reports are already recorded in
`autoloop/SUBPLEX_FEEDBACK.md` under e036 and e038/e039, so they are not duplicated here.
