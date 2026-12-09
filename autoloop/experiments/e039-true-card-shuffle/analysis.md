# e039-true-card-shuffle: analysis

## Verdict

**Refuted.** The two-seed mean is 1.341 and wins 6/1 benchmarks against the historical
PostgreSQL-card Zero-Shot reference, but reshuffling did not stabilize the registered true-card
operator tails: PO Index-Nested-Loop-vs-Hash loss is 115.95/156.84 s (target: both <90 s), and one
seed crosses the >140 s refutation line. The deployable PostgreSQL-card score is 1.752/1.611, so
seed 9 also crosses the >1.72 refutation line.

The true-card benchmark ratios are:

| benchmark | reference | e020/e036 mean (fixed order) | shuffled s9 / s10 | shuffled mean verdict |
|---|---:|---:|---:|---|
| JOB-light | 1.077 | 1.017 | 1.027 / 1.026 | 1.027, better |
| JOB | 2.353 | 1.337 | 1.356 / 1.374 | 1.365, better |
| JOB-complex | 6.928 | 1.739 | 1.756 / 1.665 | 1.710, better |
| AP | 1.507 | 1.140 | 1.548 / 1.102 | 1.325, better |
| AP-aggregate | 1.473 | 1.063 | 1.339 / 1.126 | 1.233, better |
| PO | 1.186 | 1.369 | 1.434 / 1.595 | 1.514, worse |
| PO-index | 1.367 | 1.381 | 1.368 / 1.300 | 1.334, better |

Against the two fixed-order true-card seeds, the true-card score worsens from a 1.271 mean to
1.341 (+5.5%). The deployable-card result is reported separately below; the true-card score is not
compared with PostgreSQL or SUMO.

## Step 1 - where selection changed

The preregistered PO tail moved in the wrong direction. E020/e036 had 33/54 wrong PO picks and lost
41.22/139.87 s on `Index Nested Loop vs Hash Join`; shuffled s9/s10 have 47/56 wrong picks and lose
115.95/156.84 s on 28/35 such pairs. The numerical seed range narrows, but only because both seeds
are now bad. Relative to the fixed reference, PO flips change from 20 better / 18 worse (e020) and
10/27 (e036) to 11/24 and 7/29. Statements 84, 26 and 14 remain the three largest reference-regressing
PO flips in both shuffled seeds, each losing about 11.5--11.7 s.

The AP model-bias tail also becomes less stable: `Index Scan vs Seq Scan` loss changes from
11.13/36.58 s to 151.09/26.57 s, with 0% >10x decisive-node cardinality error throughout. Thus the
mean 6/1 result hides a seed-9 AP failure and a seed-10 PO failure.

The deployable PostgreSQL-card score changes from 1.603/1.606 to **1.752/1.611**, and the
MCV-corrected score from 1.443/1.413 to **1.552/1.414**. Seed 10 retains both <=1.65/<=1.50 targets;
seed 9 misses both and crosses the PG >1.72 refutation threshold. The two-seed means worsen from
1.605 to 1.682 (+4.8%) and from 1.428 to 1.483 (+3.9%), respectively. On the PostgreSQL-card track,
JOB/JOB-complex are 2.028/8.431 for seed 9 and 2.028/7.925 for seed 10, versus 1.836/6.947 in e036.

## Step 2 - how the model's behaviour changed

The JOB-complex Index-Scan curve does not stabilize. Its registered response was 0.247 for e020 and
0.026 for e036. It becomes 0.003 for shuffled seed 9 (flat at about 1,013 ms) and 0.453 after the
141-ms break for seed 10. Seed 9 therefore crosses the <0.01 refutation line while seed 10 passes
the >0.05 target; the response spread grows from 0.221 to 0.450.

The dominant prediction mass is 13.2%/17.3%, versus 9.5%/14.0% before, and curve L1 is
0.433/0.227 dex versus 0.268/0.256. Reshuffling improves seed 10's shape but makes seed 9 flatter and
less calibrated, the opposite of the predicted cross-seed stabilization.

## Step 3 - whether the cause moved

For seed 9, exact-input model/oracle q50 is 2.246/1.088, versus 2.234/1.088 for fixed-order e036.
This passes the preregistered model <2.5 and unchanged-oracle checks, but it does not reduce the model-use
gap. The identical oracle is expected because reshuffling changes neither inputs nor their resolution.
The missing-feature scan also has the same 601 feature-identical groups carrying 22.9% of runtime;
`jit_present` remains the leading regime marker (runtime at risk 0.148 versus 0.151 in e036).

The change therefore did not act through the named cause. If repeated fixed batch order caused the
tail instability, reshuffling should have moved both PO losses below 90 s and made both JOB-complex
Index-Scan responses positive. Instead the PO level worsened, AP variance grew, and the two curve
responses diverged. Subplex has no direct measurement of optimizer-path dependence, and the harness
produced no counterfactual, feature-gap or input-gap artifact for seed 10, so Step 3 can refute the
predicted consequence but cannot observe batch-order dependence itself.

The IMDB 200k q50 guard passes at 1.099/1.100, improved from 1.132/1.135 and far below the 1.751 limit.

## Explanation

Reproducible epoch reshuffling changes the optimization trajectory, but it does not regularize the
selected-versus-optimal margins consistently. Seed 10 learns a responsive JOB-complex Index-Scan curve
and good AP choices while accumulating 156.84 s of PO loop-vs-Hash loss; seed 9 learns a nearly flat
Index-Scan curve and loses 151.09 s on AP Index-vs-Seq. These are model-bias failures rather than
cardinality failures at the decisive nodes. The unchanged exact-input oracle and model q50 show that
reshuffling did not make the model use the available inputs better. The Q-error gain and seed-10
deployable score therefore do not rescue the proposed tail-stabilization mechanism; seed 9 also
refutes the registered deployable-score guard.

Do not promote or combine `shuffle_train_data` as a stability fix. Retain true-card training without
this factor and target the PO/AP margin mechanism directly.

## Framework value

The 1.341 mean score and 6/1 benchmark count alone make reshuffling look successful. Subplex shows that
the registered PO loss threshold is refuted, the AP and PO failures alternate by seed, and the
JOB-complex scan response becomes *more* seed-dependent. The exact-input oracle further separates this
from missing information: the remaining gap is model use, and it does not improve.

The framework falls short in two places. It emits Step 3 for only one seed, despite this being a
cross-seed variance experiment, and it has no trace tying epoch batch order to decisive rank-margin
changes. `card_injection` also reports aggregate deployable scores without standard Step-1 flips or
decisive nodes. A concrete all-seed, training-trajectory proposal is appended to
`autoloop/SUBPLEX_FEEDBACK.md`.
