# e042-log-ndistinct-true: analysis

## Verdict

**Refuted as a deployable plan-selection improvement, with the local input invariant confirmed.**
The PostgreSQL-card mean score worsens from 1.605 to 1.675 and JOB-complex reaches 9.089/8.492,
crossing the preregistered >7.5 refutation line. The signed-log transform did remove the named
`n_distinct` invariance failure, but the predicted JOB-complex Index-Scan response did not replicate
across seeds; the repaired invariant therefore did not cause the intended selection gain. On the
diagnostic true-card track the two-seed mean is 1.290 and is 6 better / 1 worse than the historical
PostgreSQL-card Zero-Shot reference.

The true-card benchmark ratios are:

| benchmark | reference | e020/e036 mean | e042 s9 / s10 | e042 mean verdict |
|---|---:|---:|---:|---|
| JOB-light | 1.077 | 1.017 | 1.027 / 1.044 | 1.035, better |
| JOB | 2.353 | 1.335 | 1.430 / 1.416 | 1.423, better |
| JOB-complex | 6.928 | 1.739 | 1.909 / 1.626 | 1.768, better |
| AP | 1.507 | 1.140 | 1.096 / 1.168 | 1.132, better |
| AP-aggregate | 1.473 | 1.063 | 1.050 / 1.245 | 1.148, better |
| PO | 1.186 | 1.369 | 1.406 / 1.505 | 1.455, worse |
| PO-index | 1.367 | 1.381 | 1.174 / 1.260 | 1.217, better |

Against the two fixed-order true-card controls, the oracle-input mean score changes only 1.271 to
1.290 (+1.5%, within seed noise). The deployable PostgreSQL-card and separate MCV tracks below are
the registered selection tests; the oracle score is not used to claim deployment progress.

## Step 1 - where selection changed

The registered PostgreSQL-card score changes from 1.603/1.606 for e020/e036 to
**1.652/1.697**. Its mean worsens 4.3% to 1.675, missing <1.56 but narrowly staying below the
>1.68 score refutation line. PostgreSQL-card JOB-complex changes from 7.26/6.947 to
**9.089/8.492** (mean 8.790), crossing its >7.5 refutation line in both seeds. JOB changes from
2.12/1.836 to **2.171/2.180**, and JOB score worsens from 3.93/3.572 to **4.442/4.303**.

The separate MCV-corrected score is **1.458/1.455** (mean 1.457), versus 1.443/1.413 before.
It passes the <=1.50 retention target and stays below the >1.58 refutation line, but does not improve
the controls. MCV JOB/JOB-complex is 1.748/4.694 and 1.590/3.974; its JOB score is 2.864/2.513,
versus 2.72/2.283 before. Thus better cards limit the damage but do not turn normalization into a gain.

The PostgreSQL-card ratios for s9/s10 are JOB-light 1.196/1.042, JOB 2.171/2.180,
JOB-complex 9.089/8.492, AP 1.096/1.161, AP-aggregate 1.050/1.245, PO 1.072/1.153,
and PO-index 1.155/1.261. The regression is concentrated in the two hard join benchmarks rather
than the AP/PO benchmarks.

The ordinary Step-1 reports use true cards. JOB wrong picks change from 46/49 in e020/e036 to
**52/49**, and selected-loop-vs-Hash loss changes from 20.49/36.27 s to **33.06/33.06 s**.
JOB-complex wrong picks change from 6/6 to **5/7**, while loop-vs-Hash loss changes from
21.51/22.95 s to **38.11/24.45 s**. Thus the hard-join tails are moved between seeds rather than
removed. Relative to the fixed reference, e042 improves/worsens 52/19 and 57/19 JOB statements
for -142.79/-145.71 s, and 17/3 and 19/3 JOB-complex statements for -272.06/-287.39 s.

PO remains the main side effect. Its ratio is 1.406/1.505, wrong picks are 47/52, and
Index-Nested-Loop-vs-Hash loss is 110.66/114.08 s, versus 41.22/139.87 s in the controls. Both
seeds therefore remain worse than the reference on PO even though PO-index improves.

## Step 2 - how the model's behaviour changed

The registered JOB-complex Index-Scan global slope is 0.049 in e020 and 0.026 in e036. Signed-log
`n_distinct` produces **0.001/0.004**, missing the predicted >0.08 in both seeds. Seed 9 does develop
a 0.419 post-break slope above 280 ms and no longer has a >=2x long underprediction band; its long
under-reaction effect is 3.2x, within the <4.5 target. Seed 10 has only a 0.153 post-break slope above
365 ms and retains a **6.0x** underprediction band over 221--17,998 ms, missing the bias target.

Average curve error improves from 0.268/0.256 to **0.213/0.101 dex**, but the repeated-output mass
rises from 9.5/14.0% to **17.1/36.9%**. The better average calibration therefore coexists with a
larger plateau and a non-replicating long response. This is not the predicted stable curve change.

## Step 3 - whether the cause moved

The named representation failure moved strongly. For the `ndistinct_reexpress` counterfactual,
invariance violations are 23.5/27.5% overall/Index Scan in same-seed e020 and 30.0/34.0% in e036;
e042 seed 9 reduces them to **9.7/11.3%**, beating the <20/<25% targets and neither refutation line.
Signed-log compression therefore acted directly on the cause named in Step 3.

That local invariant did not fix general model use. Exact-input model/oracle q50 is 3.194/1.088 in
e020 and 2.234/1.088 in e036, versus **2.930/1.088** in e042: slightly better than the same-seed
control but worse than seed 10, with the input oracle unchanged. The decoded response to filter
`n_distinct` rises from 0.044/0.005 to 0.083 dex/SD (truth 0.445), while join-column response stays
similar at 0.128 versus 0.133/0.116 (truth 0.189). Compression removes the extreme re-expression
sensitivity; it does not make runtime-relevant scan response uniformly stronger.

The missing-input diagnosis is unchanged in kind: JIT remains the leading regime marker with
runtime-at-risk 0.1490 versus 0.1501/0.1511 in the controls; derivable hash-spill risk is 0.0925
versus 0.0828/0.0550. All registered seed-9 Step-3 stages succeeded. Under the proxy policy seed 10
has Steps 1-2 but no counterfactual, feature-gap or input-gap artifacts.

The IMDB 200k q50 guard passes at **1.204/1.113**, below the 1.751 limit.

## Explanation

Signed-log scaling does exactly what its input-level design intended: the same `n_distinct` fact can
no longer be re-expressed into a large model perturbation. That establishes a real local framework
finding. It does not, however, reliably turn scan size into useful rank margins. Seed 9 improves the
long curve but worsens true-card JOB loop regret; seed 10 retains the 6.0x long bias, a larger mass
point, and a PO tail. With PostgreSQL cards restored, both seeds lose heavily on JOB-complex and
the mean score worsens. The out-of-range statistic was therefore a genuine representation defect,
but not the dominant cause of the deployment failures; compressing it removes sensitivity without
supplying the missing cardinality/runtime response.

Do not promote signed-log `n_distinct` alone. Keep it as a mechanically validated normalization
option only if a later change directly improves stable cardinality/scan response and deployable
selected-versus-optimal margins.

## Framework value

The 1.290 true-card mean and 6/1 benchmark count alone make e042 look like a strong result. Subplex
separates three facts that score hides: the intended `n_distinct` invariant is genuinely repaired;
the JOB-complex scan curve remains seed-dependent; and the costly PO/loop tails are moved rather
than removed. `card_injection` also prevents the oracle-input score from being mistaken for the
deployment result.

The framework still falls short because `card_injection` emits ratios but no standard flips,
decisive nodes or lost seconds, and Step 3 exists for only one seed. An aligned all-seed report would
be needed to connect the repaired invariant to the PostgreSQL-card rank margins directly; the
concrete extension is recorded in `autoloop/SUBPLEX_FEEDBACK.md`.
