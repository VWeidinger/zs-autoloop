# e043-operator-sum-true: analysis

## Verdict

**Refuted.** Operator sum preserves the registered AP curve response, but it does not remove the
true-card operator tail: PO `Index Nested Loop vs Hash Join` loss is 136.14/107.79 s, so both seeds
cross the preregistered >80 s refutation line. The PostgreSQL-card score is 1.628/1.903, with seed 10
also crossing the >1.72 refutation line. The diagnostic true-card mean score is 1.354 and is
5 better / 1 worse / 1 same against the historical PostgreSQL-card Zero-Shot reference, but it is
6.6% worse than the 1.271 mean of its same-seed true-card controls e020/e036.

The true-card benchmark ratios are:

| benchmark | reference | e020/e036 mean | e043 s9 / s10 | e043 mean verdict |
|---|---:|---:|---:|---|
| JOB-light | 1.077 | 1.017 | 1.015 / 1.066 | 1.040, better |
| JOB | 2.353 | 1.337 | 1.437 / 1.485 | 1.461, better |
| JOB-complex | 6.928 | 1.739 | 1.654 / 1.951 | 1.802, better |
| AP | 1.507 | 1.140 | 1.070 / 1.190 | 1.130, better |
| AP-aggregate | 1.473 | 1.063 | 1.058 / 1.545 | 1.301, better |
| PO | 1.186 | 1.369 | 1.566 / 1.521 | 1.543, worse |
| PO-index | 1.367 | 1.381 | 1.372 / 1.359 | 1.365, same |

The true-card score is an oracle-input diagnostic, not a deployable comparison with PostgreSQL or
SUMO. The registered PostgreSQL-card and MCV-card interventions are reported separately below.

## Step 1 - where selection changed

The primary target is refuted. E020/e036 had 33/54 wrong PO picks and lost 41.22/139.87 s on
`Index Nested Loop vs Hash Join`; e043 has 47/59 wrong picks and loses **136.14/107.79 s** on
25/23 such pairs. The mean pair loss rises from 90.55 to 121.97 s instead of falling below 25 s.
Only 2.1/1.7% of e043 PO decisive nodes have >10x cardinality error, so this remains operator-model
bias rather than the hard-join cardinality mechanism. Seed 9 introduces a 41.08-s regression on PO
statement 16; seed 10's largest new regression is 15.88 s on statement 61.

The AP target is only partly retained. E020/e036 lost 11.13/36.58 s on `Index Scan vs Seq Scan`;
e043 changes this to **0.99/44.80 s**. Seed 9 passes the <25-s target, while seed 10 misses it but
stays below the >50-s refutation line. Decisive-node >10x cardinality error remains 0% in both seeds.
AP wrong picks are 53/93, versus 65/110 in the controls, but seed 10's AP ratio still worsens from
1.179 to 1.190 and its AP-aggregate ratio jumps from 1.063 to 1.545.

The PostgreSQL-card intervention gives score **1.628/1.903** and JOB score **4.151/5.049**, versus
1.603/1.606 and 3.93/3.572 for e020/e036. Its s9/s10 ratios are JOB-light 1.032/1.058,
JOB 2.678/2.965, JOB-complex 6.434/8.599, AP 1.070/1.190, AP-aggregate 1.058/1.545,
PO 1.117/1.295 and PO-index 1.346/1.409. Both seeds miss the <=1.62 score target, and seed 10
crosses the >1.72 refutation line.

The separate MCV-corrected track gives score **1.457/1.602** and JOB score **2.817/2.759**, versus
1.443/1.413 and 2.72/2.283 before. MCV JOB/JOB-complex is 1.668/4.757 and 1.652/4.608.
Seed 9 retains the <=1.50 target, while seed 10 misses it; the mean worsens from 1.428 to 1.530.
Better cards reduce the hard-join damage but do not make operator sum complementary to true-card training.

The IMDB 200k q50 guard passes at **1.107/1.131**, below the 1.751 limit.

## Step 2 - how the model's behaviour changed

The registered AP all-operator slope changes from 0.990/0.770 in e020/e036 to **0.996/1.143**,
passing the >0.85 target in both seeds. Seq-Scan slopes similarly become 1.028/1.075, and AP curve
L1 is 0.092/0.146 dex versus 0.113/0.153 before. Operator sum therefore reproduces its intended
standalone scan-response effect under true-card training.

That absolute curve improvement does not calibrate relative PO choices. The PO all-operator slope
rises from 0.601/0.684 to 0.837/0.767, and Seq-Scan slope becomes 0.971/0.865, while the registered
loop-vs-Hash loss still crosses the refutation line. On the complex workload, global L1 worsens from
0.204/0.223 to 0.318/0.436 dex. JOB-complex Index-Scan slope rises from 0.049/0.026 to 0.299/0.180,
but L1 worsens from 0.268/0.256 to 0.589/0.874 dex. More dynamic range is therefore not the same as
correct selected-versus-optimal operator margins.

## Step 3 - whether the cause moved

For seed 9, Seq-Scan table-size causal elasticity is **0.487** (truth 0.587), versus 0.361 in e020
and 0.048 in e036 and within the predicted 0.25--0.75 interval. It also sits inside the 0.329--0.534
range of the two estimated-card operator-sum seeds. The counterfactual reports zero wrong-sign share,
so the AP response acted through the named better-use-of-existing-input cause.

That local mechanism is insufficient for the claimed combination. Exact-input model/oracle q50 is
**2.253/1.088**, essentially unchanged from e036's 2.234/1.088; the model remains far above the input
oracle. The missing-feature scan likewise finds 601 feature-identical groups carrying 22.9% of runtime.
JIT remains the leading regime marker (runtime at risk 0.1417), while peak memory is a derivable
modelling gap (0.1098), not evidence that operator sum lacks a new input.

All seed-9 Step-3 stages succeeded. Under the proxy policy seed 10 has Steps 1-2 but no
counterfactual, feature-gap or input-gap artifacts, so the predicted second elasticity cannot be
measured. The observed PO refutation nevertheless shows that the AP/table-size mechanism did not
produce the intended cross-operator complementarity.

## Explanation

Operator sum makes standalone scan predictions respond to table size and improves their AP shape,
which confirms the narrow structural effect already seen in e021/e025. True-card training separately
removes much hard-join regret. The two effects are not complementary: the additive readout does not
constrain the relative scale of loop and Hash contributions, so PO loop plans remain strongly
under-estimated even when decisive cardinalities are accurate. Seed 9 trades an excellent 0.99-s AP
pair loss for a 136.14-s PO pair loss; seed 10 retains a 107.79-s PO loss and develops an AP-aggregate
regression. The better curve slopes and historical-reference score therefore do not confirm the
registered operator-tail mechanism.

Do not promote operator sum on the true-card base in this form. Any reuse needs an explicit
operator-relative calibration or contribution constraint, judged by the same PO decisive margins
and by PostgreSQL-card rather than oracle-card selection.

## Framework value

The 1.354 oracle-input mean and 5/1 benchmark count alone make e043 look strong. Subplex shows why it
is not the predicted result: the AP response and table-size elasticity genuinely improve, yet both
PO decisive losses cross the refutation threshold and complex-workload calibration worsens. This
separates useful absolute scan scaling from the unresolved relative operator-margin problem.

The framework falls short because Step 3 exists for only one seed, and `card_injection` emits aggregate
ratios without standard flips, decisive nodes or lost seconds. An aligned all-seed report with
per-operator contribution ablations is needed to connect the additive readout to deployable-card
rank margins; the concrete extension is recorded in `autoloop/SUBPLEX_FEEDBACK.md`.
