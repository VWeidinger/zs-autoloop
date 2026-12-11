# e048-loop-count-only: analysis

## Verdict

**Inconclusive for attributing e044's gain to loop count alone.** Loop count alone preserves the
registered decisive loop losses, JOB-complex Index-Scan slope, deployable-card scores and strong
selection in both seeds, but exact-input model q50 worsens to **3.770**, crossing the explicit
`>=3.2` Step-3 refutation line. The score therefore did not move through the complete preregistered
cause. Against the fixed Zero-Shot reference, the mean wins all seven benchmarks; seed 9 is six
better and one same, while seed 10 is seven better and none worse.

| benchmark | reference | e048 s9 / s10 | verdict |
|---|---:|---:|---|
| JOB-light | 1.077 | 1.061 / 1.012 | same / better |
| JOB | 2.353 | 1.305 / 1.177 | better / better |
| JOB-complex | 6.928 | 1.173 / 1.154 | better / better |
| AP | 1.507 | 1.163 / 1.121 | better / better |
| AP-aggregate | 1.473 | 1.069 / 1.270 | better / better |
| PO | 1.186 | 1.038 / 1.010 | better / better |
| PO-index | 1.367 | 1.094 / 1.159 | better / better |

The true-card scores are **1.126/1.126**, effectively equal to e044's 1.136/1.122. The fair
PostgreSQL-card scores are **1.289/1.331**, versus 1.301/1.347 for e044, and repaired-card scores are
**1.204/1.247**, versus 1.220/1.315. All four pass the registered `<=1.50` limits. IMDB 200k q50 is
**1.160/1.126**, below the `1.4 * 1.251 = 1.751` guard in both seeds.

## Step 1 - where selection changed

Both registered selection quantities pass, but removing rows per loop gives back some of e044's
total-model-loss gain:

| quantity, aligned seed | e020/e036 control | e044 | e048 | prediction | result |
|---|---:|---:|---:|---:|---|
| (I)NL-vs-Hash loss, s9 | 92.12 s | 13.39 s | **16.75 s** | <30 s | pass |
| (I)NL-vs-Hash loss, s10 | 238.24 s | 7.37 s | **3.32 s** | <30 s | pass |
| total model loss, s9 | 312.1 s | 217.5 s | **219.9 s** | <280 s | pass |
| total model loss, s10 | 442.0 s | 173.2 s | **214.0 s** | <280 s | pass |

JOB wrong picks move from 46/49 in the aligned controls to 41/36 in e044 and **40/41** in e048;
JOB-complex moves from 6/6 to 4/4 and **3/4**. Thus the loop-count-only model retains the low-cost
decisive mistakes, although seed 10 loses five of e044's JOB hit-rate gains and total model loss rises
40.8 s.

Against both baseline seeds, the aligned flip report finds 18 robust JOB gains worth 21.35 s against
11 losses worth 9.06 s, and three JOB-complex gains worth 28.87 s against one 4.78-s loss. PO and
PO-index add 29/21 robust gains worth 51.88/18.43 s. AP-aggregate remains the stable side effect: its
mean ratio is **1.169** versus 1.063 in the controls and 1.139 in e044; seed 10 alone loses 89.9 s of
true-card model time there.

## Step 2 - how the model's behaviour changed

The preregistered JOB-complex Index-Scan global slope passes in both seeds and is slightly stronger
than e044:

| aligned seed | control | e044 | e048 | prediction | result |
|---|---:|---:|---:|---:|---|
| seed 9 | 0.049 | 0.245 | **0.277** | >0.10 | pass |
| seed 10 | 0.026 | 0.177 | **0.219** | >0.10 | pass |

Seed 9 is flat only to 66.5 ms, rises with slope 1.04 to 2,206 ms, then flattens again; seed 10 is
flat to 4.1 ms and then rises with slope 0.34. Prediction ranges remain broad at **108--15,129 ms**
and **143--10,777 ms**, close to e044's 112--15,234 and 143--11,799 ms. Calibration is mixed:
Index-Scan curve L1 is **0.222/0.252 dex** versus 0.168/0.261 in e044, and the dominant mass is
8.6/12.3% versus 15.4/5.6%. Loop count alone therefore retains the registered dynamic response, but
not uniformly better calibration and not freedom from long-runtime plateaus.

## Step 3 - whether the cause moved

The preregistered cause does **not** move as predicted. On seed 9, exact-input model/oracle q50 is:

| model | model q50 | oracle q50 |
|---|---:|---:|
| e020 control | 3.194 | 1.088 |
| e044 loop count + rows/loop | 2.450 | 1.087 |
| e048 loop count only | **3.770** | **1.087** |

The oracle is unchanged, but model q50 misses `<2.8`, exceeds the control, and crosses the registered
`>=3.2` refutation line. This locates the regression in how the checkpoint uses available information,
not in input resolution. The residual Actual-Loops separator also rises from 2.017x in e020 and 2.247x
in e044 to **2.310x** in e048.

Subplex still cannot directly test the custom field: `loops_only_x10` perturbs `est_loops`, labels it
`not-an-input`, and does not intervene on true-tier `log_num_loops`. The gap scan supplies no competing
new cause: JIT remains a regime marker (runtime at risk 0.1434 versus 0.1470 in e044), while hash
spills/batches remain a derivable modelling gap (0.0759 versus 0.0982). All scheduled seed-9 Step-3
stages and both seeds' card stages succeeded.

## Explanation

Loop count alone preserves the local repeated-lookup outcome: both seeds retain very low (Index)
Nested-Loop-vs-Hash loss, the JOB-complex Index-Scan curve reacts across runtime again, and the result
survives PostgreSQL and repaired cardinalities. The rows-per-loop field is therefore not required for
these selected-plan outcomes under the shared 435-example lookup training set.

However, the change did **not** act through the complete Step-3 cause named in the hypothesis.
Exact-input model q50 becomes worse than both e044 and the no-loop control, total model loss rises in
both seeds relative to e044, and the Actual-Loops residual grows. Rows per loop appears to help broader
input use/calibration even though loop count is enough to retain the decisive loop margins. Because the
direct field intervention is unavailable and the registered causal quantity is explicitly refuted, the
near-identical score cannot assign e044's gain specifically to multiplicity; the attribution remains
inconclusive. Keep the outcome recipe, but do not remove rows per loop on a causal-efficiency claim.

## Framework value

The 1.126 score alone makes e048 look like a complete one-feature reproduction of e044. Subplex shows
the sharper result: loop-count-only retains the intended decisive pair and curve response, while global
exact-input use regresses past the no-loop control, total model loss worsens, and AP-aggregate remains a
cross-seed side effect. This separates robust selected-margin behavior from broad subplan calibration.

The framework still falls short at feature-level attribution. Its counterfactual schema does not map
`log_num_loops`, so it cannot disable that field, compare its local margin effect with rows per loop, or
explain why good loop margins coexist with worse exact-input q50. A schema-aware paired-checkpoint
intervention proposal is recorded in `autoloop/SUBPLEX_FEEDBACK.md`.
