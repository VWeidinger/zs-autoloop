# e044-loop-aware-rich: analysis

## Verdict

**Confirmed at the combined-treatment level, with incomplete attribution between the two new loop
features.** The registered true-card (Index) Nested-Loop-vs-Hash loss, total model loss, JOB-complex
Index-Scan slope, exact-input error, and both deployable scores improve in both aligned seeds. The
Actual-Loops separator instead worsens and subplex does not map or ablate `log_num_loops` and
`log_card_per_loop` separately, so the repeated-lookup failure is confirmed but the specific loop-field
pathway is not. Against the fixed Zero-Shot reference, both true-card seeds win all seven benchmarks.

| benchmark | reference | e044 s9 / s10 | true-card verdict |
|---|---:|---:|---|
| JOB-light | 1.077 | 1.040 / 1.010 | better / better |
| JOB | 2.353 | 1.234 / 1.186 | better / better |
| JOB-complex | 6.928 | 1.275 / 1.150 | better / better |
| AP | 1.507 | 1.111 / 1.068 | better / better |
| AP-aggregate | 1.473 | 1.111 / 1.168 | better / better |
| PO | 1.186 | 1.023 / 1.014 | better / better |
| PO-index | 1.367 | 1.211 / 1.191 | better / better |

The aligned true-card comparison is stricter: `seed_compare.txt` calls JOB, JOB-complex, PO and PO-index
better; AP and JOB-light stay within the e020/e036 seed spread; AP-aggregate is worse. The diagnostic
true-card mean score falls from 1.271 to **1.125**. More importantly, the fair PostgreSQL-card scores are
**1.301/1.347** (mean 1.324) versus 1.603/1.606 before, and repaired-card scores are **1.220/1.315**
versus 1.443/1.413. The PostgreSQL-card mean is 10.3% below the 1.476 SUMO reference and 18.1% below
PostgreSQL's 1.616 score. Its per-seed ratios are JOB-light 1.024/1.195, JOB 1.316/1.380, JOB-complex
2.934/3.174, AP 1.112/1.068, AP-aggregate 1.111/1.168, PO 1.023/1.014 and PO-index 1.263/1.213.
IMDB 200k q50 is **1.136/1.122**, safely below the `1.4 * 1.251 = 1.751` guard.

## Step 1 - where selection changed

Both registered Step-1 quantities pass by large margins:

| quantity, aligned seed | before | e044 | prediction | result |
|---|---:|---:|---:|---|
| (I)NL-vs-Hash loss, s9 | 62.13 + 29.99 = **92.12 s** | 3.65 + 9.74 = **13.39 s** | <74 s | pass (-85.5%) |
| (I)NL-vs-Hash loss, s10 | 215.29 + 22.95 = **238.24 s** | 7.32 + 0.05 = **7.37 s** | <190 s | pass (-96.9%) |
| total model loss, s9 | **312.1 s** | **217.5 s** | at least 15% lower | pass (-30.3%) |
| total model loss, s10 | **442.0 s** | **173.2 s** | at least 15% lower | pass (-60.8%) |

JOB wrong picks fall from 46/49 in e020/e036 to **41/36**, and JOB-complex from 6/6 to **4/4**.
The diagnosis mix does not uniformly improve: selected-underestimated or combined errors on JOB move
16/14 to 11/18, while JOB-complex moves 5/3 to 2/2. The result is therefore chiefly a correction of
the severity and margins of the named decisions, not simply fewer underestimates.

The aligned flip report shows what survives both seeds. JOB has 15 robust gains worth 18.40 s against
7 robust losses worth 5.48 s; JOB-complex has 3 gains worth 28.87 s against one 4.78-s loss. PO and
PO-index add 27/22 robust gains worth 51.65/16.28 s. AP-aggregate is the stable side effect: its mean
ratio rises from 1.063 to 1.139, with 8 robust losses costing 6.72 s versus 12 gains saving 5.46 s.

The combined cell also repairs the controls' scan tail. All-benchmark Index-Scan-vs-Seq-Scan loss is
**43.56/52.43 s**, near the 31.70/59.63-s controls, versus 134.24/79.10 s for data-only e045 and
261.41/394.08 s for loop-input-only e046. Thus the combined reduction in total model loss is not a
score cancellation between the targeted loop gain and a new AP failure.

## Step 2 - how the model's behaviour changed

The registered JOB-complex Index-Scan global slope rises from **0.049/0.026** in e020/e036 to
**0.245/0.177**, passing `>0.10` in both seeds and staying above the `<=0.03` refutation line. Seed 9's
post-break slope rises from 0.247 above 57 ms to **0.742 above 87 ms**; seed 10 changes from a globally
flat 0.026 curve to a **0.177** global slope (0.274 after 45 ms on the wrong-card slice). Prediction
ranges expand from 67--4,725 / 94--893 ms to **112--15,234 / 143--11,799 ms**.

Calibration is mixed rather than uniformly better. Index-Scan curve L1 changes from 0.268/0.256 to
**0.168/0.261 dex**, while the largest mass changes from 9.5/14.0% to **15.4/5.6%**. The slope and
dynamic-range correction therefore replicate and line up with the loop-margin gain, but seed 9 retains
a larger repeated prediction mass and the complex-workload shape report still finds only 34% range use.

## Step 3 - whether the cause moved

The training-support part of the cause is present as specified: the default workload has zero labelled
point lookups into tables at least 1 GB, while complex plus hint-index roots add **313 + 122 = 435**.
The data-only factorial cell e045 already proves these labels are usable: without explicit loop fields it
cuts aligned loop-vs-Hash loss to 20.20/29.98 s and model loss to 234.1/188.0 s. It also becomes brittle
under PostgreSQL cards (scores 1.714/1.700), which e044 repairs.

The registered exact-input model/oracle q50 changes from **3.194/1.088** in e020 seed 9 to
**2.450/1.087**, passing model `<2.7` and oracle `<=1.15`. The unchanged oracle and lower model error show
better use of the decoded information, consistent with training support changing the learned response.
However, the registered Actual-Loops separator changes from **2.112x to 2.247x** (and from the aligned
seed-9 e020 value 2.017x to 2.247x), missing `<1.7x` and crossing the `>=2.1x` refutation line.

That failure does not establish that the model ignored its added fields: `input_gap.txt` leaves raw Actual
Loops semantically unmapped, and the counterfactual's `loops_only_x10` perturbs `est_loops`, labels it a
non-input, and never touches the true-tier `log_num_loops` or `log_card_per_loop`. The factorial still
shows an interaction at the outcome level. Compared with e045/e046, e044 has model loss 217.5/173.2 s
versus 234.1/188.0 and 330.7/492.1 s, and PostgreSQL-card score 1.301/1.347 versus 1.714/1.700 and
1.345/1.498. But subplex cannot decide whether explicit multiplicity, duplicate log card per loop, or
their interaction with the 435 labels supplies that repair.

The remaining gap scan finds no competing new external explanation: JIT is still a regime marker
(runtime-at-risk 0.147), and hash batches/spills remain derivable modelling gaps (0.098). All scheduled
seed-9 Step-3 stages and both seeds' card stages succeeded; under proxy policy seed 10 has only Step 7.

## Explanation

The combined change acts on the named repeated-lookup failure. Across both seeds, the decisive
(Index) Nested-Loop-vs-Hash loss collapses, total true-card model loss falls, the formerly flat
JOB-complex Index-Scan curve expands with runtime, exact-input model error improves, and the gain survives
PostgreSQL and repaired cardinalities. This is not merely the oracle true-card score moving.

The 2x2 controls refine the mechanism. Added lookup labels alone teach much of the true-card loop margin
but make estimated-card and AP margins brittle. Loop decomposition alone also fixes the local loop curve
and improves the PostgreSQL-card track, but raises total model loss through a large AP scan regression.
Together, the inputs and labels retain the loop correction while largely restoring Index-vs-Seq margins,
lowering total model loss, and producing the best deployable scores. The interaction is therefore useful,
although the failed Actual-Loops separator and missing field-aware intervention prevent assigning it
specifically to loop multiplicity rather than the companion per-loop-card feature.

The remaining weaknesses are AP-aggregate's robust regression, residual complex-workload range compression,
and seed-sensitive cardinality loss (99.5/324.3 s). E044 is strong enough to retain as the new candidate,
but a promotion should preserve the two deployable tracks and directly ablate the two loop fields.

## Framework value

The 1.125 leaderboard score alone is an oracle-card result and cannot establish deployment value. Subplex
shows that the intended loop decision really changes in both seeds, that total model loss rather than only
hit rate improves, and that the fair PostgreSQL-card score is 1.324. Card attribution also exposes the
seed-sensitive 99.5/324.3-s card loss, while aligned flips identify AP-aggregate as the one robust benchmark
regression. The factorial comparison is the crucial extra result: each one-factor cell fixes the local loop
failure but creates a different global weakness; the combined cell repairs both enough to beat the SUMO
reference on the PostgreSQL-card track.

The framework falls short at feature-level causality. Its decoded signature and counterfactual schema do
not recognize `log_num_loops` or `log_card_per_loop`, so the failed raw-loop separator cannot be reconciled
with the replicated curve and margin changes. It also cannot link the 435 added roots to individual decisive
margins or quantify the interaction between support and feature use. A combined feature-aware ablation and
training-example influence proposal is recorded in `autoloop/SUBPLEX_FEEDBACK.md`.
