# e046-loop-input-control: analysis

## Verdict

**Inconclusive overall, with the local loop-ranking effect confirmed.** Explicit log loops plus
log rows per loop cuts the registered true-card (Index) Nested-Loop-vs-Hash loss by about 90% in
both aligned seeds and steepens the JOB-complex Index-Scan curve in both. It also improves the
deployable PostgreSQL-card score from 1.603/1.606 to 1.345/1.498. However, total true-card model
loss rises from 312.1/442.0 s to 330.7/492.1 s, opposite the prediction, because AP
Index-Scan-vs-Seq-Scan loss grows sharply. The decoded Actual-Loops separator misses its target and
subplex does not recognize the two new loop features in its intervention/signature mapping, so it
cannot distinguish use of loop multiplicity from the added log-card-per-loop signal.

Against the fixed Zero-Shot reference, the diagnostic true-card mean is 5 better / 2 worse:

| benchmark | reference | e046 s9 / s10 | mean verdict |
|---|---:|---:|---:|
| JOB-light | 1.077 | 1.013 / 1.014 | 1.013, better |
| JOB | 2.353 | 1.148 / 1.224 | 1.186, better |
| JOB-complex | 6.928 | 1.075 / 1.402 | 1.238, better |
| AP | 1.507 | 1.426 / 1.689 | 1.558, worse |
| AP-aggregate | 1.473 | 1.452 / 1.573 | 1.513, worse |
| PO | 1.186 | 1.018 / 1.060 | 1.039, better |
| PO-index | 1.367 | 1.057 / 1.069 | 1.063, better |

The true-card mean score changes from 1.271 for e020/e036 to 1.212 (-4.6%, below the usual score-noise
bar). The benchmark directions are nevertheless aligned outside AP: `seed_compare.txt` calls JOB,
JOB-complex, PO and PO-index better in both seeds, AP and AP-aggregate worse, and JOB-light within
the control spread. The IMDB 200k q50 guard passes at **1.153/1.117**, below
`1.4 * 1.251 = 1.751`.

## Step 1 - where selection changed

Every registered loop-pair threshold passes. Summed across benchmarks, selected (Index) Nested Loop
versus Hash Join loss changes as follows:

| aligned seed | before | e046 | prediction |
|---|---:|---:|---:|
| seed 9: e020 -> e046 | 62.13 + 29.99 = **92.12 s** | 6.24 + 1.59 = **7.83 s** | <83 s: pass |
| seed 10: e036 -> e046 | 215.29 + 22.95 = **238.24 s** | 12.00 + 10.79 = **22.79 s** | <214 s: pass |

JOB wrong picks change from 46/49 to **49/42**, so seed 9's gain is margin quality rather than hit
count. JOB-complex wrong picks fall from 6/6 to **4/3**. Its selected-underestimated-only diagnoses
change from 4/1 to 1/2, and combined selected-underestimated/optimal-overestimated diagnoses from
1/2 to 1/0. JOB diagnoses are mixed rather than uniformly corrected: selected-underestimated-only
is 7/9 before and 8/6 after, while combined errors are 9/5 before and 5/11 after.

The preregistered total model-loss prediction fails in both seeds:

| aligned seed | before | e046 | predicted change |
|---|---:|---:|---:|
| seed 9 | 312.1 s | **330.7 s** (+6.0%) | at least 5% lower |
| seed 10 | 442.0 s | **492.1 s** (+11.3%) | at least 5% lower |

The offsetting side effect is selected Index Scan versus Seq Scan: its all-benchmark loss grows from
31.70/59.63 s to **261.41/394.08 s**. In AP alone it grows from 11.13/36.58 s to
**120.68/195.76 s**; AP-aggregate adds **134.51/189.86 s** after. The aligned query report finds
116.45 s of robust AP losses and 139.99 s of robust AP-aggregate losses, versus 11.53/4.16 s won.
Thus the loop pairs improve through both seeds while their scan alternative becomes badly
miscalibrated.

The deployable PostgreSQL-card scores are **1.345/1.498** (mean 1.422), passing the <=1.68 target
and improving both 1.603/1.606 controls; their JOB scores improve from 3.926/3.572 to
**1.656/2.224**. The separate repaired-card scores are **1.440/1.521**, versus 1.443/1.413 before:
seed 9 is essentially retained but seed 10 worsens. Card attribution agrees: card loss falls from
399.4/370.9 s to **270.0/195.5 s**, but the repair's 224.2/239.1-s benefit becomes
**-78.1/-18.2 s**, so repaired cards now move some changed margins in the wrong direction.

## Step 2 - how the model's behaviour changed

The registered JOB-complex Index-Scan global slope rises from **0.049/0.026** in e020/e036 to
**0.285/0.114** in e046, passing `>0.08` in both seeds and staying well above the `<=0.03`
refutation line. Seed 9 changes from a 0.247 post-break slope above 57 ms to **0.771 above 65 ms**;
seed 10 changes from a globally flat curve to **0.456 above 73 ms**. The estimate range becomes
100--6,913 ms and 94--2,219 ms, versus 67--4,725 ms and 94--893 ms before.

Index-Scan curve L1 error improves from 0.268/0.256 dex to **0.141/0.158 dex**. The dominant mass is
mixed at 17.0/11.9%, versus 9.5/14.0% before. The stronger long response therefore replicates, but
it does not remove the broader compression: the complex-workload shape report still says predictions
use only 35% of the truth's dynamic range and flags a 10.6% mass near 117 ms.

## Step 3 - whether the cause moved

The registered exact-input model/oracle q50 improves from **3.194/1.088** in e020 seed 9 to
**2.752/1.087**, passing model <2.9 and oracle <=1.15. The unchanged oracle says the gain is in how
the model uses available inputs, not in additional runtime-identifying information.

The more direct Actual-Loops separator moves from the hypothesis's **2.112x** to **1.937x** (-8.3%).
Against the same-seed e020 value it moves only 2.017x to 1.937x. It misses the predicted <1.8x but
stays below the >=2.1x refutation line: loop multiplicity remains a material residual separator.

Subplex cannot complete the direct causal check. `input_gap.txt` leaves `Actual Loops` unmapped in
the `represented` column even though the featurization receives `log_num_loops` and
`log_card_per_loop`; the counterfactual labels `loops_only_x10` a `not-an-input` check and perturbs
`est_loops`, not the true-card fields used here. Since `log_card_per_loop` is also a duplicate
log-card signal whenever loops equal one, the strong loop-pair and curve changes cannot be assigned
uniquely to explicit multiplicity. This is why the result is not a complete causal confirmation.

The missing-feature scan does not reveal a new external cause: JIT remains a regime marker at 0.1451
runtime-at-risk, while hash spill/batches remain derivable at 0.0700. All scheduled seed-9 Step-3
stages and both seeds' card stages succeeded; under proxy policy seed 10 has only the card stage.

## Explanation

The added decomposition clearly changes the intended lookup regime. It turns both compressed
JOB-complex Index-Scan curves into rising curves and removes about 90% of selected-loop-vs-Hash loss
in both seeds. It also makes the model much less vulnerable to PostgreSQL-card injection, producing
a robust gain on the fair deployable track.

It is not a global model-loss fix. The same representation adds `log_card_per_loop` to every node;
for one-loop scans that is effectively an extra log true-card feature. AP rank margins reverse,
Index-Scan-vs-Seq-Scan loss dominates the total, and true-card model loss rises in both seeds. The
small remaining Actual-Loops separator change and missing feature-aware intervention prevent subplex
from proving that multiplicity, rather than the accompanying log-card path, caused the loop gain.

Do not promote e046 alone. Preserve the loop-aware input as a promising component, but interpret it
with the running data-only and combined factorial cells: a useful interaction should retain the
replicated loop-pair gain while repairing AP and lowering total model loss, not merely the score.

## Framework value

The 1.212 leaderboard score makes e046 look uniformly dominant. Subplex shows a sharper result: the
registered loop failure really collapses across seeds and PostgreSQL-card sensitivity falls, but AP
scan loss grows by hundreds of seconds and total model loss worsens. `seed_compare.txt` establishes
which benchmark directions hold in both seeds, while card attribution shows that the deployable gain
comes with lower card loss rather than the predicted lower true-card model loss. The curve and input
gap further separate a replicated ranking effect from an incomplete causal attribution.

The framework falls short because its decoded-input semantic map and counterfactuals do not support
`log_num_loops`/`log_card_per_loop`: it reports raw loops as unrepresented and treats loop-only
perturbation as a negative control. A feature-schema-aware loop intervention is needed to ablate the
two new fields separately and recompute selected/optimal margins; the concrete proposal is recorded
in `autoloop/SUBPLEX_FEEDBACK.md`.
