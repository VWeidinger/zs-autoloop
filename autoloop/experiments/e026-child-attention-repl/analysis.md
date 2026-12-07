# e026-child-attention-repl: analysis

## Verdict

**Refuted as a PO-index replication.** Seed 10 scored 1.802 versus 1.615 for e022 seed 9 and
1.808 for the reference, with 2 better / 2 same / 3 worse benchmarks against the reference.
The propagated-card causal proxy and removal of the dominant mass replicated, but the targeted
Merge-vs-Hash regret and nonzero low-runtime slope did not. IMDB-200k q50 was 1.285, below the
1.751 guard.

| preregistered quantity | reference | e022 seed 9 | e026 seed 10 | prediction | result |
|---|---:|---:|---:|---:|---|
| PO-idx Merge-vs-Hash lost seconds | 47.40 | 27.00 | 45.63 | <35 | fail; nearly reference |
| PO-idx low-runtime slope | ~0 | 0.40 to 3,640 ms | -0.01 to 138 ms | >0.10; refuted <0.05 | refuted |
| PO-idx dominant mass | 25.0% at 741 ms | 4.1% at 4,467 ms | 4.5% at 339 ms | <10% | pass |
| Hash Join propagated-card causal elasticity | 0.199 | 0.465 | 0.446 | 0.15--0.65; refuted >0.80 | pass, but truth is 0.160 |
| score | 1.808 | 1.615 | 1.802 | <1.72; refuted >1.90 | fail |
| PO-idx ratio | 1.367 | 1.284 | 1.447 | <1.32; refuted >1.45 | fail, just below refutation line |
| IMDB-200k q50 | 1.251 | 1.267 | 1.285 | <1.751 | pass |

All recorded missing-feature, input-gap and filter stages succeeded.

## Step 1 - where selection changed

| benchmark | reference | e022 seed 9 | e026 seed 10 | e026 vs reference |
|---|---:|---:|---:|---|
| JOB-light | 1.0766 | 1.0598 | 1.3197 | worse (+22.6%) |
| JOB | 2.3526 | 1.7554 | 2.3761 | same (+1.0%) |
| JOB-complex | 6.9280 | 7.1570 | 7.0050 | same (+1.1%) |
| AP | 1.5067 | 1.2215 | 1.2387 | better (-17.8%) |
| AP-aggregate | 1.4728 | 1.1544 | 1.2156 | better (-17.5%) |
| PO | 1.1858 | 1.1884 | 1.2898 | worse (+8.8%) |
| PO-index | 1.3668 | 1.2839 | 1.4474 | worse (+5.9%) |

PO-index wrong picks were nearly unchanged at 64 reference / 62 e022 / 63 e026. The targeted
Merge-Join-vs-Hash-Join pair had 19 / 24 / 19 wrong picks and lost 47.40 / 27.00 / 45.63 s:
seed 10 reproduced the reference count and almost all its regret, missing the <35 s target.
Median selected/optimal error moved from -0.225/+0.070 dex reference and +0.200/+0.516 e022 to
-0.053/+0.353 e026, so overestimation of the optimal plan remained the larger ranking problem.

Against the reference, e026 improved 12 PO-index statements by 8.37 s but worsened 13 by 28.11 s,
for +19.75 s net. E022's gain had instead come from 9 improvements worth 33.93 s, chiefly steps 80
and 83; those expensive corrections did not recur. The largest e026 regression was step 99 at
+10.81 s. Outside the target, AP Index-vs-Seq loss remained better at 138.06 s reference / 62.84 s
e022 / 55.47 s e026, but JOB-light acquired 171.21 s of Nested-Loop-vs-Hash loss.

## Step 2 - how the model's behaviour changed

The reference PO-index curve was flat near 763 ms through 733 ms with 25.0% of predictions at
741 ms. E022 replaced it with slope 0.40 through 3,640 ms and a 4.1% mass at 4,467 ms. E026 again
has a flat first segment: slope -0.01 from 0.093 to 138 ms, followed by slope 1.01. Thus the plateau
is much shorter than the reference's, but the registered >0.10 low-runtime slope is refuted.

The dominant mass target did replicate: only 4.5% of predictions lie near 339 ms. Curve mean
absolute residual was 0.211 dex, between the reference's 0.125 and e022's 0.392. The e022
9.4x Seq-Scan overprediction and 4,467-ms saturation disappeared; e026 instead has a 13.6% Seq-Scan
mass near 537 ms. Better global calibration and mass removal were therefore insufficient to reproduce
the two costly PO-index corrections.

## Step 3 - whether the cause moved

The preregistered closest child-pathway measure replicated. Hash Join elasticity to propagated leaf
cardinality was 0.199 for the fixed reference, 0.465 for e022 and 0.446 for e026. The after-value is
inside the broad 0.15--0.65 target, but remains 2.8x the 0.160 truth and retains the `over-reaction`
verdict. Attention consistently changes child-message use, but does not calibrate it.

The real-input report shows strong seed variation rather than a new information limit. Exact-input
model q50 improved from 7.065 e022 to 2.452 e026 while the leave-one-out oracle stayed 1.100, but
q90 worsened from 1,180.8 to 4,976.4. Feature-identical groups still carry 22.9% of runtime; JIT
remains a regime marker and its runtime-at-risk moved only 0.1494 -> 0.1536. No missing input
explains either the e022 PO tail gain or its failure to replicate.

The change therefore acted through the named child pathway, but the causal response was an
over-reaction on both seeds and did not produce the predicted step-2 ordering or step-1 regret on
seed 10. This is a mechanism movement without a reproducible selection gain, not confirmation.

## Explanation

Convex child attention reproducibly removes the large output mass and amplifies propagated child-card
response. Those effects are not sufficient to stabilize PO-index ranking: e022's score and targeted
regret gains came from two expensive statement corrections that disappeared on seed 10. E026 has a
shorter plateau and better curve residual than e022, yet its optimal alternatives are overestimated
and Merge-vs-Hash regret returns to the reference level.

The seed-stable useful effect is AP, where both attention runs reduce Index-vs-Seq tail loss and beat
the reference by 17--19%. It is offset on seed 10 by PO/PO-index regressions and one large JOB-light
loop-vs-Hash tail. Child attention should not be promoted or used as a PO-index base without a direct
calibration constraint on child contributions and cross-seed tail robustness.

## Framework value

The score alone would make e026 look like a neutral replication. Subplex showed that the intended
PO-index mechanism failed in a specific way: propagated-card sensitivity replicated but stayed
over-calibrated, the dominant mass stayed removed, the low-runtime slope returned to zero, and the
two tail corrections responsible for e022's gain vanished. It also separated the stable AP tail
benefit from the unstable PO and JOB-light effects.

The framework still does not emit the original per-operator table-count response that motivated
attention, so propagated-card elasticity remains a proxy for child-message use. The existing
e022 proposal in `autoloop/SUBPLEX_FEEDBACK.md` requests a standardized external-model structure
response for table count and `est_children_card`; no additional missing artifact was found here.
