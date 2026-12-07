# e029-operator-experts: analysis

## Verdict

**Refuted.** The seed-9 proxy scored 1.818 versus 1.808 for the reference (+0.6%, within
noise) and won/lost 2/4 benchmarks, with PO-index counted as same. The experts removed the
registered PO-index plateau, but Merge-vs-Hash loss increased and the exact-input model q50
crossed its refutation threshold. IMDB-200k q50 was 1.243 and passes the 1.751 guard.

| predicted quantity | before | after | prediction | result |
|---|---:|---:|---:|---|
| PO-idx Merge-vs-Hash lost s | 47.40 | 54.60 | <35; refuted >55 | missed, narrowly below refutation |
| PO-idx low-runtime slope / dominant mass | ~0 / 25.0% at 741 ms | 0.26 / 4.5% at 813 ms | >0.10 / <15%; refuted <0.02 / >30% | both pass |
| Merge/Hash relabel effects / exact-input q50 | 0.034, -0.002 dex / 2.256 | 0.063, -0.064 dex / 3.054 | magnitude >0.10 / <2.10; refuted magnitude <0.03 / >3.0 | effects miss; q50 refuted |
| PO-idx ratio / IMDB-200k q50 | 1.3668 / 1.251 | 1.3512 / 1.243 | <1.30 / <1.751; refuted >1.50 / >1.751 | ratio miss; guard pass |

## Step 1 - where selection changed

Against the fixed Zero-Shot pg-opt reference:

| benchmark | reference ratio | e029 ratio | relative | verdict |
|---|---:|---:|---:|---|
| AP | 1.5067 | 1.7378 | +15.3% | worse |
| AP-aggregate | 1.4728 | 1.0539 | -28.4% | better |
| PO | 1.1858 | 1.1042 | -6.9% | better |
| PO-index | 1.3668 | 1.3512 | -1.1% | same |
| JOB-light | 1.0766 | 1.1225 | +4.3% | worse |
| JOB | 2.3526 | 2.9695 | +26.2% | worse |
| JOB-complex | 6.9280 | 7.1999 | +3.9% | worse |

PO-index wrong picks fell 64 -> 59, but the named Merge-vs-Hash pair grew from 19 to 27
picks and lost 47.40 -> 54.60 s, missing the <35 s target. The model made 17 better flips
saving 13.30 s and 15 worse flips adding 9.50 s, only 3.81 s net improvement. The decisive
card-error share stayed low at 4.7% -> 3.4%, confirming that this remains an operator-model
problem rather than a wrong-card regime.

PO improved for a different operator contrast. Wrong picks fell 35 -> 32 and the combined
Index-Nested-Loop-vs-Merge/Hash loss collapsed from 46.24 to 3.10 s. That saving was partly
replaced by Index-Scan-vs-Hash loss rising 8.93 -> 19.43 s. Thus operator-specific routing did
change physical-operator margins, but not the registered PO-index margin.

The side effects dominate the overall score. AP-aggregate saved 139.60 s over the reference,
whereas AP added 65.56 s. JOB added 95.69 s through 42 worse flips, and JOB-complex added
14.56 s after 190.01 s of worse flips nearly cancelled 175.45 s of better flips.

## Step 2 - how the model's behaviour changed

The registered PO-index curve changed strongly in the predicted direction. The reference was
flat near 763 ms through 733 ms, with fitted slope -0.0002 and 25.0% of predictions at 741 ms.
E029 instead had slope 0.256 through 1,000 ms and then 0.99; its largest all-operator mass was
only 4.5% at 813 ms. Both the >0.10 slope and <15% mass targets pass.

This did not yield good calibration. Mean curve residual worsened 0.125 -> 0.285 dex, and the
new curve systematically overpredicts the 0.093--412 ms range by 2.5x. Seq Scans are
overpredicted 2.9x from 193--2,144 ms and have an over-reacting 1.59 slope below about 425 ms.
The experts replaced a shared plateau with operator-specific but poorly calibrated responses.

## Step 3 - whether the cause moved

The named counterfactual moved only part-way. Relabelling a Hash Join as Merge changed the
model prediction by +0.063 dex and relabelling Merge as Hash by -0.064 dex, versus the
registered baseline +0.034/-0.002 dex and a -0.336 dex observational truth contrast. Both
model magnitudes moved above the <0.03 refutation band, but neither reached the >0.10 target;
the Hash-to-Merge direction also remains opposite the observed truth contrast.

The decoded-input result is a direct refutation. Exact-input model q50 worsened 2.256 -> 3.054
and crossed the >3.0 line; q90 worsened 3,624.5 -> 3,902.3. The leave-one-out oracle remained
1.100/10.185 because the input and its 2,411 identical-input groups did not change. The new
capacity therefore used existing information less accurately overall even while separating
operators more strongly.

The missing-input scan supplies no alternative operator explanation. JIT remains a regime
marker with runtime-at-risk 0.1550 -> 0.1552 (`jit_total_ms` 0.1013 -> 0.1020), while the top
node-local gaps remain derivable or no-effect rather than a missing physical-join input.
Counterfactual, missing-feature, decoded-input, shape, and watchlist artifacts completed without
a model-code failure.

## Explanation

The change did act partially through the named cause: operator relabel responses increased and
the shared low-runtime plateau disappeared. That proves the residual experts can break the
shared encoder's compression. The learned separation was too small and incorrectly calibrated,
however. In the exact target, it increased the number and loss of Merge-vs-Hash mistakes, while
whole-model error conditional on unchanged inputs worsened.

The PO gain shows that the expert path can repair some contrasts, especially Index Nested Loop
versus Merge/Hash, but a separate expert per operator does not constrain their relative scale.
Independent residuals can move two operators apart without learning which is cheaper in a
particular child/cardinality context. Because the predicted curve change occurred without the
predicted decisive-pair or input-gap improvement, the architecture is not confirmed as a
PO-index solution and should not be replicated or used as a base unchanged.

## Framework value

The score alone makes e029 look like a baseline-equivalent failure. Subplex showed a sharper
result: the structural intervention succeeded at eliminating the common floor and increasing
operator sensitivity, yet that sensitivity was miscalibrated and actively worsened the named
Merge-vs-Hash tail. Step 1 separated that failure from a real PO Index-Nested-Loop gain, and
step 3 located the broader regression in model use rather than input resolution or a missing
raw feature.

The framework cannot expose the per-expert residual contribution or ablate an expert on each
selected/optimal decisive pair. Consequently it cannot say which expert created the PO gain,
the PO-index regression, or the AP/AP-aggregate reversal. A component-ablation and decisive-
margin proposal is added to `autoloop/SUBPLEX_FEEDBACK.md`.
