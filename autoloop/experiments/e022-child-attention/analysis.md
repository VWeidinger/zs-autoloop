# e022-child-attention: analysis

## Verdict

**Inconclusive.** The seed-9 proxy improved score 1.808 -> 1.615 (-10.7%) and won/lost 4/1
benchmarks against the reference, while the targeted PO-index Merge-vs-Hash regret passed at
47.40 -> 27.00 s. However, the preregistered Hash Join table-count response has no per-run after-value,
and the PO-index curve only passed the slope half of its target. This is therefore not causal
confirmation and needs a seed-10 replication before promotion.

| predicted quantity | before | after | prediction | result |
|---|---:|---:|---:|---|
| PO-idx Merge-vs-Hash lost s | 47.40 | 27.00 | <35 | pass |
| PO-idx low-runtime slope | ~0 | 0.40 | >0.10 | pass |
| PO-idx first-segment end | 733 ms | 3,640 ms | <500 ms; refuted >900 | refutation line, though the segment is no longer flat |
| Hash Join table-count response, estimate / truth | +0.14 / -0.28 | unavailable / -0.28 | estimate <=+0.05 | untested |
| PO-idx ratio | 1.367 | 1.284 | <1.30 | pass |
| IMDB 200k q50 | 1.251 | 1.267 | <1.751 | pass |

## Step 1 - where selection changed

In `report/summary.json`, PO-index wrong picks changed only 64 -> 62. The targeted decisive pair
became more common (Merge Join vs Hash Join 19 -> 24 wrong picks), but its total regret fell
47.40 -> 27.00 s, so attention reduced the size rather than the count of these errors. The diagnosis
also changed: selected-plan underestimation rose 8 -> 41 while optimal-plan overestimation fell
30 -> 9; median selected/optimal errors moved -0.225/+0.070 -> +0.200/+0.516 dex.

`flips_physical_operator_w_idx.csv` has 9 better statements worth -33.925 s, 12 worse worth
+13.638 s, and 79 unchanged, for -20.287 s net. Steps 80 and 83 supply 27.192 s of the gain; the
largest regressions are steps 69 and 98 at +7.594 s together. Thus the 1.367 -> 1.284 ratio passes
the target, but the improvement is concentrated in two expensive corrections rather than a general
increase in hit rate.

## Step 2 - how the model's behaviour changed

The reference PO-index curve was flat near 763 ms from 0.129 to 733 ms (slope approximately zero),
with 25.0% of predictions at 741 ms. After attention, the first segment has slope 0.40, so the
preregistered >0.10 response target passes and the old plateau is gone. Its fitted segment extends to
3,640 ms before slope 1.70, however, versus the predicted endpoint below 500 ms and refutation line
above 900 ms. It is slope compression rather than a literal plateau, but the registered breakpoint
target is missed.

The mass point moved rather than vanished: 4.1% of predictions now land near 4,467 ms. Curve mean
absolute residual worsened 0.125 -> 0.392 dex, and Seq Scans are 9.4x overpredicted over 123--1,491 ms.
Attention therefore restored low-runtime ordering while worsening global calibration and creating a
higher saturation regime.

## Step 3 - whether the cause moved

The named cause cannot be confirmed. The harness completed the counterfactual, missing-feature, and
real-input stages without model-code failures, but none emits the same per-operator `sub_n_tables`
response that supplied the reference +0.14/-0.28 value. Consequently there is no valid after-value for
the table-count row, and score plus steps 1--2 are insufficient for a confirmed verdict.

The closest available causal quantity shows that attention materially changed child-message use, but
not in a calibrated way: Hash Join elasticity to propagated leaf cardinality rose 0.199 -> 0.465 while
truth is 0.160, changing the counterfactual verdict from `tracks` to `over-reaction`. Against exact
decoded inputs, model q50/q90 are 7.065/1,180.8 while leave-one-out input oracles are 1.100/10.185;
the remaining error is still predominantly model use rather than input resolution. The missing-feature
scan likewise leaves 22.9% of runtime in feature-identical groups and identifies JIT chiefly as a
regime marker, not an explanation of the targeted structural gain.

## Explanation

Parent-conditioned convex attention changed the child pathway enough to replace the PO-index floor
with a nonzero response and cut the costly Merge-vs-Hash tail. That is consistent with the proposed
structural mechanism, but it does not establish that the wrong positive table-count response was
reduced: the exact quantity is missing, and the measured child-card response instead overshot truth by
2.9x. The higher 4,467-ms mass and Seq-Scan overprediction explain why better pairwise tail choices can
coexist with worse curve calibration.

Across benchmarks, JOB improved 2.353 -> 1.755, AP 1.507 -> 1.222, AP-aggregate 1.473 -> 1.154, and
PO-index 1.367 -> 1.284. JOB-light (1.077 -> 1.060) and PO (1.186 -> 1.188) are the same under the 2%
rule, while JOB-complex worsened 6.928 -> 7.157. IMDB 200k q50 is 1.267, only 1.013x the reference and
well below the 1.4x guard (1.751). The >5% score gain merits a second seed, but no model should build on
this single seed until the PO tail gain and structural response replicate.

## Framework value

The score alone labels attention a strong success. Subplex showed a narrower result: two PO-index
statements dominate the runtime gain, Merge-vs-Hash mistakes increased 19 -> 24 even as their regret
fell, the old plateau became a broad slope-compressed segment with a new high mass point, and the
closest child-input elasticity overshot rather than calibrated. Those findings turn a 10.7% score gain
into an inconclusive but testable structural result.

The framework fell short because the reference diagnosis used a per-operator table-count response that
the per-run harness does not reproduce. A proposal for an external-model CPU structure-response report
has been added to `autoloop/SUBPLEX_FEEDBACK.md`.
