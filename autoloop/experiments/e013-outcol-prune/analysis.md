# e013-outcol-prune: analysis

## Verdict

**Inconclusive.** The score improved 1.808 to 1.617 (-10.6%) with 4 better / 2 worse / 1 same
benchmarks and the AP behavior moved, but the predicted output-statistics cause has no after-value.
The flag's model code failed while featurizing an extracted physical-operator subplan, so PO-index
steps 1--2 and all of step 3 are missing. A score gain without that causal measurement is not
confirmed.

The run finished normally at checkpoint epoch 34; all three gates passed. It was not killed.

| benchmark | reference | after | change | verdict |
|---|---:|---:|---:|---|
| JOB-light | 1.077 | 1.133 | +5.3% | worse |
| JOB | 2.353 | 2.736 | +16.3% | worse |
| JOB-complex | 6.928 | 4.563 | -34.1% | better |
| AP | 1.507 | 1.197 | -20.5% | better |
| AP-aggregate | 1.473 | 1.073 | -27.1% | better |
| PO | 1.186 | 1.147 | -3.3% | better |
| PO-index | 1.367 | 1.387 | +1.5% | same |

## Step 1 - where selection changed

The CPU report was rerun on the two benchmark annotations completed before the model-code failure.
For AP, the targeted `Index Scan vs Seq Scan` regret fell from 138.06 s over 45 decisive picks to
54.76 s over 95 decisive picks, passing the predicted <110 s target. Total wrong picks nevertheless
rose 95 to 106. Versus the reference, 55 statements improved, 66 worsened, and 101 were unchanged;
the costly tails produced a net -87.99 s. AP slowdown improved 1.507 to 1.197.

The predicted PO-index `Merge Join vs Hash Join` value was 47.40 s before and <40 s after. There is
no after-value: annotation stopped on `physical_operator` before `physical_operator_w_idx`, when
`apply_projection_pushdown` asserted that an extracted Hash Join root with no parent-required output
still had to have an output column. The root-only PO-index ratio is available and changed 1.367 to
1.387 (+1.5%, same), so the benchmark did not show the predicted aggregate improvement.

## Step 2 - how the model's behaviour changed

The surviving AP annotation supports a material but overcorrected shape change. The reference was
flat near 756 ms, put 71.1% of predictions at 741 ms, and underpredicted long scans by 4.2x over
1,532--24,644 ms. After pruning, the curve had slope 0.73 up to 287 ms and 1.47 thereafter, only 4.3%
of predictions were at its 129-ms mass, and the detected long-runtime band was **overpredicted** by
2.2x over 2,726--6,997 ms. The absolute bias is below the predicted 3.3x target, but its sign reversed
rather than becoming calibrated.

The PO-index 741-ms mass was predicted to fall from 25.0% to <18%. Its annotation and curve are
missing because of the same model-code assertion, so this quantity cannot be judged.

## Step 3 - whether the cause moved

The preregistered cause was output-column n_distinct x10 invariance violations: 34.8% overall and
55.2% for Index Scans in the reference, predicted to fall below 25% and 40%. Neither after-value
exists. The failure occurred before the complex-workload subplans and counterfactuals were annotated,
and the partial AP curve does not substitute for the n_distinct intervention.

Thus the run does **not** establish that selection improved through reduced sensitivity to spurious
output statistics. The flag was enabled and changed AP behavior, but the named causal path remains
untested.

## Explanation

Projection pruning changed the model substantially enough to remove the AP plateau and reduce costly
Index-vs-Seq regret, even though it made more AP mistakes. This is consistent with better separation
of expensive scans, but the new 2.2x overprediction band shows that it overshot rather than calibrated
the curve. The score also contains unrelated trade-offs: JOB-complex improved 6.928 to 4.563 (-34.1%),
AP-aggregate 1.473 to 1.073 (-27.1%), and PO 1.186 to 1.147 (-3.3%), while JOB worsened 2.353 to 2.736
(+16.3%) and JOB-light 1.077 to 1.133 (+5.3%).

IMDB 200k q50 improved 1.251 to 1.226 and passes the 1.751 guard. The score and guard targets therefore
pass, but they cannot identify the mechanism. The idea is worth retaining because the score and AP
tail movement are larger than the noise threshold, but it should not be promoted or combined yet.
First add a flag-local fallback for extracted roots with no parent demand (retain or synthesize a
valid child-produced output column), cover an interior join subplan in a CPU test, then repeat the
subplex analysis and require the n_distinct violations and PO-index quantities to move. This is a
model-code fix, not a harness workaround.

## Framework value

Only subplex showed that the AP gain came from 138.06 to 54.76 s less costly Index-vs-Seq regret while
wrong picks increased, and that the formerly flat long-scan response reversed into a 2.2x
overprediction band. The score alone would have labeled the run a broad success and hidden both the
JOB regression and the unverified cause. Subplex also exposed a real scope defect in the model change:
projection pruning assumes a root always has a required output, which is false for subplans cut from
the middle of a plan.

The framework fell short because a failure in one benchmark annotation prevented later independent
benchmarks and step 3 from running, leaving the PO-index and n_distinct predictions undecidable. A
proposal to preserve and report completed benchmark analyses after a later annotation failure was
added to `SUBPLEX_FEEDBACK.md`; the underlying empty-output case must still be fixed in model code.
