# e002-scan-hints: analysis

## Verdict

**Refuted as a standalone intervention, although the targeted mechanism was confirmed:** the saved
checkpoint met every AP/framework target and scored 1.708 versus 1.808, with 6 better / 1 worse
benchmarks, but JOB-complex regressed 21.5%, violating the no-loss prediction and justifying the gate.

## Step 1 - where selection changed

Against the pp3 reference, AP wrong picks fell 95/222 -> 67/222. `Index Scan vs Seq Scan` remained
the decisive pair for 45 wrong picks, but its regret fell 138.06 -> 64.49 s, beating the <90 s
prediction. Selected-plan-underestimated diagnoses fell 33 -> 6. AP flips were 54 better, 26 worse,
142 same, for -76.32 s net selected runtime. AP-aggregate wrong picks also fell 86 -> 55 and its
`Index Scan vs Seq Scan` regret fell 108.23 -> 66.47 s.

The full-candidate checkpoint picture was:

| benchmark | reference | e002 | change | verdict (2%) |
|---|---:|---:|---:|---|
| AP | 1.507 | 1.238 | -17.8% | better |
| AP-aggregate | 1.473 | 1.209 | -17.9% | better |
| PO | 1.186 | 1.126 | -5.0% | better |
| PO-index | 1.367 | 1.339 | -2.0% | better |
| JOB-light | 1.077 | 1.047 | -2.8% | better |
| JOB | 2.354 | 2.135 | -9.3% | better |
| JOB-complex | 6.931 | 8.421 | +21.5% | worse |

JOB-complex wrong picks rose 21 -> 26; `Index Nested Loop vs Hash Join` regret rose 123.75 ->
176.75 s, and median selected-side error worsened -0.941 -> -1.265 dex. Its flips were 4 better,
9 worse, 17 same (+80.69 s). Thus the predicted AP ratios <1.35 were met, but the predicted absence
of a >10% loss was refuted.

## Step 2 - how the model's behaviour changed

The AP curve changed from flat (slope 0.001, about 756 ms) to a near-responsive curve: single-line
slope 0.958, with piecewise slopes 1.52 below 451 ms and 0.86 above. On the original 1,532--24,644
ms long-runtime band, median actual/predicted fell from 4.17x to 0.70x (1.43x overprediction), well
inside the predicted <2.5x. The mass point fell from 71.1% at 741 ms to 3.3% at 813 ms, beating the
<40% target.

This repair did not transfer uniformly. On JOB-complex, the Index Scan plateau moved down from
about 776 ms to 82 ms across 0.024--34,368 ms; long Index Scans remained underpredicted 5.7x. That
low plateau is consistent with the increased loop-vs-hash regret in step 1.

## Step 3 - whether the cause moved

The predicted Seq Scan root table-size elasticity moved from 0.0002 (reported as 0.002 in the
hypothesis) to 0.601, versus truth 0.587. It therefore beat the >0.20 prediction and changed from
`ignored` to `tracks` in `comparison.csv`. Together with the added labelled scan roots and the AP
curve response, this shows the change acted through the named missing-scan-supervision cause.

The framework did not rebuild step-7 training support for this changed workload, so the original
1.7% labelled-twin rate cannot be compared with an after value. A proposal was added to
`SUBPLEX_FEEDBACK.md`.

## Explanation

Direct scan labels taught the unchanged model to use table size and removed its constant AP output.
That causal movement explains the AP regret and ratio gains, so the target mechanism is confirmed;
the improvement is not merely a score fluctuation. However, root-only QLoss learned a scan scale
that was useful for standalone AP scans but unsafe inside complex plans. It pushed complex Index
Scan estimates roughly 10x lower, deepening loop-plan underestimation and producing the sole large
benchmark loss.

The epoch-20 state passed train loss (1.318 <= 1e6) and validation q50 (1.074 <= 3.0), but failed
JOB-mean (3.238 > 2.869). The evaluation in `train.log` likewise showed the JOB-complex slowdown
dominating the join-order picture. Since the full-candidate JOB-complex ratio is 21.5% worse and the
hypothesis explicitly refuted any >10% loss, the idea—not the gate—was wrong as a standalone change.
Do not promote it without a way to preserve scan calibration across plan contexts.

IMDB `workload_200k_s1` q50 was 1.296, only 1.036x the 1.251 reference and below the 1.751 guard.

## Framework value

The nominal 1.708 score alone would have suggested promotion. Subplex showed both why AP improved
(constant-output removal and elasticity 0.0002 -> 0.601) and why promotion is unsafe (the complex
Index Scan plateau fell to 82 ms and loop-vs-hash regret rose). It therefore separated a confirmed
local mechanism from a refuted global intervention and validated the early-abort gate.

Its shortfall was training-data attribution after a workload change: step 7 exists only for the
reference training index, so it could not quantify how much labelled twin support the new scan
workload actually added or which new labels drove the context-dependent scale shift.
