# e033-sumo-baseline-proxy: analysis

## Verdict

**Refuted.** With the e000 training files, SUMO scored 1.790 (4 better / 3 worse than the fixed Zero-Shot reference), only 0.8% better than e000's 1.804 and 21.3% worse than the 1.476 SUMO reference. Its JOB score was 4.062, worse than e000's 3.655 and far from the predicted ~3.0/SUMO-reference 3.023. The partial removal of the Zero-Shot floor did not fix the predicted flat lookup-scan behaviour or the hard-join score.

## Step 1 - where selection changed

The complete ratio comparison is:

| benchmark | fixed ZS ref | e000, same seed/data | e033 | SUMO ref | e033 vs fixed ref |
|---|---:|---:|---:|---:|---|
| JOB-light | 1.077 | 1.160 | 1.037 | 1.201 | better |
| JOB | 2.353 | 2.065 | 2.483 | 1.816 | worse |
| JOB-complex | 6.928 | 6.469 | 6.645 | 5.032 | better |
| AP | 1.507 | 1.728 | 1.689 | 1.080 | worse |
| AP-aggregate | 1.473 | 1.642 | 1.623 | 1.082 | worse |
| PO | 1.186 | 1.158 | 1.023 | 1.028 | better |
| PO-index | 1.367 | 1.222 | 1.226 | 1.158 | better |

Thus the prediction that e033 would beat e000 on JOB and AP failed on JOB (2.065/6.469 -> 2.483/6.645). AP/AP-aggregate moved only 2.3%/1.2% in the predicted direction and remained 56%/50% worse than the SUMO reference. The IMDB 200k q50 was 1.491 versus 1.251 for the fixed reference, or 1.19x; it passes the 1.4x guard threshold of 1.751.

Subplex locates the cancellation. AP wrong picks rose 131 -> 134 while `Index Scan vs Seq Scan` regret fell only 206.39 -> 195.02 s (SUMO reference: 3.34 s). On JOB, wrong picks fell 90 -> 80 and loop-vs-Hash regret fell 108.46 -> 88.06 s, but `Index Scan vs Seq Scan` regret grew 5.85 -> 48.73 s; selected runtime rose 320.77 -> 385.73 s. On JOB-complex, wrong picks rose 21 -> 23 and `Nested Loop vs Hash Join` regret grew 97.20 -> 179.02 s. SUMO did help PO: wrong picks fell 49 -> 20 and the ratio reached the SUMO-reference level. But on PO-index, 51 -> 32 wrong picks did not improve runtime because `Merge Join vs Hash Join` regret grew 9.69 -> 37.13 s.

## Step 2 - how the model's behaviour changed

The predicted floor change occurred only partially. On the common 71,829 complex-workload subplans, e000's hard floor (minimum 98.82 ms; 36.6% of truths below it) disappeared, used prediction range rose from 30% to 50% of the truth's range, and the global shape slope rose 0.22 -> 0.32. However, the dominant mass grew from 3.9% at 135 ms to 4.9% at 155 ms, and curve L1 worsened 0.219 -> 0.322 dex. On the curve fit, e033's global slope is 0.414 versus 0.601 for the SUMO reference (whose L1 is 0.356 dex), so e033 changed shape without reproducing its selection margins.

The predicted lookup-scan correction failed. JOB Index Scans moved from slope -0.004 at ~137 ms to only 0.058 at ~85 ms and still form a 6.6-decade plateau; their long-runtime underprediction worsened 4.4x -> 5.6x. JOB-complex moved from slope -0.002 to 0.013 over the same 6.2-decade plateau, while long-runtime underprediction worsened 4.8x -> 8.6x. The SUMO reference is also compressed, but its corresponding slopes are higher (0.214 JOB, 0.077 JOB-complex) and its decisive tails are smaller. On AP, e033's Index-Scan slope actually fell 0.826 -> 0.550, consistent with the negligible AP ratio gain.

## Step 3 - whether the cause moved

The named architectural/supervision mechanism is only partly supported: the additive per-operator model removed the hard lower bound and improved PO, but it did not teach the lookup-scan response required for JOB. The raw-plan gap scan reinforces this. `Parent Relationship` fell from a derivable modelling gap with 0.0595 runtime-at-risk to `no effect` at 0.0485, but other derivable gaps worsened: `jit_paid_here` effect/risk rose 1.77x/0.0397 -> 4.29x/0.1046 and hash-spill effect/risk rose 2.28x/0.0470 -> 3.25x/0.0674. Filter checking also finds LIKE cost at 30.4 ns/row versus SUMO's 5.23, expected because the e000 workload has no LIKE/IN labels; this is not the shared-filter ranking cause.

A direct causal before/after check is unavailable. The counterfactual stage could not load the SUMO checkpoint (`load_model changed 0 of 166 tensors`), and decoded-input extraction failed with `KeyError: 'feature_statistics'`. Moreover, this is not a pure architecture control: relative to e000, SUMO also uses loop-aware features, shuffles training data, and adds a five-epoch warmup. Therefore the score and curve differences cannot isolate per-operator outputs from supervision, featurisation, or training order. The change did not act successfully through the complete cause named in the hypothesis: it moved the global floor, but not the decisive Index-Scan response.

## Explanation

The e000-recipe SUMO is not near the strong SUMO reference. Its additive readout gives much more dynamic output and separates physical operators well enough to match the reference on PO, but the same single-plan training workload still supplies no diverse lookup/loop ranking signal. It therefore replaces e000's narrow ~136 ms band with a wider but poorly ordered band: fewer JOB errors still cost more, JOB-complex loop-vs-Hash tails grow, and AP retains almost all Index-vs-Seq regret. This supports the data/config side of the hypothesis: the SUMO reference's hint-index data, PPV50-JIT inputs, and/or training protocol are necessary to its advantage; architecture and subplan supervision under the e000 recipe are not sufficient.

## Framework value

The score alone says only that e033 ties e000 within noise. Subplex showed why: the predicted floor mechanism moved, yet the decisive lookup-scan plateau did not and its costly bias worsened; it also separated a real PO benefit from new JOB scan and PO-index Merge-vs-Hash tails. That makes the near-tied score a refutation rather than evidence that SUMO's structure reproduced the reference advantage.

The framework fell short on the causal step: it could annotate SUMO and compute curves/gaps, but could not load this checkpoint for counterfactuals or decode its real inputs. A proposal was added to `SUBPLEX_FEEDBACK.md` to make SUMO checkpoint loading and run metadata compatible with step 3 and to fail the overall stage status when required sub-stages fail.
