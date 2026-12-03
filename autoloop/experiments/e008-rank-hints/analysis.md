# e008-rank-hints: analysis

## Verdict

Refuted: equal-weight Lambda ranking reduced JOB wrong picks but increased their severity, producing a
1.818 score (4 better / 3 worse benchmarks versus the reference), a refuted 3.382 JOB ratio, and an
IMDB 200k q50 guard violation. The predicted causal change cannot be assessed because subplex does
not support the `pm-zs_rank` model family.

| benchmark | reference | e000 seed-9 | e006 same data, pointwise | e008 | vs reference |
|---|---:|---:|---:|---:|---|
| JOB-light | 1.077 | 1.160 | 1.048 | 1.248 | worse |
| JOB | 2.353 | 2.065 | 2.288 | 3.382 | worse |
| JOB-complex | 6.928 | 6.469 | 8.560 | 7.257 | worse |
| AP | 1.507 | 1.728 | 1.316 | 1.187 | better |
| AP-aggregate | 1.473 | 1.642 | 1.262 | 1.360 | better |
| PO | 1.186 | 1.158 | 1.051 | 1.071 | better |
| PO-index | 1.367 | 1.222 | 1.158 | 1.237 | better |

The score changed 1.808 reference / 1.804 e000 / 1.703 e006 to 1.818. Thus e008 was 0.5% worse
than the reference and 6.7% worse than the same-data pointwise e006 model.

## Step 1 - where selection changed

Subplex step 1 is **not available (model family unsupported)**, so the preregistered decisive-node
loop-vs-Hash regret has no after value. The root prediction CSV does measure the other target: JOB
wrong picks fell from 90/108 in e000 (reference: 82) to 67/108, passing the predicted <75 threshold.
However, total JOB regret rose from 165.42 to 369.98 s and average surpassed-plan share fell from
0.845 to 0.760. The JOB ratio therefore worsened 2.065->3.382, crossing the >2.35 refutation threshold.

Direct SQL matching shows why the count is misleading. Relative to e000, 43 choices became faster,
46 became slower, and 19 were unchanged, for +204.56 s selected runtime. The ten largest e008 errors
accounted for 175.18 s; 34 picks ranked below more than ten actual alternatives, versus 14 in e000.
The ranking term therefore produced more exact-optimal picks but substantially worse tail choices.

## Step 2 - how the model's behaviour changed

Subplex step 2 is **not available (model family unsupported)**. Consequently the predicted JOB
long-Index-Scan underprediction change from 4.4x to <3.0x cannot be measured, and its >4.5x
refutation condition cannot be evaluated.

Root-level evaluation metrics moved adversely: JOB median q-error changed 1.541 e000 / 1.823 e006
to 2.406, Spearman 0.537 / 0.585 to 0.484, and NDCG@16 0.904 / 0.911 to 0.862. Selection metrics
show the same tail problem across join order: JOB-light regret rose 155.14->239.99 s and JOB-complex
296.28->338.94 s versus e000. These root metrics cannot localize the change to Index Scans.

## Step 3 - whether the cause moved

Subplex step 3 is **not available (model family unsupported)**. The predicted Hash-to-NL / NL-to-Hash
causal effects therefore remain at their e000 before-values of +0.002 / -0.011 dex with no e008
after-values; neither the <-0.05 / >+0.05 targets nor the “both within 0.02 dex” refutation condition
can be tested.

The available evidence does not establish that LambdaLoss acted through stronger sensitivity to the
Hash-versus-loop distinction. Its observable effect was a redistribution of root rankings toward
fewer but costlier JOB errors. Because the named cause was not measured, the experiment cannot
confirm that causal hypothesis even where the wrong-pick count improved.

## Explanation

Every preregistered quantity is accounted for below.

| quantity | before (e000) | e008 | prediction | outcome |
|---|---:|---:|---:|---|
| JOB wrong picks | 90 | 67 | <75; refuted >90 | passed |
| JOB loop-vs-Hash lost seconds | 108.46 s | not available | <80; refuted >115 | unassessable |
| JOB long Index-Scan underprediction | 4.4x | not available | <3.0x; refuted >4.5x | unassessable |
| Hash-to-NL / NL-to-Hash causal effect | +0.002 / -0.011 dex | not available | <-0.05 / >+0.05 | unassessable |
| JOB ratio | 2.065 | 3.382 | <1.85; refuted >2.35 | refuted |
| IMDB 200k q50 | 1.303 | 2.276 | <1.751; refuted >1.751 | refuted |

The likely observable failure is objective imbalance: equal regression and ranking weights improved
the exact-optimum hit count while permitting large tail-ranking and calibration errors. This is a
description of the root metrics, not a subplex causal verdict. The q50 guard limit is 1.4 * 1.251 =
1.751; e008's 2.276 is 30.0% over the limit and 81.9% over the reference q50.

The four reference wins were AP, AP-aggregate, PO, and PO-index, while all three join-order workloads
lost. Do not promote this model. A future ranking test must keep the plain Zero-Shot family and add
the ranking term behind a flag so subplex can measure the decisive pairs, scan curve, and operator
counterfactuals.

## Framework value

The prior subplex diagnosis supplied the precise hypothesis: flat long Index Scans and near-zero
Hash/loop counterfactual response motivated within-SQL ranking. For e008 itself, subplex added no
after-change evidence because annotation stops at the unsupported ranking model family. Root CSVs
could show that fewer wrong picks concealed 2.24x total JOB regret and much worse tail ranks, but
could not say which decisive operators caused those errors, whether the Index-Scan curve moved, or
whether Hash/loop sensitivity changed.

This coverage gap cost the analysis all three causal links and prevents an explained framework
result. `SUBPLEX_FEEDBACK.md` proposes support for `ZeroShotRankingModelConfig`; until then, ranking
experiments should be implemented within the supported plain Zero-Shot model family.
