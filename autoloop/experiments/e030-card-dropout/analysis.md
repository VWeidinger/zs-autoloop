# e030-card-dropout: analysis

## Verdict

**Refuted.** The seed-9 proxy worsened score 1.808 -> 1.869 (+3.4%) and won/lost 3/4
benchmarks against the reference. Long Index-Scan response improved, but the intended robust
statistics fallback did not: exact-input model q50 crossed the refutation line and JOB
loop-vs-Hash loss exceeded 150 s. IMDB-200k q50 was 1.304 and passes the 1.751 guard.

| predicted quantity | before | after | prediction | result |
|---|---:|---:|---:|---|
| JOB / JOB-cx loop-vs-Hash lost s | 119.19 / 224.94 | 168.21 / 203.71 | <110 / <210; refuted >150 / >270 | JOB refuted; JOB-cx pass |
| JOB / JOB-cx long Index-Scan bias | 4.4x / 4.8x under | 1.30x over / 2.60x under | both <4.0x; refuted if either >5.5x | both pass |
| lookup Index-Scan est-card elasticity | 0.054 | 0.052 | >0.03; refuted approximately 0 | threshold pass, no improvement |
| exact-input model q50 | 2.256 | 5.644 | <2.15; refuted >3.0 | refuted |
| score / IMDB-200k q50 | 1.808 / 1.251 | 1.869 / 1.304 | <1.76 / <1.751; refuted >1.95 / >1.751 | score miss; guard pass |

## Step 1 - where selection changed

Against the fixed Zero-Shot pg-opt reference:

| benchmark | reference ratio | e030 ratio | relative | verdict |
|---|---:|---:|---:|---|
| AP | 1.5067 | 1.6025 | +6.4% | worse |
| AP-aggregate | 1.4728 | 1.5561 | +5.7% | worse |
| PO | 1.1858 | 1.1285 | -4.8% | better |
| PO-index | 1.3668 | 1.2993 | -4.9% | better |
| JOB-light | 1.0766 | 1.0315 | -4.2% | better |
| JOB | 2.3526 | 2.9338 | +24.7% | worse |
| JOB-complex | 6.9280 | 7.2135 | +4.1% | worse |

JOB wrong picks rose 82 -> 87. The registered loop-vs-Hash pairs rose from 33 to 38 picks
and lost 119.19 -> 168.21 s, crossing the >150 s refutation line. Nested-Loop-vs-Hash
contributed 93.97 s and Index-Nested-Loop-vs-Hash 74.24 s. There were 29 better and 38
worse statement flips, saving 46.85 s but adding 137.00 s (+90.15 s net). The worst new
flips were statements 27 and 28 at +21.63/+21.12 s. The decisive-node >10x-card-error
share remained high at 75.6% -> 77.0%.

JOB-complex wrong picks also rose 21 -> 26, but loop-vs-Hash loss fell 224.94 -> 203.71 s,
narrowly passing the <210 s target. Four better flips saved 130.05 s, dominated by statement
1 (-70.30 s), while ten worse flips added 145.35 s; statements 28/20/26 alone added
39.14/28.17/26.15 s. The net was therefore still +15.29 s, and the >10x-card-error share
rose 90.5% -> 92.3%. This is a tail reshuffle, not a consistent robustness gain.

## Step 2 - how the model's behaviour changed

Against the same-seed e000 comparator used in the hypothesis, the registered curve target moved.
E000 JOB Index Scans had a 4.36x long-runtime underprediction band over 269--9,749 ms and
an almost flat slope (-0.004). E030 has no >=2x long underprediction band: above its 73-ms
break the fitted slope is 0.633 and fitted bias is 1.30x high. JOB-complex similarly moved
from 4.80x under over 273--34,368 ms and slope -0.002 to slope 0.509 above 317 ms and
2.60x under. Both <4x bias targets pass.

The added dynamic range was poorly calibrated. Index-Scan curve L1 error worsened from
0.104/0.106 dex on JOB/JOB-complex to 0.353/0.386 dex, and 21% of scan predictions still
sit near a 141-ms mass on both benchmarks. Better long-range slopes therefore did not produce
stable decisive margins: JOB loop regret worsened sharply even while JOB-complex regret improved.

## Step 3 - whether the cause moved

The named robust-fallback cause did not move successfully. Lookup Index-Scan est-card causal
elasticity was preserved, not improved: 0.0544 -> 0.0523 against 0.4318 truth. This stays
above the loose >0.03 threshold, but offers no evidence that dropout taught better use of
cardinality at the failing lookup nodes.

The decisive result is the decoded-input comparison. Exact-input model q50 worsened
2.256 -> 5.644, crossing the >3.0 refutation line, while the leave-one-out oracle remained
1.100. Q90 also worsened 3,624.5 -> 4,935.3. The input was unchanged and retained the same
oracle limit; the model became much worse at using it. Broad responses increased for `est_card`
(0.397 -> 0.494 dex/SD), table rows (0.280 -> 0.354), and subtree maximum table rows
(0.347 -> 0.410), but all remain classified as ignored relative to the runtime response.
This is stronger but miscalibrated sensitivity, not a useful statistics fallback.

The missing-feature scan confirms that no new information solved the problem: feature-identical
headroom stayed 601/1,713 groups carrying 22.9% of runtime. JIT remained a regime marker
(runtime-at-risk 0.1550 -> 0.1512), while derivable hash-spill risk increased 0.0470 -> 0.0872.
Counterfactual, missing-feature, and decoded-input stages completed without a model-code failure.

## Explanation

Training-only card dropout changed the learned shape, restoring long-range scan slopes while
preserving inference-time PG cards. It did not teach a robust substitute for bad cards. Instead,
it increased broad sensitivity to card and table features without calibrating that response,
more than doubled exact-input median error, and made costly JOB margins worse. The isolated
JOB-complex pair-regret improvement was cancelled by a few severe statement flips and did not
generalize to JOB, AP, or AP-aggregate.

The change therefore did not act successfully through the cause named in Step 3. It should not
be replicated or combined. A future robustness intervention needs explicit supervision or a
ranking/calibration constraint for wrong-card alternatives rather than stochastic card removal.

## Framework value

The score alone says only that e030 is 3.4% worse. Subplex separated a real positive shape change
(long Index-Scan slopes and biases) from failure of the proposed cause: the unchanged oracle and
5.644 model q50 locate the regression in model use, while decisive pairs show that improved
average scan response did not stabilize the costly loop-vs-Hash tails. The feature-gap scan also
showed increased sensitivity to a derivable spill regime that the aggregate score cannot expose.

Subplex supplied every preregistered after-value and the needed missing-input/model-input controls;
no additional framework proposal was required for this experiment.
