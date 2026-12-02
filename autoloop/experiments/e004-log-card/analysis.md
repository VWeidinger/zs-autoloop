# e004-log-card: analysis

## Verdict

Refuted: log cardinalities restored part of the missing est-card response, but the targeted JOB/JOB-complex loop-vs-Hash regret and ratios worsened; against the reference the run won 3 benchmarks, lost 2, and tied 2.

## Step 1 - where selection changed

The predicted JOB INL/NL-vs-Hash loss rose from 119.19 s to 136.22 s, above both the <85 s target and the >110 s refutation threshold. Wrong picks fell 82->74, but the diagnosis shifted toward selected-plan underestimation (40->48 including mixed cases), and selected-subtree median error moved 0.019->-0.452 dex. The two loop pairs changed as follows: Index Nested Loop vs Hash Join 69.67->98.94 s and Nested Loop vs Hash Join 49.52->37.28 s. There were 36 better and 30 worse statement flips, but the worse flips cost 94.29 s versus 80.30 s recovered, for +14.00 s net.

JOB-complex loop-vs-Hash loss rose from 224.94 s to 217.34 s: slightly lower, but above the <165 s target and >210 s refutation threshold. Its components changed 123.75->177.58 s for Index Nested Loop vs Hash Join and 101.19->39.76 s for Nested Loop vs Hash Join. Wrong picks rose 21->24, selected-plan-underestimation diagnoses rose 21->24, and selected-subtree median error worsened -0.941->-1.330 dex. Four statements improved by 61.08 s, but seven worsened by 83.81 s (+22.73 s net); step 28 alone regressed by 39.14 s from the optimal plan to rank 76/77.

The side-effect gains were elsewhere. PO wrong picks fell 35->33 and INL-vs-Merge/Hash loss fell 46.24->16.08 s; PO-idx wrong picks fell 64->55 and Merge-vs-Hash loss fell 47.40->26.43 s. These changes account for 36.23 s and 42.49 s net savings respectively.

## Step 2 - how the model's behaviour changed

On JOB, the predicted 41.4% Index Scan mass at 741 ms was replaced by a 25.2% mass at 112 ms, narrowly missing the <25% target for eliminating the dominant mass. The fitted scan response remained a plateau: slope -0.001->0.020 across 0.003--15,594 ms, with typical predictions falling from ~772 ms to roughly 100--136 ms. A new 4.5x-underprediction band covers 251--9,749 ms.

On JOB-complex, the predicted long-Index-Scan bias worsened from 4.4x under at 1,590--17,998 ms to 5.2x under at 236--17,998 ms, crossing the >4.0x refutation threshold instead of reaching <2.8x. Its plateau remained nearly flat (slope 0.00->0.01) while its level fell ~776->115 ms; the dominant mass changed from 43.0% at 741 ms to 19.6% at 112 ms. Thus log scaling changed prediction scale much more than runtime response.

## Step 3 - whether the cause moved

The change partially acted through the named cardinality-resolution cause. On the same complex-workload counterfactual, Index Scan / Index Only Scan est-card elasticity moved from -0.0004/0.000 to 0.130/0.133, versus truths 0.245/0.510. Both became positive, but IOS missed the predicted >0.15 and remained an under-reaction. The hypothesis's original standard-workload reference was 0.000/0.000 versus truths 0.030/0.712; subplex did not emit the standard-workload counterfactual for this run, so its exact after value is unavailable. The comparable complex slice nevertheless shows that the input became resolvable without producing enough sensitivity to remove the plateau.

## Explanation

Decade scaling made predictions respond to est-card, so the intervention did reach its proposed input cause. It did not teach the root-only QLoss the correct magnitude or context of that response. The scan curve stayed flat and its baseline collapsed from about 770 ms to 112--115 ms; long scans were therefore more underpredicted, especially inside complex loop plans. This increased Index-Nested-Loop-vs-Hash regret and worsened JOB/JOB-complex ratios from 2.353/6.928 to 2.444/7.351 rather than the predicted <2.10/<6.30.

All benchmark ratios were: JOB-light 1.077->1.022 (better), JOB 2.353->2.444 (worse), JOB-complex 6.928->7.351 (worse), AP 1.507->1.495 (same), AP-agg 1.473->1.465 (same), PO 1.186->1.069 (better), and PO-idx 1.367->1.193 (better). The geometric-mean score improved 1.808->1.755 (-2.9%), below the approximately 5% single-seed noise threshold and driven by PO/JOB-light side effects rather than the predicted JOB mechanism. IMDB 200k q50 improved 1.251->1.189 and passes the 1.751 guard. The score gain therefore does not confirm the hypothesis.

## Framework value

The score alone would rank e004 first and hide that both targeted join-order benchmarks regressed. Subplex separated a real input-level gain (positive est-card elasticity) from the harmful behavioural result: the prediction mass moved downward, the long-scan bias worsened, and the expensive loop-vs-Hash flips outweighed the recovered statements. It also located the unrelated PO gains that produced the aggregate score improvement. Subplex fell short by not producing the standard-workload counterfactual after value used by the hypothesis; only the same-dataset complex reference/run comparison was available. The existing proposal in `SUBPLEX_FEEDBACK.md` requests per-run counterfactuals for the hypothesis-declared dataset.
