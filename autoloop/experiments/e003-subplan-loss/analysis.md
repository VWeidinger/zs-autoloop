# e003-subplan-loss: analysis

## Verdict

**Confirmed for the stated AP/PO mechanism, but not promotable overall:** all predicted framework thresholds passed, while the score worsened from 1.808 to 1.843 (+1.9%, within seed noise) with 3 better / 3 worse / 1 same benchmarks and a 30.6% JOB-complex regression.

| benchmark | reference | subplan loss | change | verdict |
|---|---:|---:|---:|---|
| JOB-light | 1.077 | 1.060 | -1.6% | same |
| JOB | 2.353 | 2.474 | +5.2% | worse |
| JOB-complex | 6.928 | 9.047 | +30.6% | worse |
| AP | 1.507 | 1.354 | -10.1% | better |
| AP-aggregate | 1.473 | 1.666 | +13.1% | worse |
| PO | 1.186 | 1.088 | -8.3% | better |
| PO-index | 1.367 | 1.241 | -9.2% | better |

IMDB 200k q50 was 1.338 versus 1.251 reference (1.07x), below the 1.751 guard.

## Step 1 - where selection changed

The predicted AP `Index Scan vs Seq Scan` loss fell from 138.06 to 98.60 s, meeting the <100 s prediction; wrong picks fell 95 to 80. Across all AP decisive nodes, selected/optimal median errors moved from +0.118/+0.265 to -0.031/+0.216 dex. The flip report has 67 better, 52 worse and 103 same statements for a net -43.39 s.

The predicted PO `Index Nested Loop vs Merge/Hash Join` loss fell from 46.24 s (29 picks) to 2.01 s (7 picks), meeting the <32 s prediction; all PO wrong picks fell 35 to 31. PO flips were 23 better, 16 worse and 61 same, net -30.53 s. This is the intended operator-bias reduction, and AP 1.354 (<1.40) and PO 1.088 (<1.15) both met their ratio targets.

The gains did not transfer uniformly. AP-aggregate wrong picks rose 86 to 154; `Simple Aggregate vs Simple Aggregate` loss rose 48.78 to 105.41 s. JOB loop-vs-Hash loss rose 119.19 to 156.37 s and JOB-complex rose 224.94 to 334.36 s. On JOB-complex, wrong picks rose 21 to 27 and 18/27 now have both selected underestimation and optimal overestimation.

## Step 2 - how the model's behaviour changed

On complex subplans, the exact share within 0.02 dex of 741 ms fell from 31.8% to 1.52%, meeting the <15% prediction. The dominant mass point moved to 3.0 ms and contains 2.43% of predictions. The all-operator 669-ms flat region disappeared: the fitted curve now has slope 0.31 to its first breakpoint at 24.1 ms and slope 0.99 thereafter, meeting the <150-ms endpoint prediction.

Removing the floor did not make the whole curve more accurate: mean curve residual increased from 0.147 to 0.315 dex. Long Index Scans remain compressed (slope 0.18 over 0.04--22,842 ms), including a 1,948-ms plateau across 0.001--24,594 ms for `movie_info` scans. Thus direct subtree targets restored scale but left context-specific scan shapes wrong.

## Step 3 - whether the cause moved

Yes. The hypothesis named missing interior-node supervision as the cause, and adding subtree QLoss changed the predicted scan-size response without changing inputs. The forecast's 200k baseline was 0.002 versus 0.519 true; the harness did not produce a same-dataset after value. On the matched complex counterfactual, Seq Scan table-size elasticity moved from 0.0002 to 0.557 (truth 0.587), exceeding the >0.15 target.

The response overshot on other scans: Index Scan elasticity moved 0.046 to 0.726 (truth 0.355), and Index Only Scan 0.018 to 0.624 (truth 0.282). This supports supervision as the causal lever, but also shows that weight 10 does not preserve calibrated operator/context effects.

## Explanation

The change acted through the named cause. Direct interior-node labels removed the 741-ms collapse, restored scan table-size elasticity, and eliminated most AP and PO INL decisive regret. This is a confirmed framework mechanism rather than an unexplained score fluctuation.

It is not a model improvement overall. The new elasticity is too strong for Index and Index Only Scans, aggregate-wrapped scans reverse the standalone AP gain, and subtree QLoss does not solve the high-cardinality-error loop choices in JOB. Those side effects produce three material losses, especially JOB-complex, despite three target-aligned wins. Do not promote weight-10 subtree QLoss alone; next work should calibrate its weight/operator context before combining it with other features.

## Framework value

The score alone would label this a small regression and miss that every prespecified AP/PO causal threshold passed. Subplex separated the useful result—interior supervision removes the floor and restores elasticity—from the harmful result—scan-size overreaction and worse aggregate/loop decisive nodes. That distinction explains why AP and PO improved while AP-aggregate and JOB-complex regressed.

Subplex fell short of an exact before/after for the forecast's 200k elasticity: per-run step 3 covered only complex workload. The matched complex comparison is sufficient for the causal verdict, but the same-dataset value should be emitted automatically; this is proposed in `SUBPLEX_FEEDBACK.md`.
