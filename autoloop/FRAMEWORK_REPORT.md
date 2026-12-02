# How the subplex framework drove the experiments (generated, do not edit)

Built by `python -m autoloop.harness framework-report` from the hypotheses, analyses, results and the automatically recorded subplex commands of every agent phase.

## Framework use per agent phase

| phase | step 1 where | step 2 what | step 3 why | step 3 training (step 7) | guide/other |
|---|---|---|---|---|---|
| plan-r1 | 3 | 7 | 2 | 6 | 4 |
| analyse-e000-baseline-pgopt-proxy | 1 | 4 | 4 | 0 | 8 |
| analyse-e001-baseline-pgopt-full | 2 | 2 | 4 | 0 | 3 |
| analyse-e005-loop-feature | 1 | 1 | 3 | 0 | 2 |
| analyse-e002-scan-hints | 1 | 2 | 4 | 0 | 8 |
| analyse-e003-subplan-loss | 7 | 2 | 4 | 0 | 12 |
| analyse-e004-log-card | 4 | 1 | 3 | 0 | 1 |

## Experiments

### e000-baseline-pgopt-proxy

- **targeted (step 1):** -
- **behaviour (step 2):** -
- **cause (step 3):** -
- **change:** -
- **score:** 1.804297099910934
- **verdict:** **Inconclusive as a framework replication, but valid as the round's like-for-like proxy comparator:** the unchanged 40-epoch run scored 1.804 versus 1.808 for the historical reference (-0.2%, within noise), with 4 better / 3 worse benchmarks, but its per-benchmark picks and learned response function changed substantially and the human-written baseline hypothesis specified no predicted framework qu ...
- **what only subplex showed:** The score alone says the proxy reproduced the reference almost exactly. Subplex showed the opposite at the mechanism level: the prediction floor moved from about 759 to 138 ms, scan elasticities reappeared, per-benchmark tail errors traded off, and AP got worse while PO/JOB improved. It also showed why more wrong JOB picks could still save runtime and why the same wrong-pick count on JOB-light cou ...

### e001-baseline-pgopt-full

- **targeted (step 1):** -
- **behaviour (step 2):** -
- **cause (step 3):** -
- **change:** -
- **score:** 1.7674730056080379
- **verdict:** **Inconclusive baseline replication:** the unchanged model scored 1.767 versus 1.808 for the historical reference (-2.3%, below the approximately 5% noise threshold), with 4 better / 1 worse / 2 same benchmarks, but the human-written hypothesis specified no predicted framework quantities and the underlying behaviour changed in conflicting ways. The run finished normally (exit 0; gate passed). Its  ...
- **what only subplex showed:** Only subplex showed that an apparently similar baseline (q50 1.251 -> 1.252; score -2.3%) learned a qualitatively different function: the common prediction floor disappeared, scan/table-card elasticities recovered, output-column sensitivity doubled, and benchmark gains came from a few decisive-node loss reductions rather than uniformly better estimates. It also exposed the AP side effect: fewer wr ...

### e002-scan-hints

- **targeted (step 1):** where selection fails (subplex step 1) The pp3 reference makes 95/222 wrong access-path picks. In `_reference/ref-zs-pg_opt/report/summary.json`, 45 decisive `Index Scan vs Seq Scan` choices lose 138.06 s; the first four in `decisive_access_path_selection.csv` alone lose 69.29 s. Their cardinality errors are approximately zero, so this targets scan-cost bias rather than bad PG cards.
- **behaviour (step 2):** what the model does there (subplex step 2 = step4 code) `_reference/ref-zs-pg_opt/tmp/step4/ref-zs-pg_opt/subplex_access_path_selection/curve.txt` is flat at about 756 ms, with slope 0.001 and 71% of predictions at 741 ms. For true runtimes 1,532–24,644 ms, 111 material subplans containing 78.6% of runtime are underpredicted by 4.2x.
- **cause (step 3):** why: which input or training cause (subplex step 3) The training set labels aggregate query roots, not the scans that decide AP. The step-7 `training_evidence.txt` has only 1,233/71,829 (1.7%) labelled T2-d4 twins, while 27,106 (37.7%) have only unlabelled twins carrying 73.7% of SSE. Step 6 reports scan-root table-size elasticity 0.002 versus 0.519 true. Direct scan workloads should turn the exis ...
- **change:** On `agent/e002-scan-hints`, keep the model unchanged and add the non-IMDB `scan_only_s1_access_path_hints_stratified` workload for every available training database, alongside the pg-optimal roots. This changes only scan supervision and directly addresses the support gap.
- **score:** None
- **verdict:** **Refuted as a standalone intervention, although the targeted mechanism was confirmed:** the saved checkpoint met every AP/framework target and scored 1.708 versus 1.808, with 6 better / 1 worse benchmarks, but JOB-complex regressed 21.5%, violating the no-loss prediction and justifying the gate.
- **what only subplex showed:** The nominal 1.708 score alone would have suggested promotion. Subplex showed both why AP improved (constant-output removal and elasticity 0.0002 -> 0.601) and why promotion is unsafe (the complex Index Scan plateau fell to 82 ms and loop-vs-hash regret rose). It therefore separated a confirmed local mechanism from a refuted global intervention and validated the early-abort gate. Its shortfall was  ...

### e003-subplan-loss

- **targeted (step 1):** where selection fails (subplex step 1) The pp3 reference has 95 wrong AP picks and loses 138.06 s on decisive `Index Scan vs Seq Scan` choices. It also makes 35 wrong PO picks: `Index Nested Loop vs Merge Join` and `Index Nested Loop vs Hash Join` lose 25.09 s and 21.15 s, with 0% decisive-node >10x card error. These are model biases at interior operators, not merely wrong cardinalities (`_referen ...
- **behaviour (step 2):** what the model does there (subplex step 2 = step4 code) The complex-workload curve is flat near 759 ms through 669 ms actual runtime and puts 31.8% of all predictions at 741 ms. AP is even flatter: about 756 ms with 71% at 741 ms. PO stays flat near 751 ms through 767 ms actual (`_reference/ref-zs-pg_opt/tmp/step4/.../curve.txt`). Thus unlike query roots, the decisive interior nodes receive nearly ...
- **cause (step 3):** why: which input or training cause (subplex step 3) Step 7 shows trained roots at q50 1.053 but never-targeted interior subplans at q50 2.421. At T2-d4, only 1.7% have a labelled twin; 37.7% have only unlabelled twins and carry 73.7% of SSE. Step 6 puts 69.8% of squared log error on the 7.1% of subplans below 1 ms. The data contain these nodes and their runtimes, but the baseline loss supervises o ...
- **change:** On `agent/e003-subplan-loss`, enable subtree-runtime predictions and add their QLoss at weight 10 to the ordinary root loss. The implementation is default-off, aligns predictions and labels, and carries per-plan subplan lengths through validation. This converts each training query's interior nodes into direct targets without adding data or changing inference inputs.
- **score:** 1.8431040465492066
- **verdict:** **Confirmed for the stated AP/PO mechanism, but not promotable overall:** all predicted framework thresholds passed, while the score worsened from 1.808 to 1.843 (+1.9%, within seed noise) with 3 better / 3 worse / 1 same benchmarks and a 30.6% JOB-complex regression. | benchmark | reference | subplan loss | change | verdict | |---|---:|---:|---:|---| | JOB-light | 1.077 | 1.060 | -1.6% | same | | ...
- **what only subplex showed:** The score alone would label this a small regression and miss that every prespecified AP/PO causal threshold passed. Subplex separated the useful result—interior supervision removes the floor and restores elasticity—from the harmful result—scan-size overreaction and worse aggregate/loop decisive nodes. That distinction explains why AP and PO improved while AP-aggregate and JOB-complex regressed. Su ...

### e004-log-card

- **targeted (step 1):** where selection fails (subplex step 1) The pp3 reference makes 82/108 wrong JOB picks; decisive `Index Nested Loop vs Hash Join` and `Nested Loop vs Hash Join` choices lose 69.67 s and 49.52 s, and 75.6% of decisive nodes have >10x cardinality error. JOB-complex has 21 wrong picks, loses 123.75 s and 101.19 s on the same two loop pairs, and has 90.5% >10x card error (`_reference/ref-zs-pg_opt/repo ...
- **behaviour (step 2):** what the model does there (subplex step 2 = step4 code) On JOB, Index Scans from 0.003–11,330 ms are predicted near 771 ms with slope approximately zero; 41.4% sit at the 741 ms mass point. On JOB-complex, Index Scans from 0.024–34,368 ms are predicted near 776 ms with slope zero, and the material 1,590–17,998 ms band is underpredicted 4.4x (`subplex_job*_w_optimal_w_idxs/curve.txt`).
- **cause (step 3):** why: which input or training cause (subplex step 3) Linear RobustScaler statistics map Index-Scan `est_card` 1–100,000 into only about -0.05–0.05. Step 6 finds est-card elasticity 0.000 at Index/Index-Only scan roots versus 0.03/0.71 true, and calls this resolution loss. The model receives the cardinality but cannot resolve the range that separates lookup and full scans.
- **change:** On `agent/e004-log-card`, enable `use_log_input_card`. The flag remains default-off. Its scaler is fixed so logged cardinalities are centered at the training median and represented in base-10 decades; it no longer logs values and then applies the incompatible raw-cardinality scaler. No feature or data is added.
- **score:** 1.7550927765024578
- **verdict:** Refuted: log cardinalities restored part of the missing est-card response, but the targeted JOB/JOB-complex loop-vs-Hash regret and ratios worsened; against the reference the run won 3 benchmarks, lost 2, and tied 2.
- **what only subplex showed:** The score alone would rank e004 first and hide that both targeted join-order benchmarks regressed. Subplex separated a real input-level gain (positive est-card elasticity) from the harmful behavioural result: the prediction mass moved downward, the long-scan bias worsened, and the expensive loop-vs-Hash flips outweighed the recovered statements. It also located the unrelated PO gains that produced ...

### e005-loop-feature

- **targeted (step 1):** where selection fails (subplex step 1) The pp3 reference's dominant JOB errors are loop alternatives: `Index Nested Loop vs Hash Join` and `Nested Loop vs Hash Join` lose 69.67 s and 49.52 s. On JOB-complex the same pairs lose 123.75 s and 101.19 s; selected subtrees have median error -0.941 dex and 90.5% have >10x cardinality error (`_reference/ref-zs-pg_opt/report/summary.json`).
- **behaviour (step 2):** what the model does there (subplex step 2 = step4 code) JOB-complex Index Scans are flat near 776 ms across 0.024–34,368 ms. Nested Loops in the material 2,242–72,652 ms band are underpredicted 8.4x with 100% misses in that direction (`_reference/ref-zs-pg_opt/tmp/step4/ref-zs-pg_opt/subplex_job_complex_w_optimal_w_idxs/curve.txt`). The loop multiplicity is therefore not reflected in the predicted ...
- **cause (step 3):** why: which input or training cause (subplex step 3) The parser folds per-loop rows into `est_card`, but the reference featurization does not expose `est_loops`. Step 6 identifies lookup est-card/est-loops elasticity near zero versus 0.32–0.67 true and recommends separating loop count. This is missing input structure, distinct from e004's resolution test.
- **change:** On `agent/e005-loop-feature`, select the existing `PostgresEstWithNumLoops` featurization, adding `est_loops` as one plan-node input while leaving data, loss, and all other inputs unchanged. The default featurization remains unchanged.
- **score:** None
- **verdict:** **Refuted.** The killed checkpoint was better on 5 benchmarks and worse on 2 versus the pp3 reference, but it made both targeted JOB benchmarks and every predicted framework quantity worse; the epoch-20 JOB-mean gate correctly rejected the idea.
- **what only subplex showed:** The aggregate score alone would have suggested a small gain. Subplex showed that this came from AP/PO while the intended loop mechanism regressed: it connected negative loop elasticity to a surviving scan plateau, deeper Nested Loop underprediction, and larger loop-vs-Hash regret. That evidence also establishes that the gate stopped a causally failed change. The counterfactual report falls short o ...

