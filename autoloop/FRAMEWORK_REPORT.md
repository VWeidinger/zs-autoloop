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
| plan-r2 | 1 | 5 | 6 | 1 | 2 |
| analyse-e009-pg-cost | 4 | 1 | 3 | 0 | 5 |
| analyse-e010-subplan-w1 | 4 | 2 | 4 | 0 | 2 |
| analyse-e011-index-cond | 1 | 2 | 5 | 0 | 7 |
| analyse-e007-complex-hints | 2 | 2 | 4 | 0 | 4 |
| analyse-e006-hint-context | 3 | 3 | 2 | 0 | 13 |
| analyse-e008-rank-hints | 0 | 0 | 0 | 0 | 6 |
| plan-r3 | 4 | 5 | 5 | 0 | 3 |
| analyse-e014-subplan-w05 | 2 | 2 | 5 | 0 | 3 |
| analyse-e015-subplan-w2 | 8 | 5 | 4 | 0 | 5 |
| analyse-e013-outcol-prune | 5 | 3 | 0 | 0 | 11 |
| analyse-e016-skip-aggregate | 3 | 2 | 11 | 0 | 4 |
| analyse-e012-subplan-w1-full | 0 | 4 | 2 | 0 | 2 |
| plan-r4 | 4 | 2 | 3 | 7 | 4 |
| analyse-e019-outcol-prune-repl | 1 | 3 | 6 | 0 | 6 |
| analyse-e020-true-card-upper | 5 | 6 | 10 | 0 | 8 |
| analyse-e017-index-cond-repl | 4 | 4 | 10 | 0 | 6 |
| analyse-e018-complex-hints-repl | 2 | 0 | 8 | 0 | 3 |
| analyse-e021-operator-sum | 2 | 3 | 16 | 0 | 9 |
| analyse-e023-card-free | 5 | 6 | 6 | 0 | 10 |
| analyse-e024-trim-db-outliers | 4 | 2 | 7 | 9 | 6 |
| analyse-e022-child-attention | 0 | 2 | 17 | 0 | 17 |
| plan-r5 | 6 | 0 | 4 | 1 | 15 |
| analyse-e031-predicate-set | 3 | 7 | 6 | 0 | 7 |
| analyse-e030-card-dropout | 2 | 6 | 8 | 0 | 4 |
| analyse-e032-monotone-card | 3 | 3 | 8 | 0 | 6 |
| analyse-e025-operator-sum-repl | 1 | 1 | 9 | 0 | 5 |
| analyse-e027-startup-mask | 5 | 9 | 7 | 0 | 16 |
| analyse-e028-startup-per-loop | 22 | 11 | 5 | 0 | 17 |
| analyse-e029-operator-experts | 2 | 1 | 8 | 0 | 6 |
| analyse-e026-child-attention-repl | 2 | 1 | 8 | 0 | 5 |
| plan-r6 | 1 | 2 | 3 | 0 | 5 |
| analyse-e037-true-card-index-cond | 8 | 4 | 8 | 4 | 10 |
| analyse-e036-true-card-repl | 1 | 3 | 7 | 1 | 15 |
| analyse-e033-sumo-baseline-proxy | 3 | 5 | 3 | 1 | 6 |
| analyse-e034-complex-data | 4 | 30 | 7 | 11 | 11 |
| analyse-e035-complex-data-true-card | 9 | 3 | 3 | 20 | 10 |
| plan-r7 | 3 | 3 | 9 | 4 | 7 |
| analyse-e038-baseline-seeds | 5 | 5 | 7 | 0 | 6 |
| analyse-e039-true-card-shuffle | 5 | 1 | 7 | 10 | 9 |
| analyse-e040-true-est-mix | 5 | 1 | 4 | 12 | 9 |
| analyse-e041-true-est-blend | 5 | 3 | 10 | 8 | 7 |
| analyse-e042-log-ndistinct-true | 2 | 2 | 5 | 6 | 7 |
| analyse-e043-operator-sum-true | 1 | 2 | 5 | 5 | 19 |
| plan-r8 | 2 | 4 | 4 | 1 | 3 |
| analyse-e046-loop-input-control | 4 | 2 | 5 | 3 | 8 |
| analyse-e045-lookup-data-control | 2 | 2 | 4 | 2 | 8 |
| analyse-e044-loop-aware-rich | 2 | 3 | 4 | 4 | 8 |
| plan-r9 | 0 | 1 | 3 | 3 | 7 |
| analyse-e047-loop-aware-full | 1 | 3 | 3 | 3 | 8 |
| analyse-e048-loop-count-only | 1 | 2 | 2 | 3 | 6 |
| analyse-e049-rows-per-loop-only | 1 | 0 | 1 | 5 | 3 |
| analyse-e050-loop-aware-scan-hints | 4 | 4 | 3 | 11 | 7 |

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

### e006-hint-context

- **targeted (step 1):** where selection fails (subplex step 1) The reference `report/summary.json` has 82/108 wrong JOB picks. `Index Nested Loop vs Hash Join` and `Nested Loop vs Hash Join` lose 69.67 s and 49.52 s; 75.6% of decisive nodes have a >10x cardinality error. Seed-9 e000 still loses 62.71+45.75=108.46 s on these pairs.
- **behaviour (step 2):** what the model does there (subplex step 2 = step4 code) In e000 `subplex_job_w_optimal_w_idxs/curve.txt`, Index Scans are flat at about 136 ms from 0.003--9,749 ms. The 214 long scans are underpredicted 4.4x and carry 54.6% of runtime.
- **cause (step 3):** why: which input or training cause (subplex step 3) The step-7 `training_evidence.txt` says only 1.7% of complex IMDB subplans have a labelled T2-d4 twin; 37.7% have only unlabelled twins and they carry 73.8% of SSE. Round-1 scan-only labels fixed AP but raised JOB-complex loop-vs-Hash regret, showing that labels need their join context. In e000 `comparison.csv`, lookup Index-Scan est-card elastic ...
- **change:** Train the unchanged Zero-Shot QLoss on non-IMDB `workload_200k_s1_full_hints_idx` roots in addition to PG-optimal roots. These are complete alternative plans, so the added supervision retains loop and join context. Branch `agent/e006-hint-context` changes no default behavior.
- **score:** 1.7026523631210027
- **verdict:** Inconclusive: the score improved 1.804->1.703 and the run won 6/7 benchmarks against the historical reference, but it missed every positive causal target, refuted the est-card mechanism, and worsened JOB/JOB-complex against the same-seed e000 comparator.
- **what only subplex showed:** The score alone suggests a strong 6/1 result. Subplex showed that fewer JOB errors concealed worse costly flips, the preregistered loop regret barely moved, the long-scan plateau persisted, the causal elasticity moved in the wrong direction, and JOB-complex paid a 113.25 s parent-relative penalty. It also separated a plausible AP size-response improvement from the failed lookup-cardinality mechani ...

### e007-complex-hints

- **targeted (step 1):** where selection fails (subplex step 1) The reference has 21 wrong JOB-complex picks and ratio 6.931. INL-vs-Hash and NL-vs-Hash lose 123.75 s and 101.19 s; selected decisive subtrees are underpredicted by 0.941 dex and 90.5% have >10x cardinality error. E000 still loses 84.99+97.20=182.19 s on these two pairs.
- **behaviour (step 2):** what the model does there (subplex step 2 = step4 code) E000 `subplex_job_complex_w_optimal_w_idxs/curve.txt` shows long subplans underpredicted 5.4x; Index Scans are flat near 136 ms across 0.024--34,368 ms and long ones are 4.8x low.
- **cause (step 3):** why: which input or training cause (subplex step 3) At T2-d4, 60.5% of complex subplans have no training twin and only 1.7% have a labelled twin (`training_evidence.txt`). The baseline trains only PG-optimal roots, whereas `full_qo_complex_workload_200k_s1` supplies complete alternative many-join plans. The same e000 counterfactual gives lookup Index/Index-Only est-card elasticity 0.054/0.021 vs 0 ...
- **change:** Add only the non-IMDB full complex-QO candidate workload to ordinary root QLoss training. This isolates context-matched training coverage from e006's general hinted workload.
- **score:** 1.570180497800587
- **verdict:** **Inconclusive.** The score improved from 1.808 to 1.570 (-13.2%) with 6 better / 1 worse benchmarks against the reference, but the targeted JOB-complex regret, long-subplan bias, and lookup elasticities all missed their predictions. The gain therefore did not act through the named cause. | benchmark | reference | e000 seed-9 | e007 | vs reference | |---|---:|---:|---:|---| | JOB-light | 1.077 | 1 ...
- **what only subplex showed:** The 1.570 score and 6/1 benchmark count suggest a strong win, but subplex showed that the intended JOB-complex mechanism failed: both elasticity targets missed, the long-node detector crossed its refutation threshold, and loop-vs-Hash regret rose. It also localized the unexpected benefit to costly AP/PO decisive pairs rather than uniform calibration. This prevents a false confirmation based on the ...

### e008-rank-hints

- **targeted (step 1):** where selection fails (subplex step 1) E000 makes 90/108 wrong JOB picks and loses 108.46 s on INL/NL-vs-Hash decisive pairs. The issue is the relative order of alternatives of one SQL, while ordinary QLoss spends most supervision on absolute runtime across unrelated queries.
- **behaviour (step 2):** what the model does there (subplex step 2 = step4 code) E000's JOB Index Scans are flat around 136 ms over 6.5 decades and long scans are 4.4x low (`subplex_job_w_optimal_w_idxs/curve.txt`), compressing runtime differences between candidate plans.
- **cause (step 3):** why: which input or training cause (subplex step 3) The e000 `discrete_comparison.csv` counterfactual barely reacts when Hash Join is relabelled as Nested Loop (+0.002 dex) or vice versa (-0.011 dex), while the observed true Nested-vs-Hash effect is -0.245 dex. Full hints provide 50 alternatives per SQL, but e006 still uses only pointwise QLoss.
- **change:** On the same PG-optimal plus full-hint roots as e006, optimize equal-weight Log1pQLoss and LambdaLoss within 16-plan SQL groups. Tied groups contribute differentiable zero instead of NaN; two focused tests cover the guard. Default Zero-Shot behavior is unchanged.
- **score:** 1.8175532308364426
- **verdict:** Refuted: equal-weight Lambda ranking reduced JOB wrong picks but increased their severity, producing a 1.818 score (4 better / 3 worse benchmarks versus the reference), a refuted 3.382 JOB ratio, and an IMDB 200k q50 guard violation. The predicted causal change cannot be assessed because subplex does not support the `pm-zs_rank` model family. | benchmark | reference | e000 seed-9 | e006 same data, ...
- **what only subplex showed:** The prior subplex diagnosis supplied the precise hypothesis: flat long Index Scans and near-zero Hash/loop counterfactual response motivated within-SQL ranking. For e008 itself, subplex added no after-change evidence because annotation stops at the unsupported ranking model family. Root CSVs could show that fewer wrong picks concealed 2.24x total JOB regret and much worse tail ranks, but could not ...

### e009-pg-cost

- **targeted (step 1):** where selection fails (subplex step 1) PO-with-indexes has 64 wrong reference picks and ratio 1.367. Merge-vs-Hash alone loses 47.40 s, yet only 4.7% of decisive nodes have >10x cardinality error: this is model bias. E000 has 51 wrong picks; its top Hash-vs-INL and Merge-vs-Hash pairs still lose 18.48 s and 9.69 s.
- **behaviour (step 2):** what the model does there (subplex step 2 = step4 code) E000 `subplex_physical_operator_w_idx/curve.txt` has a near-flat low-runtime region (slope 0.05 from 0.093--190 ms) and overpredicts those subplans 29.1x. Operator alternatives are poorly separated.
- **cause (step 3):** why: which input or training cause (subplex step 3) `comparison.csv` reports pg-cost causal elasticity 0 because Zero-Shot does not receive it, versus 0.497 true for Index Scan and 0.759 for INL. PostgreSQL cost itself scores 1.15 on PO-idx, and SUMO's optimizer-informed features score 1.16, so this missing signal directly matches the decisive mode.
- **change:** Use existing default-off `PostgresEstWithPGCost`, adding `pg_cost` to each plan node and changing nothing else. This isolates the optimizer signal from training-data and loss changes.
- **score:** None
- **verdict:** **Refuted as a causal hypothesis; the nominal score gain is inconclusive.** The killed checkpoint won 6 benchmarks and lost 1 against the pp3 reference, but it ignored `pg_cost`, retained the PO-index plateau, missed the PO-index ratio target, and worsened PO-index versus the seed-9 proxy comparator.
- **what only subplex showed:** The score alone would call this the strongest checkpoint so far. Subplex showed why that conclusion is unsafe: the added input had essentially zero causal elasticity, the targeted curve stayed flat, PO-index worsened against the like-for-like seed-9 proxy, and a new aggregate-root regret mode hid behind fewer wrong picks. It also showed that the apparent score gain came mainly from AP/AP-aggregate ...

### e010-subplan-w1

- **targeted (step 1):** where selection fails (subplex step 1) Reference AP loses 138.06 s on 95 wrong picks, chiefly Index-vs-Seq with 0% >10x card error. Weight-10 subtree supervision cut that regret to 98.60 s but raised JOB-complex loop-vs-Hash regret from 224.94 s to 334.36 s. This is a supervision-strength trade-off, not a missing-input result.
- **behaviour (step 2):** what the model does there (subplex step 2 = step4 code) Weight 10 removed the complex 741-ms mass (31.8% to 1.5%) and moved the endpoint to 24 ms, but its curve L1 worsened 0.147 to 0.315 dex. E000 still has an 11.8% mass near 129 ms on JOB-complex and flat Index Scans, leaving room for a lower-dose subtree signal.
- **cause (step 3):** why: which input or training cause (subplex step 3) Interior subplans are never targets: training q50 is 1.053 on roots versus 2.421 on interiors (`training_evidence.txt`). E003 moved Seq-Scan size elasticity from 0.0002 to 0.557 (truth 0.587), confirming the mechanism, but its 10x auxiliary loss over-weighted context-free subtree labels.
- **change:** Reuse the tested optional subtree-runtime loss at weight 1 instead of 10. The default remains off; this is a dose test of the confirmed supervision mechanism.
- **score:** 1.6330714285653094
- **verdict:** **Confirmed at proxy scale:** weight-1 subtree supervision met the score and all prespecified framework targets and won 7 / lost 0 benchmarks against the pp3 reference. The one-seed result still needs replication before promotion. | benchmark | reference | e000 seed-9 | e010 weight 1 | vs reference | |---|---:|---:|---:|---| | JOB-light | 1.077 | 1.160 | 1.042 | -3.2%, better | | JOB | 2.353 | 2.0 ...
- **what only subplex showed:** The score alone says only that e010 won all benchmarks. Subplex showed the mechanism: interior supervision restored the intended elasticity, removed the floor, and shifted regret away from a few expensive AP and JOB-complex picks. It also exposed what the score hides: AP wrong-pick count rose, curve calibration worsened, scan operators other than Seq Scan over-react, and one JOB-complex statement  ...

### e011-index-cond

- **targeted (step 1):** where selection fails (subplex step 1) AP has 95 wrong reference picks and loses 138.06 s on Index-vs-Seq with no >10x cardinality error. E000 is worse at 131 wrong picks and 206.39 s lost, so the model cannot reliably identify when an index predicate makes an Index Scan preferable.
- **behaviour (step 2):** what the model does there (subplex step 2 = step4 code) The reference AP curve is flat near 756 ms from 86--24,644 ms. In e000 JOB, lookup-heavy Index Scans remain flat near 136 ms across 0.003--9,749 ms and long scans are underpredicted 4.4x.
- **cause (step 3):** why: which input or training cause (subplex step 3) The default filter encoding includes only the comparison operator, although parsed plans already mark `is_index_cond`. Step 6 finds lookup Index/IOS est-card elasticity 0.054/0.021 vs 0.432/0.390 true, and the verified report identifies missing lookup/index statistics as a cause. The condition role is a cheap existing discriminator for that slice ...
- **change:** Use existing default-off `PostgresEstWithIsIndexCond`. On this branch only, categorical encoding also accepts the lowercase boolean keys already present in the official feature-statistics file; focused tests preserve the existing title-case path. Default featurization behavior is unchanged.
- **score:** 1.5457035826452505
- **verdict:** **Inconclusive.** The score improved from 1.808 to 1.546 (-14.5%) with 7 better / 0 worse benchmarks against the reference, and the Step-1 and Step-2 targets moved, but the predicted lookup est-card elasticities did not. The gain therefore cannot be attributed to the named Step-3 cause.
- **what only subplex showed:** Subplex showed what the 7/0 score hid: AP gained by removing expensive tails despite 72 statement regressions and nearly unchanged wrong-pick count versus the reference; the declared elasticity cause did not move enough; and the lookup plateau remains. That prevents a false confirmation based on the score alone. The framework fell short because Step 3 cannot toggle `is_index_cond` or report its ef ...

### e012-subplan-w1-full

- **targeted (step 1):** where selection fails (subplex step 1) The reference loses 138.06 s on AP Index Scan vs Seq Scan and 224.94 s on JOB-complex loop-vs-Hash choices. E010 weight-1 subtree supervision reduced these to 74.65 s and 165.06 s, respectively, while improving all seven benchmark ratios and the geometric score by 9.7%. This is the only round-2 score gain whose named subplex mechanism also moved.
- **behaviour (step 2):** what the model does there (subplex step 2 = step4 code) In `e010/.../curve.txt`, the JOB-complex dominant mass fell to 2.7%, but long Index Scans still compress to slope 0.44 over 113--34,368 ms and long Index Nested Loops remain 5.9x underpredicted. The replication should preserve the removed floor and the reduced costly-tail regret across seeds.
- **cause (step 3):** why: which input or training cause (subplex step 3) Only 1.7% of reference T2-d4 training twins are labelled roots; 37.7% have only unlabelled twins and carry 73.8% of SSE. E010 directly changed the predicted cause: Seq-Scan table-size elasticity moved from 0.0002 to 0.588, equal to the 0.587 truth (`comparison.csv`).
- **change:** Promote the exact optional weight-1 subtree QLoss from e010 to two new seeds and 40 epochs. No new factor is introduced. The default remains unchanged and the branch contains the tested e003/e010 implementation.
- **score:** 1.8611583267099214
- **verdict:** **Refuted as a full-run promotion:** both seeds reproduced the predicted curve and elasticity changes, but neither met the score target, both lost AP and AP-aggregate, and seed 11 crossed the JOB-complex regret and score refutation thresholds. Seed 10 won 2 / lost 2 benchmarks and seed 11 won 3 / lost 3; the mean won 2 / lost 3 against the pp3 reference. | benchmark | reference | e010 parent | see ...
- **what only subplex showed:** The mean score alone would label e012 worse and hide that the intended supervision pathway replicated in both seeds. Subplex separated that real causal change from the failed outcome: the floor share, long-INL bias, and Seq-Scan elasticity all passed, while decisive-pair analysis located the failure in expensive AP Index Scans and a seed-specific loop tail. It also showed that wrong-pick counts an ...

### e013-outcol-prune

- **targeted (step 1):** where selection fails (subplex step 1) AP loses 138.06 s on Index Scan vs Seq Scan with 0% decisive-node cardinality errors over 10x. PO-index loses 47.40 s on Merge Join vs Hash Join with only 4.7% such errors. These are model biases rather than failures inherited from PostgreSQL cardinalities.
- **behaviour (step 2):** what the model does there (subplex step 2 = step4 code) The reference AP curve is flat near 756 ms over 86--24,644 ms and underpredicts long scans 4.2x. The PO-index curve puts 25.0% of predictions at the same 741-ms mass. Both slices receive propagated output-column representations that can dominate the weak physical signal.
- **cause (step 3):** why: which input or training cause (subplex step 3) Multiplying output-column n_distinct by 10 moves 34.8% of reference predictions despite a true effect near zero; it moves 55.2% of Index Scans and 47.8% of Merge Joins (`invariance_monotonicity.csv`). E010 worsens the overall violation to 48.3%, so this cause is independent of its useful subtree supervision.
- **change:** Enable the existing `apply_outcol_pruning` flag on otherwise unchanged plain Zero-Shot. It removes unrealistic projected columns before graph construction, reducing the spurious output-statistics path while retaining filter-column statistics. The default remains off.
- **score:** 1.617177725337471
- **verdict:** **Inconclusive.** The score improved 1.808 to 1.617 (-10.6%) with 4 better / 2 worse / 1 same benchmarks and the AP behavior moved, but the predicted output-statistics cause has no after-value. The flag's model code failed while featurizing an extracted physical-operator subplan, so PO-index steps 1--2 and all of step 3 are missing. A score gain without that causal measurement is not confirmed. Th ...
- **what only subplex showed:** Only subplex showed that the AP gain came from 138.06 to 54.76 s less costly Index-vs-Seq regret while wrong picks increased, and that the formerly flat long-scan response reversed into a 2.2x overprediction band. The score alone would have labeled the run a broad success and hidden both the JOB regression and the unverified cause. Subplex also exposed a real scope defect in the model change: proj ...

### e014-subplan-w05

- **targeted (step 1):** where selection fails (subplex step 1) Weight-1 subtree supervision reduced AP Index-vs-Seq regret from 138.06 to 74.65 s and JOB-complex loop-vs-Hash regret from 224.94 to 165.06 s. It also increased AP wrong picks from 95 to 116, showing that it repairs expensive tails while leaving a calibration trade-off.
- **behaviour (step 2):** what the model does there (subplex step 2 = step4 code) E010 removes the reference's 29.5% JOB-complex floor mass, but its Index-Scan residual spread remains 3.3x and the curve under-reacts with slope 0.44 above 113 ms. A lower dose may retain the removed floor without pushing inexpensive subplans as far.
- **cause (step 3):** why: which input or training cause (subplex step 3) E010 confirms missing subtree labels as a cause by moving Seq-Scan table elasticity 0.0002->0.588 (truth 0.587). It overshoots lookup Index/Index-Only table elasticities to 0.873/0.902 versus 0.160/0.129 true. This experiment tests whether half weight improves that causal calibration.
- **change:** Use the tested optional subtree-runtime loss at weight 0.5 instead of e010's 1.0. This is a one-factor dose experiment; the default remains off.
- **score:** 1.8256576012045849
- **verdict:** **Refuted as a dose improvement.** Half-weight supervision moved the named table-size elasticities in the predicted direction and retained the JOB-complex loop-vs-Hash gain, but AP regret and the JOB-complex Index-Scan spread crossed their refutation thresholds. The run won 3, lost 3, and tied 1 benchmark against the pp3 reference; its 1.826 score missed the <1.75 prediction. | benchmark | referen ...
- **what only subplex showed:** The 1.826 score alone would describe a near-baseline failed run. Subplex showed the more useful result: the dose controlled the intended causal elasticity and retained both floor removal and the JOB-complex loop-vs-Hash gain, but AP tails and within-Index-Scan dispersion dominated the score. This separates a real framework-only calibration finding from a rejected plan-selection change and identifi ...

### e015-subplan-w2

- **targeted (step 1):** where selection fails (subplex step 1) E010 weight 1 leaves 90.76 s of JOB and 165.06 s of JOB-complex loop-vs-Hash regret. Those nodes still have 74.4% and 85.0% cardinality errors over 10x, so the remaining costly tail is the clearest place where stronger subtree supervision might buy ranking signal.
- **behaviour (step 2):** what the model does there (subplex step 2 = step4 code) On E010 JOB-complex, long Index Scans compress to slope 0.44 over 113--34,368 ms; Index Nested Loops from 6,323--72,635 ms are 5.9x underpredicted and nearly plateau at ~3,000 ms. Weight 2 tests whether the response can be strengthened before the harmful weight-10 regime seen in e003.
- **cause (step 3):** why: which input or training cause (subplex step 3) E010 lookup Index/Index-Only response to the coupled loops+card intervention is only 0.060/0.207 versus 0.569/0.615 true (`comparison.csv`). Subtree labels contain this non-IMDB runtime signal; weight 2 should increase its use, while weight 10 previously over-weighted context-free labels.
- **change:** Use the tested optional subtree-runtime loss at weight 2.0. This changes only the dose relative to e010, remains below the refuted weight 10, and leaves the default off.
- **score:** 1.7432398159868814
- **verdict:** **Refuted as a dose improvement:** weight 2 worsened the score by 6.8% against weight 1, missed the score and lookup-elasticity predictions, and won 4 / lost 3 benchmarks against the pp3 reference. It did improve the targeted JOB-complex tail, but not through the complete cause named in Step 3. | benchmark | reference | e010 weight 1 | e015 weight 2 | vs reference | vs e010 | |---|---:|---:|---:|- ...
- **what only subplex showed:** The score alone presents a modest 1.743 result. Subplex showed that it combines a 24.2% JOB-complex gain over e010 with 37.2% AP and 24.5% AP-aggregate regressions, and that the apparent loop improvement came from two tail flips while the named lookup elasticity missed. It also exposed the new five-decade Index-Scan plateau and the single JOB-light tail, which benchmark-level ratios cannot disting ...

### e016-skip-aggregate

- **targeted (step 1):** where selection fails (subplex step 1) AP loses 138.06 s on Index Scan vs Seq Scan with no decisive-node cardinality errors over 10x. JOB-complex loses 224.94 s on loop-vs-Hash nodes. Both contain aggregate-less scan subplans even though every reference training root is a Simple Aggregate.
- **behaviour (step 2):** what the model does there (subplex step 2 = step4 code) The reference AP curve plateaus near 756 ms over 86--24,644 ms and has 71.1% of predictions at the 741-ms mass. JOB-complex Index Scans plateau near 776 ms over 0.024--34,368 ms. Wrapping the same scan in an aggregate changes the estimate by +0.676 dex, exposing root-token dependence.
- **cause (step 3):** why: which input or training cause (subplex step 3) Scan roots have table-size elasticity 0.0002 versus 0.587 true because only aggregate roots are labelled. The verified step-6 report shows the no-aggregate model tracks scan table size at 0.42--0.47 versus 0.52--0.59 true. Removing the top aggregate should create the missing labelled scan/join roots without adding test data.
- **change:** Enable the existing `skip_top_aggregation` flag on otherwise unchanged Zero-Shot. This is an architecture/training-view intervention on the diagnosed root-support cause; the default stays off.
- **score:** 1.7148709765191
- **verdict:** **Refuted as a standalone intervention, although the AP/root-support mechanism was confirmed:** the score improved from 1.808 to 1.715 (-5.1%) and the predicted AP floor, regret, and causal elasticity targets passed, but the JOB-complex plateau crossed its refutation threshold and loop-vs-Hash regret worsened. Against the reference, 2 benchmarks improved, 2 worsened, and 3 were the same. | benchma ...
- **what only subplex showed:** The 1.715 score and passing q-error guard alone would suggest promotion. Subplex showed that the gain has a real causal basis—elasticity 0.0002 -> 0.439, removal of aggregate dependence, and AP regret 138.06 -> 16.81 s—but also that this is a local repair. It exposed the unchanged 0.024--34,368 ms JOB-complex plateau and the concentration of losses in a few loop decisions, which the aggregate scor ...

### e017-index-cond-repl

- **targeted (step 1):** where selection fails (subplex step 1) The reference AP loses 138.06 s on Index-vs-Seq with 0% >10x cardinality error. E011 reduced this to 39.53 s and scored 1.546 (7/0), but it has only seed 9 and therefore is not yet a result.
- **behaviour (step 2):** what the model does there (subplex step 2 = step4 code) E000's JOB Index Scans are flat near 136 ms over 0.003--9,749 ms and long scans are 4.4x low. E011 removed that long-scan bias band, although its plateau stayed near 134 ms.
- **cause (step 3):** why: which input or training cause (subplex step 3) E011 lookup Index/IOS est-card elasticity was only 0.085/0.012 versus 0.432/0.390 true, so the score gain did not follow the preregistered cardinality-response cause. Replication distinguishes a stable index-condition discrimination effect from seed noise; the framework still lacks a direct flag toggle.
- **change:** Exact seed-10 replication of e011's `PostgresEstWithIsIndexCond` recipe and committed lowercase boolean encoding fix, on branch `agent/e017-index-cond-repl`. No model or data factor changes.
- **score:** 1.5993119805717322
- **verdict:** Inconclusive: seed 10 reproduced the score and AP decisive-regret gains, but not the predicted JOB long-Index-Scan bias removal; the run was 5 better / 0 worse / 2 same against the reference and passed the IMDB q-error guard.
- **what only subplex showed:** The score alone would call this a successful two-seed replication. Subplex showed the narrower result: AP decisive regret replicated almost exactly, but the Step-2 long-scan correction did not, the wrong-pick diagnosis reversed between seeds, and lookup cardinality elasticity collapsed toward zero. That prevents a causal confirmation despite the score gain. The framework fell short at the decisive ...

### e018-complex-hints-repl

- **targeted (step 1):** where selection fails (subplex step 1) Reference JOB-complex loses 224.94 s on loop-vs-Hash and 90.5% of decisive nodes have >10x card error. E007 scored 1.570, but its loop-vs-Hash regret was 188.18 s versus 182.19 s for e000; AP lost only 8.43 s and supplied the unexpected gain.
- **behaviour (step 2):** what the model does there (subplex step 2 = step4 code) E000 long JOB-complex subplans are 5.4x low and Index Scans plateau near 136 ms over 0.024--34,368 ms. E007 worsened the long-subplan bias to 5.8x while collapsing AP regret.
- **cause (step 3):** why: which input or training cause (subplex step 3) Only 1.7% of complex T2-d4 twins are labelled. Adding complex candidate roots changed ranking margins but lookup Index/IOS elasticity reached only 0.130/0.001 versus 0.432/0.390 true, so it did not teach the intended cardinality response.
- **change:** Exact seed-10 replication of e007: default roots plus non-IMDB full complex-QO roots, unchanged plain Zero-Shot architecture on `agent/e018-complex-hints-repl`.
- **score:** 1.6802051016249453
- **verdict:** **Refuted as a replication.** Seed 10 retained a nominal score gain, 1.804 e000 -> 1.680 (-6.9%), and had 5 better / 1 worse / 1 same benchmarks against the historical reference, but AP regret crossed the predeclared >100 s refutation line and JOB-complex regressed. The failed lookup response did reproduce, so the remaining score gain is not a confirmed effect of the named cause. | benchmark | ref ...
- **what only subplex showed:** The score alone would call both seeds wins over e000. Subplex showed instead that the largest e007 benefit was not reproducible, localized e018's regressions to AP Index-vs-Seq and JOB-complex loop-vs-Hash choices, and verified that the causal lookup response collapsed to zero. The decoded-input oracle further showed that this is chiefly a model/training-use gap, not an input-resolution ceiling. S ...

### e019-outcol-prune-repl

- **targeted (step 1):** where selection fails (subplex step 1) Reference AP loses 138.06 s on Index-vs-Seq with 0% >10x card error. E013 reduced this to 54.76 s and scored 1.617, but worsened JOB and JOB-light and has only seed 9.
- **behaviour (step 2):** what the model does there (subplex step 2 = step4 code) The reference AP curve is flat near 756 ms and 4.2x low on long scans. E013 changed the AP slopes to 0.73/1.47 and crossed to 2.2x overprediction; PO-index curves were missing after the extraction crash.
- **cause (step 3):** why: which input or training cause (subplex step 3) Output n_distinct x10 moves 34.8% of reference predictions and 55.2% of Index Scans although truth moves about 0. E013's after-value is missing, so its gain is not yet causally explained.
- **change:** Replicate e013 at seed 10. The flag-local fallback permits an extracted interior join with no known parent projection to use an empty output set instead of asserting or inventing statistics. Full-root training behavior is unchanged; a focused interior-join test passes.
- **score:** 1.5453393247545686
- **verdict:** **Inconclusive.** The seed-10 replication scored 1.545, versus 1.617 for the seed-9 parent and 1.808 for the reference, with 6 better / 0 worse / 1 same benchmarks against the reference. The targeted AP regret passed and the flat AP curve again disappeared, but the long-scan bias narrowly missed its target and the predicted output-statistics cause still has no after-value. The run's own projection ...
- **what only subplex showed:** Only subplex showed that the replicated AP gain comes from shrinking costly Index-vs-Seq regret 138.06 -> 54.76 -> 8.61 s while moving the residual errors to the reverse pair. It also showed that the reference plateau is reproducibly removed but replaced by a seed-dependent 2.2--3.1x overprediction band. The score alone would call e019 a clean six-benchmark success and hide both the calibration re ...

### e020-true-card-upper

- **targeted (step 1):** where selection fails (subplex step 1) JOB/JOB-complex lose 119.19/224.94 s on loop-vs-Hash pairs and 75.6/90.5% of decisive nodes have a cardinality error over 10x. AP/PO-index have only 0/4.7%, providing the model-bias control.
- **behaviour (step 2):** what the model does there (subplex step 2 = step4 code) E000 JOB/JOB-complex Index Scans stay near 136 ms over 0.003--9,749 and 0.024--34,368 ms; long scans are 4.4x/4.8x low. AP's historical 756-ms floor occurs without cardinality errors.
- **cause (step 3):** why: which input or training cause (subplex step 3) The reference oracle-card intervention removes only 0.6--1.0% of population SSE overall but 25--33% for Merge Join. Decisive-node card errors are far more concentrated than global SSE, so selection is the necessary upper-bound measurement.
- **change:** Use `PostgresTrueCardDetail` for both training and evaluation with the otherwise exact e000 recipe. This diagnostic is not a deployable candidate and uses no IMDB information for checkpoint selection.
- **score:** 1.2493858826554125
- **verdict:** **Confirmed for the named JOB/JOB-complex mechanism, with the AP bias control refuted:** the true-card diagnostic scored 1.249 versus 1.808 (-30.9%, 6 better / 0 worse), and the predicted loop-vs-Hash and long-Index-Scan failures moved strongly, but AP improved 26.9% despite 0% of its reference decisive nodes having a >10x cardinality error. This is an upper bound, not a deployable model. | prereg ...
- **what only subplex showed:** The score alone says only that an oracle model is strong. Subplex showed that the gain lands on the predicted loop-vs-Hash failures (95.26/210.39 s recovered), that long Index-Scan bias rather than slope is mostly repaired, and that short-scan and general subplan calibration become worse. It also exposed the failed AP control, preventing the 30.9% score gain from being interpreted wholly as the co ...

### e021-operator-sum

- **targeted (step 1):** where selection fails (subplex step 1) AP loses 138.06 s on Index-vs-Seq with 0% >10x card error. PO-index loses 47.40 s on Merge-vs-Hash with 4.7%, so both are architecture/readout failures rather than bad-card inheritance.
- **behaviour (step 2):** what the model does there (subplex step 2 = step4 code) AP is flat near 756 ms over 86--24,644 ms, with 71.1% at 741 ms and 4.2x long-scan bias. PO-index is flat near 762 ms through 733 ms and has 25.0% at the same mass.
- **cause (step 3):** why: which input or training cause (subplex step 3) Step 6 finds negative implied self cost on 45.9% of edges and strong inversions on 4.1%; scan-root table elasticity is 0.002 versus 0.52 true. A single unconstrained root decoder can cancel physical work learned in descendants, while SUMO's positive operator sum is much stronger on AP/PO.
- **change:** Behind `operator_sum_readout`, decode every physical node state through the shared decoder and softplus, then sum contributions by plan root. Predicate/stat nodes are excluded. The plain Zero-Shot encoder and default root-only path are unchanged.
- **score:** 1.6194204049234102
- **verdict:** Confirmed as a seed-9 proxy, pending replication: the score improved 1.808 -> 1.619 (-10.4%) with 6 better / 1 worse benchmarks, and the positive operator sum removed the floor and structural inversions through the preregistered mechanism. The PO-index regret target narrowly missed (41.63 s versus <40 s), and JOB-complex worsened, so this is not yet a promotion result. IMDB-200k q50 improved 1.251 ...
- **what only subplex showed:** The score alone says 6/1 and would suggest an uncomplicated success. Subplex showed the actual chain: structural incoherence and a flat AP curve -> positive operator contributions -> zero strong inversions, 0.534 scan-size elasticity and disappearance of the floor -> 245.07 s less AP/AP-aggregate selected runtime. It also exposed the limitation: global curve calibration worsened and lookup elastic ...

### e022-child-attention

- **targeted (step 1):** where selection fails (subplex step 1) PO-index loses 47.40 s on Merge-vs-Hash with only 4.7% >10x card error. JOB and JOB-complex also lose 119.19/224.94 s on loop-vs-Hash, but their high card-error shares separate that input failure.
- **behaviour (step 2):** what the model does there (subplex step 2 = step4 code) PO-index is flat near 762 ms through 733 ms, with slope approximately zero over 3.8 runtime decades. The join alternatives are therefore compressed before their physical differences can affect ranking.
- **cause (step 3):** why: which input or training cause (subplex step 3) On Hash Join, table count moves the estimate +0.14 dex/SD while truth moves -0.28; children-card response is only 0.03 versus 0.21 true. The current magnitude-growing child sum is a direct structural candidate for the wrong plan-size response.
- **change:** For intra-plan edges only, preserve each physical child and learn a parent-conditioned softmax attention over children. The convex aggregation is permutation-invariant and cannot grow merely from child count. All other message passes and the default sum/pad path remain unchanged.
- **score:** 1.614931421557564
- **verdict:** **Inconclusive.** The seed-9 proxy improved score 1.808 -> 1.615 (-10.7%) and won/lost 4/1 benchmarks against the reference, while the targeted PO-index Merge-vs-Hash regret passed at 47.40 -> 27.00 s. However, the preregistered Hash Join table-count response has no per-run after-value, and the PO-index curve only passed the slope half of its target. This is therefore not causal confirmation and n ...
- **what only subplex showed:** The score alone labels attention a strong success. Subplex showed a narrower result: two PO-index statements dominate the runtime gain, Merge-vs-Hash mistakes increased 19 -> 24 even as their regret fell, the old plateau became a broad slope-compressed segment with a new high mass point, and the closest child-input elasticity overshot rather than calibrated. Those findings turn a 10.7% score gain  ...

### e023-card-free

- **targeted (step 1):** where selection fails (subplex step 1) JOB/JOB-complex lose 119.19/224.94 s on loop-vs-Hash and 75.6/90.5% of decisive nodes have >10x card error. AP/PO-index have 0/4.7%, so the per-benchmark ladder can separate robustness from bias.
- **behaviour (step 2):** what the model does there (subplex step 2 = step4 code) E000 JOB/JOB-complex Index Scans stay near 136 ms over five to six runtime decades and long scans are 4.4x/4.8x low. The wrong-card slices dominate the decisive loop alternatives.
- **cause (step 3):** why: which input or training cause (subplex step 3) Lookup est-card elasticity is 0.054 versus 0.432 true, yet wrong PostgreSQL cards are extreme at the costliest picks. The parsed input has table/column statistics and predicate literals but default Zero-Shot omits literals; a model independent of est_card tests whether direct selectivity learning is less brittle. No histogram/MCV feature is avail ...
- **change:** Add `PostgresCardFreeDetail`: remove `est_card` and `est_children_card`, retain width, operator, table and column statistics, and encode unseen literals with a deterministic 16-bin character-bigram sketch. Synthetic hash scaling is fixed and data-independent; defaults are unchanged.
- **score:** 2.4703653972990165
- **verdict:** **Refuted as a plan-selection improvement.** Cardinality invariance and part of the predicted wrong-card scan-bias correction were confirmed, but JOB/JOB-complex loop-vs-Hash regret did not improve; the score worsened 1.808 -> 2.470 (+36.6%), with 1 better / 6 worse benchmarks against the reference. | benchmark | reference | true-card e020 | card-free e023 | e023 verdict | |---|---:|---:|---:|---| ...
- **what only subplex showed:** The score alone says card-free failed. Subplex showed the sharper result: the intended invariance and a local wrong-card scan correction succeeded, while exact-input ambiguity and decisive loop/operator losses grew. That separates "PostgreSQL cards are brittle" from the false conclusion that they can simply be removed. Subplex could not directly decode or intervene on the new 16-bin literal sketch ...

### e024-trim-db-outliers

- **targeted (step 1):** where selection fails (subplex step 1) AP/PO-index model-bias pairs lose 138.06/47.40 s, while JOB/JOB-complex wrong-card loop pairs lose 119.19/224.94 s. Rare tails, rather than wrong-pick counts, dominate all four benchmarks.
- **behaviour (step 2):** what the model does there (subplex step 2 = step4 code) E000 compresses JOB/JOB-complex Index Scans near 136 ms across 5--6 decades and underpredicts long ones 4.4x/4.8x. Such a flat compromise is compatible with conflicting runtime scales in training.
- **cause (step 3):** why: which input or training cause (subplex step 3) Step 7 T2-d3 offsets put seznam at -0.303 dex and airline at +0.286 dex relative to peers, a 3.88x span; IMDB is near zero. The trim removes 20,100/152,760 labelled roots (13.2%). For 100 complex Index Scans, `evidence_for` has 8 T2-d4 twins and no labelled twins before trimming; the trimmed query tests whether support remains while the opposing  ...
- **change:** Train the exact e000 model on the 17 default non-IMDB databases excluding both symmetric offset outliers, seznam and airline. No workload is added, no test score chose the direction, and model code is unchanged.
- **score:** 1.830893198320668
- **verdict:** **Refuted as a plan-selection improvement, with the local data mechanism supported.** Removing the two offset outliers reduced the preregistered database conflict and improved both long-Index-Scan bias bands, but AP+PO-index decisive regret crossed the refutation threshold and the score worsened 1.804 -> 1.831 (+1.5%, within seed noise) versus e000. Against the fixed reference, e024 won 2 and lost ...
- **what only subplex showed:** The score alone would classify the 1.5% regression as noise. Subplex showed the useful distinction: the data intervention succeeded, sampled support was preserved, and the targeted scan bias improved, while the costly decisive tails and learned input response worsened. It therefore refutes database deletion as a selection fix without refuting cross-database conflict as a measured training-data pro ...

### e025-operator-sum-repl

- **targeted (step 1):** where selection fails (subplex step 1) Reference AP loses 138.06 s on Index-Scan-vs-Seq-Scan with 0% >10x card error. E021 cut this to 10.74 s and AP wrong picks 95 -> 53, but JOB-complex loop-vs-Hash regret rose 224.94 -> 235.92 s. Its 1.619 score is 10.3% below e000 and therefore requires seed 10.
- **behaviour (step 2):** what the model does there (subplex step 2 = step4 code) E021 replaced AP's 756-ms plateau over 86--24,644 ms with slope 0.937; the 741-ms mass fell 71.1% -> 4.7%. Complex curve L1 worsened 0.147 -> 0.303 dex, so replication must preserve the AP shape change without treating one seed's margins as a result.
- **cause (step 3):** why: which input or training cause (subplex step 3) Positive node costs moved Seq-Scan table elasticity 0.0002 -> 0.534 (truth 0.587) and complex strong inversions 4.6% -> 0. E021's input-gap q50/q90 improved 2.256/3,624.5 -> 2.127/242.8 with the oracle fixed at 1.100/10.185, while JIT runtime-at-risk stayed 0.1550 -> 0.1545. Thus the proposed cause is use of existing inputs, not a missing feature ...
- **change:** Exact seed-10 replication of e021 on `agent/e025-operator-sum-repl`: decode every physical node through one positive head and sum contributions by root. No recipe or data change is introduced.
- **score:** 1.6679193238715126
- **verdict:** Confirmed for the main AP mechanism across seed 10: the score was 1.668 versus 1.619 on seed 9 and 1.808 for the baseline, with 4 better / 2 same / 1 worse benchmarks against the reference. The preregistered AP loss, floor, slope and Seq-Scan elasticity targets all passed. However, lookup Index-Scan elasticity reversed sign, so the readout's lookup response is not seed-stable. IMDB-200k q50 was 1. ...
- **what only subplex showed:** The score alone would show a second improvement but not what replicated. Subplex showed that the stable result is specifically the AP structural chain: 71.1% floor mass -> 4.3%, slope 0.001 -> 0.87, Seq elasticity 0.0002 -> 0.329, and Index-vs-Seq loss 138.06 -> 20.82 s. It also exposed a seed-dependent lookup sign reversal and located the residual losses in different decisive pairs, preventing th ...

### e026-child-attention-repl

- **targeted (step 1):** where selection fails (subplex step 1) PO-index loses 47.40 s on Merge-vs-Hash with only 4.7% >10x card error. E022 cut this to 27.00 s and the ratio 1.367 -> 1.284, but wrong pair count rose 19 -> 24; its 1.615 score is 10.5% below e000 and requires seed 10.
- **behaviour (step 2):** what the model does there (subplex step 2 = step4 code) E022 changed the PO-index low-runtime slope from approximately zero to 0.40, but the first segment extended 733 -> 3,640 ms, residual rose 0.125 -> 0.392 dex, and a new 4,467-ms mass appeared. The tail correction rather than global calibration is the replication target.
- **cause (step 3):** why: which input or training cause (subplex step 3) The nearest emitted causal measure changed Hash-Join propagated-card elasticity 0.199 -> 0.465 against 0.160 truth. E022 input-gap model q50/q90 is 7.065/1,180.8 versus oracle 1.100/10.185; missing-feature groups still carry 22.9% of runtime and JIT remains a regime marker. Attention changed existing child-message use, but calibration and seed st ...
- **change:** Exact seed-10 replication of e022 on `agent/e026-child-attention-repl`: parent-conditioned convex attention replaces sum aggregation only on intra-plan child edges.
- **score:** 1.8022110083696152
- **verdict:** **Refuted as a PO-index replication.** Seed 10 scored 1.802 versus 1.615 for e022 seed 9 and 1.808 for the reference, with 2 better / 2 same / 3 worse benchmarks against the reference. The propagated-card causal proxy and removal of the dominant mass replicated, but the targeted Merge-vs-Hash regret and nonzero low-runtime slope did not. IMDB-200k q50 was 1.285, below the 1.751 guard. | preregiste ...
- **what only subplex showed:** The score alone would make e026 look like a neutral replication. Subplex showed that the intended PO-index mechanism failed in a specific way: propagated-card sensitivity replicated but stayed over-calibrated, the dominant mass stayed removed, the low-runtime slope returned to zero, and the two tail corrections responsible for e022's gain vanished. It also separated the stable AP tail benefit from ...

### e027-startup-mask

- **targeted (step 1):** where selection fails (subplex step 1) AP and PO-index model-bias pairs lose 138.06/47.40 s despite only 0/4.7% >10x decisive-card error. The startup experiment will additionally slice wrong picks by whether the decisive subtree contains the node paying JIT, and test whether their lost seconds fall relative to e000.
- **behaviour (step 2):** what the model does there (subplex step 2 = step4 code) E000 compresses scan predictions near 138 ms across several runtime decades. Separately, step 6 finds 8,878 tiny-cost scan/Hash nodes taking at least 100 ms, all in JIT+optimize queries, with median actual time 442 ms. A total-time loss does not localise this startup work.
- **cause (step 3):** why: which input or training cause (subplex step 3) E000 `feature_gap.txt` ranks `jit_present`/`jit_total_ms` first at runtime-at-risk 0.1550/0.1013; local `jit_paid_here` is derivable but still carries 0.0397 and a 1.77x error effect. In `input_gap.txt`, identical decoded inputs still differ with JIT total/functions (runtime shares 0.817/0.800). This is a modelling/localisation gap, not permissio ...
- **change:** On `agent/e027-startup-mask`, add a shared-encoder per-node auxiliary head for cumulative `act_startup_time`; its prediction never selects plans. Mask by root `aug_exec_ok` and keep only nodes with `act_loops <= 1`. This loop-total treatment avoids multiplying 0.001-ms rounding error and avoids pretending repeated inner rescans have identical startup cost. Weight log-Huber startup loss by 0.1. Tra ...
- **score:** 1.8482571707622912
- **verdict:** **Refuted.** The seed-9 proxy scored 1.848 versus 1.804 for e000 and 1.808 for the fixed reference, with 3 better / 1 same / 3 worse benchmarks against the reference. The registered JIT-decisive regret increased, the matched tiny-JIT scan estimate stayed at the same floor, and `jit_paid_here` risk/effect were unchanged. IMDB-200k q50 was 1.271, below e000's 1.303 and the 1.751 guard. | predicted q ...
- **what only subplex showed:** The score alone would describe a small noisy regression with a better median q-error. Subplex showed a stronger negative result: the exact intended causal chain failed at all three levels--JIT decisive regret rose, the tiny-scan floor did not move, and `jit_paid_here` residual risk stayed 0.0398 with a 1.77x effect. It also localized the selection trade-off: modest JOB/AP reductions in JIT-paying  ...

### e028-startup-per-loop

- **targeted (step 1):** where selection fails (subplex step 1) AP/PO-index lose 138.06/47.40 s on model-bias pairs. As in e027, the run will measure wrong-pick lost seconds whose decisive subtree contains the JIT-paying node; this variant asks whether including moderately repeated nodes transfers better to join alternatives.
- **behaviour (step 2):** what the model does there (subplex step 2 = step4 code) The baseline scan plateau is near 138 ms while 8,878 tiny-cost JIT scan/Hash nodes have median 442-ms runtime. Inner index scans are additionally context-blind: at matched estimates they run +0.18 dex slower under INL on standard 200k, with loops/JIT explaining much of the span.
- **cause (step 3):** why: which input or training cause (subplex step 3) `feature_gap.txt` gives JIT presence/total runtime-at-risk 0.1550/0.1013 and local `jit_paid_here` 0.0397; `input_gap.txt` shows the JIT difference remains inside exact model inputs. PostgreSQL prints startup per loop, and multiplying its 0.001-ms rounding by thousands of loops is noisy, but discarding all rescans (e027) may omit useful context.
- **change:** Use the same shared startup head as e027, but predict `act_startup_time_per_loop` and include nodes only through 100 actual loops. This avoids loop multiplication and masks the extreme many-loop rounding regime; it knowingly averages away an expensive first loop, the contrast being tested. Selection still uses only total-time prediction and execution fields are targets only.
- **score:** 1.7036462224096833
- **verdict:** **Inconclusive.** The seed-9 proxy scored 1.704 versus 1.804 for e000 and 1.808 for the fixed reference, with 4 better / 1 same / 2 worse benchmarks against the reference. The JIT-decisive regret slice improved, but the predicted mechanism did not: the matched tiny-JIT estimate reached only 143.78 ms, the INL-context response moved by only 0.008 dex, and `jit_paid_here` risk/effect slightly worsen ...
- **what only subplex showed:** The score alone suggests a just-over-noise 5.6% gain. Subplex showed that the gain came with a specific AP/JOB-complex trade-off and did not follow the registered causal chain: local JIT risk worsened, the tiny-scan response moved only 8.83 ms, and the new long-Index-Scan plateau exposed a global side effect of the auxiliary task. It also showed the input oracle remained fixed while model q50 wors ...

### e029-operator-experts

- **targeted (step 1):** where selection fails (subplex step 1) PO-index has 64 wrong picks and loses 47.40 s on Merge-vs-Hash with only 4.7% >10x decisive-card error. PO loses another 46.2 s on Index-Nested-Loop versus Merge/Hash. These are operator-specific model biases rather than the wrong-card regime dominating JOB.
- **behaviour (step 2):** what the model does there (subplex step 2 = step4 code) PO-index is flat near 762 ms through 733 ms, with 25.0% of predictions at 741 ms. The shared plan node encoder compresses physically different joins before the readout can rank their tails.
- **cause (step 3):** why: which input or training cause (subplex step 3) The counterfactual operator relabel effect is 0.034/-0.002 dex where truth moves -0.336 dex. E000 input-gap q50/q90 is 2.256/3,624.5 versus oracle 1.100/10.185, so identical available inputs have large model-use headroom. `feature_gap.txt` instead ranks JIT as a regime marker; no missing raw field explains the PO join-pair target.
- **change:** Behind `operator_experts` on `agent/e029-operator-experts`, retain the shared plan-node MLP and add a separately learned residual MLP for each physical `op_name`. Residual heads start at zero, so the default model and initial representation are unchanged; operator-specific gradients need not compromise in one shared encoder.
- **score:** 1.8177519960334898
- **verdict:** **Refuted.** The seed-9 proxy scored 1.818 versus 1.808 for the reference (+0.6%, within noise) and won/lost 2/4 benchmarks, with PO-index counted as same. The experts removed the registered PO-index plateau, but Merge-vs-Hash loss increased and the exact-input model q50 crossed its refutation threshold. IMDB-200k q50 was 1.243 and passes the 1.751 guard. | predicted quantity | before | after | pr ...
- **what only subplex showed:** The score alone makes e029 look like a baseline-equivalent failure. Subplex showed a sharper result: the structural intervention succeeded at eliminating the common floor and increasing operator sensitivity, yet that sensitivity was miscalibrated and actively worsened the named Merge-vs-Hash tail. Step 1 separated that failure from a real PO Index-Nested-Loop gain, and step 3 located the broader r ...

### e030-card-dropout

- **targeted (step 1):** where selection fails (subplex step 1) JOB/JOB-complex lose 119.19/224.94 s on loop-vs-Hash, and 75.6/90.5% of decisive nodes have >10x card error. True cards cut those losses to 20.49/21.51 s, so the estimates contain essential ranking signal but their rare errors dominate the tail.
- **behaviour (step 2):** what the model does there (subplex step 2 = step4 code) E000 Index Scans stay near 136 ms over 0.003--9,749 / 0.024--34,368 ms on JOB/JOB-complex and long scans are 4.4x/4.8x low. Pure card-free training worsened loop regret to 255.29/244.67 s, showing that complete invariance is not the answer.
- **cause (step 3):** why: which input or training cause (subplex step 3) Card-free exact-input runtime spread rose 2.51x -> 8.11x and omitted `est_card` retains partial R2 0.380. E000 input-gap model q50 2.256 versus oracle 1.100 shows room to learn a fallback from unchanged statistics. The missing-feature scan calls hash spill derivable and JIT a regime marker; neither supplies a replacement cardinality input.
- **change:** On `agent/e030-card-dropout`, independently replace scaled `est_card` and `est_children_card` with their RobustScaler centre on 20% of training rows only. Inference always receives untouched PG estimates. This is a moderate robustness regulariser between baseline and the refuted card-free endpoint, not a second estimator.
- **score:** 1.8694892619385015
- **verdict:** **Refuted.** The seed-9 proxy worsened score 1.808 -> 1.869 (+3.4%) and won/lost 3/4 benchmarks against the reference. Long Index-Scan response improved, but the intended robust statistics fallback did not: exact-input model q50 crossed the refutation line and JOB loop-vs-Hash loss exceeded 150 s. IMDB-200k q50 was 1.304 and passes the 1.751 guard. | predicted quantity | before | after | predictio ...
- **what only subplex showed:** The score alone says only that e030 is 3.4% worse. Subplex separated a real positive shape change (long Index-Scan slopes and biases) from failure of the proposed cause: the unchanged oracle and 5.644 model q50 locate the regression in model use, while decisive pairs show that improved average scan response did not stabilize the costly loop-vs-Hash tails. The feature-gap scan also showed increased ...

### e031-predicate-set

- **targeted (step 1):** where selection fails (subplex step 1) JOB/JOB-complex loop-vs-Hash losses are 119.19/224.94 s with 75.6/90.5% >10x card error. True cards remove most of this regret, but a deployable model must extract fallback selectivity evidence from filter operators and column statistics already present at the decisive scans.
- **behaviour (step 2):** what the model does there (subplex step 2 = step4 code) JOB/JOB-complex Index Scans are nearly flat near 136 ms across five to six runtime decades and long scans are 4.4x/4.8x low. Card-free training with the current predicate tree loses six of seven benchmarks, so this run tests representation rather than deleting PG cards.
- **cause (step 3):** why: which input or training cause (subplex step 3) Step 7 finds only 1.7% labelled T2-d4 twins while unlabelled-only twins cover 37.7% and 73.8% of SSE. Card-free exact-input spread is 8.11x and omitted card partial R2 is 0.380, evidence that the current encoding did not turn column statistics into selectivity. E000 input-gap q50 2.256 versus oracle 1.100 shows model-use headroom; feature-gap JIT ...
- **change:** Behind `predicate_set_encoding` on `agent/e031-predicate-set`, omit logical AND/OR tree nodes and pool each atomic predicate state directly into its plan node. Each item retains its operator plus inlined column statistics; cards remain present. This tests whether tree message passing hides the available selectivity evidence.
- **score:** 1.7004549891354914
- **verdict:** **Inconclusive.** The seed-9 proxy improved score 1.808 -> 1.700 (-6.0%) and won/lost 4/3 benchmarks against the reference, but the predicted wrong-card lookup mechanism did not improve: JOB-complex loop-vs-Hash regret crossed the refutation line, both long-Index-Scan bias targets missed, and lookup est-card elasticity moved away from truth. IMDB-200k q50 improved 1.251 -> 1.226 and passes the 1.7 ...
- **what only subplex showed:** The score alone shows a >5% gain and four benchmark wins. Subplex showed why that is not a confirmed result: the gain is an AP plateau correction, while the preregistered JOB/JOB-complex mechanism has unchanged filter-statistic response, weaker causal lookup elasticity, worse long-scan bias, and a refuted JOB-complex regret. The framework also localized the asymmetry to costly statement flips rath ...

### e032-monotone-card

- **targeted (step 1):** where selection fails (subplex step 1) JOB/JOB-complex lose 119.19/224.94 s on loop-vs-Hash and 75.6/90.5% of decisive nodes have >10x card error. True cards cut those losses to 20.49/21.51 s, while pure card removal raises them to 255.29/244.67 s: cards must remain, but their response needs an architectural constraint.
- **behaviour (step 2):** what the model does there (subplex step 2 = step4 code) Lookup Index Scans stay flat near 136 ms across five decades on JOB and six on JOB-complex; long scans are 4.4x/4.8x low. Input scaling and more root data did not reliably restore slope.
- **cause (step 3):** why: which input or training cause (subplex step 3) Lookup Index/Index-Only est-card elasticity is 0.054/0.021 versus 0.432/0.390 truth. The input-gap oracle q50 1.100 versus model 2.256 says the information is substantially usable; the feature-gap scan calls spills derivable and JIT a separate regime. Card-free's 8.11x exact-input spread confirms that throwing away the input is not viable.
- **change:** On `agent/e032-monotone-card`, zero card fields only in the unconstrained base encoder and route all `est_card`/`est_children_card` dependence through a positive per-operator head summed over plan nodes. Softplus-constrained slopes guarantee a non-negative local derivative while retaining cards; default behavior is unchanged when the flag is off.
- **score:** 1.618276396252626
- **verdict:** **Inconclusive.** The seed-9 proxy improved score 1.808 -> 1.618 (-10.5%) and won/lost 5/2 benchmarks against the reference. The constraint enforced non-negative card response and partly raised lookup-card elasticity, but the registered JOB-complex Index-Scan curve crossed both refutation lines and JOB loop-vs-Hash loss missed its target. IMDB-200k q50 was 1.586 and passes the 1.751 guard. | predi ...
- **what only subplex showed:** The score alone would rank e032 alongside the strongest structural proxies. Subplex showed that the hard monotonic guarantee really held and one elasticity entered its target, while also showing that the benchmark curve became flatter, its long bias more than doubled, and the JOB-complex gain came from a few favorable flips. It separated an architectural invariant from useful runtime calibration a ...

### e033-sumo-baseline-proxy

- **targeted (step 1):** Where selection fails is known from e000 and the reference rows on the leaderboard: JOB and JOB-complex (loop-vs-Hash decisive nodes, > 10x cardinality errors in 75-90 % of the picks) and AP Index-vs-Seq. The SUMO reference (PPV50-JIT, hint-idx data) scores 1.476 / JOB score 3.02, better than every Zero-Shot run so far.
- **behaviour (step 2):** SUMO predicts every operator and sums them, with subplan supervision, so its step 2 curves should show less of the Zero-Shot floor and flat Index-Scan band. Compare tmp/step4 curves with e000 on the same subsets.
- **cause (step 3):** The difference between SUMO and Zero-Shot is architecture and supervision (per-operator outputs, subplan loss, loop-aware featurisation), not input data: both see PostgreSQL estimates and the same training files.
- **change:** None to the code: SUMO baseline config (pm-zs_sumo, SUMOBaselineModelConfig: subplan_weight 5, PostgresEstWithNumLoops) with the e000 recipe: workload_200k_s1 of the 19 training databases, parsed_plans3, 40 epochs, seed 9, reproducible message passing.
- **score:** 1.7896927144915455
- **verdict:** **Refuted.** With the e000 training files, SUMO scored 1.790 (4 better / 3 worse than the fixed Zero-Shot reference), only 0.8% better than e000's 1.804 and 21.3% worse than the 1.476 SUMO reference. Its JOB score was 4.062, worse than e000's 3.655 and far from the predicted ~3.0/SUMO-reference 3.023. The partial removal of the Zero-Shot floor did not fix the predicted flat lookup-scan behaviour o ...
- **what only subplex showed:** The score alone says only that e033 ties e000 within noise. Subplex showed why: the predicted floor mechanism moved, yet the decisive lookup-scan plateau did not and its costly bias worsened; it also separated a real PO benefit from new JOB scan and PO-index Merge-vs-Hash tails. That makes the near-tied score a refutation rather than evidence that SUMO's structure reproduced the reference advantag ...

### e034-complex-data

- **targeted (step 1):** JOB and JOB-complex carry most of the avoidable loss. e000 (PostgreSQL cardinalities) is at 2.06 / 6.47, e020 (true cardinalities) at 1.33 / 1.87, both trained on workload_200k_s1 only.
- **behaviour (step 2):** Compare the step 2 curves with e000 and e020. The IMDB complex subplans that subplex uses are closer to this run's training distribution, so judge the curves on the benchmark subplans first.
- **cause (step 3):** subplex workload_coverage: workload_200k_s1 has no LIKE, IN or IS NULL filter at all; complex_workload_200k_s1 has them (LIKE 24 %, IN 29 % of the queries) at about the same join cardinality error (16 % off by more than 10x).
- **change:** Training data only: complex_workload_200k_s1 of the 19 training databases is added to the e000 recipe.
- **score:** 2.0872620369199444
- **verdict:** Refuted: adding complex roots taught the unseen filter-operator costs but did not make them selection-limiting; JOB/JOB-complex worsened 30.6%/15.0% versus e000 instead of improving by >10%, and the run was 1 better / 3 worse / 3 same against the fixed Zero-Shot reference.
- **what only subplex showed:** The score alone says only that e034 is worse. Subplex showed that (1) the intended filter costs were in fact learned, (2) fewer JOB and PO wrong picks hid much larger tail regret, (3) the hard-join curves compressed rather than approaching e020, and (4) the PO collapse was a model-bias tail with correct cardinalities, not the filter/cardinality mechanism. No required framework output was missing a ...

### e035-complex-data-true-card

- **targeted (step 1):** JOB and JOB-complex carry most of the avoidable loss. e000 (PostgreSQL cardinalities) is at 2.06 / 6.47, e020 (true cardinalities) at 1.33 / 1.87, both trained on workload_200k_s1 only.
- **behaviour (step 2):** Compare the step 2 curves with e000 and e020. The IMDB complex subplans that subplex uses are closer to this run's training distribution, so judge the curves on the benchmark subplans first.
- **cause (step 3):** subplex workload_coverage: workload_200k_s1 has no LIKE, IN or IS NULL filter at all; complex_workload_200k_s1 has them (LIKE 24 %, IN 29 % of the queries) at about the same join cardinality error (16 % off by more than 10x).
- **change:** Training data only: complex_workload_200k_s1 of the 19 training databases is added to the e020 recipe (true cardinalities in training and test; diagnostic, not a candidate).
- **score:** 1.364387630164037
- **verdict:** **Refuted:** adding complex roots moved the named filter-coverage mechanism and improved average calibration, but every registered selection quantity worsened versus e020 beyond or at the seed-noise boundary (score 1.249 -> 1.364, JOB 1.329 -> 1.420, JOB-complex 1.869 -> 1.973); against the fixed Zero-Shot reference the diagnostic true-card run is 5 better / 2 worse. | registered quantity | before ...
- **what only subplex showed:** The score alone shows a 9.2% regression but not the mixed mechanism. Subplex showed that complex data successfully teaches LIKE/NOT-LIKE response and improves exact-input model q50, while simultaneously flattening the decisive Index-Scan curves, raising the floor, and creating a 572-s JOB-light tail. It also showed why better average Q-error and curve L1 do not imply better plans: the operator sli ...

### e036-true-card-repl

- **targeted (step 1):** where selection fails (subplex step 1) The reference loses 119.19/224.94 s on JOB/JOB-complex loop-vs-Hash pairs, where 75.6/90.5% of decisive nodes have cardinality error above 10x. E020 seed 9 cuts those losses to 20.49/21.51 s and wrong picks to 46/6 (`e020-true-card-upper-s9/report/summary.json`). This is a one-seed result. More importantly, `card_injection` tests the same checkpoint with depl ...
- **behaviour (step 2):** what the model does there (subplex step 2 = step4 code) E000's JOB/JOB-complex Index Scans are flat near 137 ms. E020 changes JOB Index Scans to slope 0.74 after 160 ms and reduces their long-scan bias from 4.4x to 1.55x under. JOB-complex remains harder: the Index-Scan curve has slope 0.247 and 1.22x long-scan underprediction (`e020-true-card-upper-s9/tmp/step4/.../curve.csv`). The seed-10 model  ...
- **cause (step 3):** why: which input or training cause (subplex step 3) True-card supervision removes training-time PostgreSQL cardinality noise. The decisive-node concentration is much stronger than the population-wide card effect, explaining why it changes selection. The supervisor's deployable intervention then shows a separate training effect: even after restoring PostgreSQL test cards, e020 scores 1.603 versus e ...
- **change:** Repeat the exact e020 plain-Zero-Shot recipe with seed 10 on branch `agent/e036-true-card-repl`, after merging current `main` so it uses the bitwise-equivalent faster loader. Train with `PostgresTrueCardDetail`. During analysis, report three tracks separately: true test cards (diagnostic), PostgreSQL test cards (fair SUMO/PG comparison), and MCV-corrected test cards (extra-statistics track).
- **score:** 1.2919950009521308
- **verdict:** **Inconclusive:** the true-card loop regrets and both deployable `card_injection` scores replicated, but the preregistered JOB-complex Index-Scan slope refuted the named mechanism; on the diagnostic true-card track e036 is 5 better / 2 worse than the Zero-Shot reference.
- **what only subplex showed:** The score and `card_injection` alone would label this a clean replication. Subplex showed the important qualification: the same deployable score can coexist with a refuted scan slope, collapsed lookup elasticity, and a large PO tail regression. It also ruled out a new decoded input as the explanation and separated model-use error from the fixed exact-input oracle. The framework falls short on the  ...

### e037-true-card-index-cond

- **targeted (step 1):** where selection fails (subplex step 1) There are two complementary costly failures. First, the reference's JOB/JOB-complex loop-vs-Hash losses are 119.19/224.94 s with 75.6/90.5% >10x decisive-node card error; e020 true-card training cuts them to 20.49/21.51 s. Second, AP has 0% >10x decisive-node card error but loses 138.06 s on Index-vs-Seq (206.39 s in e000). Adding index-condition role cuts th ...
- **behaviour (step 2):** what the model does there (subplex step 2 = step4 code) E020 changes the JOB-complex Index-Scan curve from e000's flat ~137 ms to slope 0.247, leaving only 1.22x long-scan underprediction. Index-condition alone does not fix the hard-join curve: e017 stays flat near 113--139 ms and its JOB-complex loop-vs-Hash tails remain costly. The combination should keep e020's cardinality response while preser ...
- **cause (step 3):** why: which input or training cause (subplex step 3) True-card labels address training-time cardinality noise; `is_index_cond` supplies the missing predicate role that distinguishes an index lookup condition from an ordinary residual filter. E017's exact-input model q50 is 2.009 versus 2.256 for the baseline, while e020's is 3.194, so the combined input has room to improve how true-card training us ...
- **change:** Add `PostgresTrueCardWithIsIndexCond`, a one-factor subclass of `PostgresTrueCardDetail` whose only change is `FILTER_FEATURES = [operator, is_index_cond]`, on plain Zero-Shot branch `agent/e037-true-card-index-cond`. This rebuilds no SUMO code. The model is trained on true cards and will be analysed on true, PostgreSQL, and MCV-corrected test-card tracks separately.
- **score:** 1.2675252329125084
- **verdict:** **Inconclusive:** the combination passed all three decisive-tail thresholds and improved the registered scan slope, but it scored 1.268 versus parent e020's 1.249, missed the long-scan bias target, and subplex drops the only added input from its decoded-input signature; on the diagnostic true-card track it is 6 better / 1 worse than the fixed Zero-Shot reference.
- **what only subplex showed:** The score alone ranks e037 second and hides why it does not advance the parent. Subplex showed that all targeted decisive tails survived, but the incremental trade-off moved runtime from PO-index/JOB-complex into PO/AP; it also separated a better slope from a worse long-scan level and showed that the exact-input oracle did not move. The JIT negative control ruled out an execution-input explanation ...

### e038-baseline-seeds

- **targeted (step 1):** Every change so far is compared with e000, which has one seed (score 1.804, JOB 2.06, JOB-complex 6.47, AP 1.73). Replicated ideas moved by up to 12 % between seeds (child attention 1.615 / 1.802).
- **behaviour (step 2):** Compare the step 2 curves (floor, slope) of the benchmark subplans with e000: which features of the curve repeat?
- **cause (step 3):** No cause is tested. The elasticities show which ones are stable between seeds.
- **change:** Seed only (10 and 11), the same recipe and data as e000.
- **score:** 1.7405343068968036
- **verdict:** **Inconclusive as a stable baseline:** seed 10 scores 1.792 inside the predicted 1.70--1.90 band, but seed 11 scores 1.689 just below it; the three-recipe score range is 6.8%, while Subplex shows much larger and opposing benchmark-tail, curve and elasticity changes. The e038 two-seed mean is 4 better / 2 same / 1 worse than the fixed Zero-Shot reference, but the two seeds individually are 2 better ...
- **what only subplex showed:** The mean score alone suggests a modest baseline improvement and the mean benchmark row reports four wins. Subplex shows that this is cancellation: seed 10 is strong on JOB-complex and weak on AP, seed 11 is strong on AP and weak on JOB-complex/JOB-light. Decisive-node seconds expose the rare tails, curves show that lookup blindness persists beneath the changing ratios, and counterfactuals separate ...

### e039-true-card-shuffle

- **targeted (step 1):** where selection fails (subplex step 1) True-card training is stable on deployable score (e020/e036: 1.603/1.606 with PostgreSQL cards), but its costly operator tails are not: PO `Index Nested Loop vs Hash Join` loss is 41.22/139.87 s and AP `Index Scan vs Seq Scan` is 11.13/36.58 s (`report/summary.json`). The target is this cross-seed tail variance, while preserving the deployable-card gain.
- **behaviour (step 2):** what the model does there (subplex step 2 = step4 code) E020/e036 JOB-complex Index-Scan slopes vary from 0.247 to 0.026, with e036 placing 14.0% at one prediction mass (`tmp/step4/.../subplex_job_complex_w_optimal_w_idxs/curve.csv`). The true-card recipe therefore has stable aggregate scores but unstable small-slice shapes and decisive tails.
- **cause (step 3):** why: which input or training cause (subplex step 3) Zero-Shot repeats the same 152,000-plan batch order every epoch (`REVIEW.md`, section G). E036's decoded-input q50/oracle is 2.234/1.088, so model use—not absent input—leaves headroom. Reordering is predicted to reduce optimizer-path dependence and tail variance, not change input coverage or elasticities.
- **change:** On `agent/e039-true-card-shuffle`, add only `shuffle_train_data` to the replicated e020/e036 `PostgresTrueCardDetail` recipe. `SeededEpochSampler` makes the reshuffle reproducible per seed.
- **score:** 1.3406237051018333
- **verdict:** **Refuted.** The two-seed mean is 1.341 and wins 6/1 benchmarks against the historical PostgreSQL-card Zero-Shot reference, but reshuffling did not stabilize the registered true-card operator tails: PO Index-Nested-Loop-vs-Hash loss is 115.95/156.84 s (target: both <90 s), and one seed crosses the >140 s refutation line. The deployable PostgreSQL-card score is 1.752/1.611, so seed 9 also crosses t ...
- **what only subplex showed:** The 1.341 mean score and 6/1 benchmark count alone make reshuffling look successful. Subplex shows that the registered PO loss threshold is refuted, the AP and PO failures alternate by seed, and the JOB-complex scan response becomes *more* seed-dependent. The exact-input oracle further separates this from missing information: the remaining gap is model use, and it does not improve. The framework f ...

### e040-true-est-mix

- **targeted (step 1):** where selection fails (subplex step 1) E036 scores 1.292 with true test cards but 1.606 with PostgreSQL cards; JOB/JOB-complex move from 1.341/1.609 to 1.836/6.947 (`report/summary.json`, `card_injection.csv`). E000 attributes 108.46/182.19 s of JOB/JOB-complex regret to loop-vs-Hash pairs, with 76.7/81.0% decisive >10x card errors.
- **behaviour (step 2):** what the model does there (subplex step 2 = step4 code) Even with true inputs, e036's JOB-complex Index Scans are flat (slope 0.026), 6.0x low on the long slice, and 14.0% share one mass (`curve.csv`). A model trained only at the true-card endpoint has no constraint on the intermediate and PostgreSQL-card inputs used by `card_injection`.
- **cause (step 3):** why: which input or training cause (subplex step 3) Training/test card mismatch is causal: e020/e036 replicate at 1.603/1.606 under PostgreSQL cards but 1.249/1.292 under true cards. Pure card removal failed at 2.470, so the input is necessary; the right intervention is exposure to both coherent card trees. E036 input-gap q50/oracle 2.234/1.088 shows model-use headroom.
- **change:** Branch `agent/e040-true-est-mix` keeps `PostgresTrueCardDetail`, but for each training plan chooses the entire true-card tree or the entire PostgreSQL-estimated-card tree with probability 0.5. Validation and all test loaders remain untouched; the flag defaults off.
- **score:** 1.3429744541846906
- **verdict:** **Refuted.** The regenerated subplex artifacts confirm that coherent 50/50 true/estimated-card training does not improve deployment: the PostgreSQL-card score is 1.619/1.758 (mean 1.689), worse than the fixed true-card controls' 1.603/1.606 and above the preregistered 1.68 refutation line. The true-card evaluation wins 5/2 benchmarks against the historical Zero-Shot reference, but its mean score a ...
- **what only subplex showed:** The 1.343 true-card score and 5/2 result against the historical reference alone look favorable. Subplex shows that the deployable score is 1.689, the registered response moves the wrong way, and the all-seed attribution assigns the failure to increased model loss rather than a robust reduction in cardinality loss. `seed_compare.txt` also prevents the seed-9 JOB-complex improvement from being mista ...

### e041-true-est-blend

- **targeted (step 1):** where selection fails (subplex step 1) The endpoint mismatch is e036 true-card score 1.292 versus PostgreSQL-card 1.606; JOB-complex moves 1.609 -> 6.947 (`summary.json`, `card_injection.csv`). E000's wrong-card loop-vs-Hash pairs lose 108.46/182.19 s on JOB/JOB-complex.
- **behaviour (step 2):** what the model does there (subplex step 2 = step4 code) E036 compresses JOB-complex Index Scans to slope 0.026 and a 14.0% mass despite true inputs. Bernoulli endpoint exposure (e040) may leave the path between true and PostgreSQL cards unconstrained; this run tests a continuous log-card path as the single changed factor.
- **cause (step 3):** why: which input or training cause (subplex step 3) Card-free training proves cardinality cannot be removed (score 2.470), while true-only training proves clean supervision transfers incompletely (PG-card 1.603/1.606). A single plan-wide interpolation coefficient preserves a coherent tree and directly fills this unsupported input interval. Input-gap q50/oracle 2.234/1.088 leaves model-use headroom ...
- **change:** Branch `agent/e041-true-est-blend` samples alpha uniformly per training plan and replaces every true-card input by `expm1((1-alpha) log1p(true) + alpha log1p(PG))`. Validation/test inputs are unchanged and the flag defaults off. This differs from e040 only in continuous rather than endpoint exposure.
- **score:** 1.4613076206398201
- **verdict:** **Refuted.** Continuous true-to-PostgreSQL card blending worsens every registered deployable track: the PostgreSQL-card score is 1.872/1.826 (mean 1.849), above the 1.68 refutation line, and the repaired-card score is 1.701/1.671 (mean 1.686), above 1.58 in both seeds. The diagnostic true-card evaluation still wins 4/3 benchmarks against the historical PostgreSQL-card Zero-Shot reference, but its  ...
- **what only subplex showed:** The true-card score of 1.461 and 4/3 benchmark count alone obscure the deployment failure. Subplex shows that every deployable threshold is refuted, the targeted Index-Scan slope/mass moves backward, and the added seconds come mostly from model loss rather than from PostgreSQL's estimates. `seed_compare.txt` further shows that no JOB-complex gain survives both seeds, while the AP losses do. The wa ...

### e042-log-ndistinct-true

- **targeted (step 1):** where selection fails (subplex step 1) With PostgreSQL test cards, true-card models still score 1.603/1.606 and leave JOB/JOB-complex near 1.8--2.1/7.0--7.4. E000's loop-vs-Hash decisive pairs lose 108.46/182.19 s and 76.7/81.0% have >10x card errors (`report/summary.json`); unstable transferred column statistics can amplify those bad cards.
- **behaviour (step 2):** what the model does there (subplex step 2 = step4 code) E036's JOB-complex Index Scans are nearly flat (slope 0.026), 6.0x low in the long slice, and 14.0% share one estimate (`curve.csv`). The model is not simply following runtime-relevant scan size and can instead be driven by out-of-range statistics.
- **cause (step 3):** why: which input or training cause (subplex step 3) Linear `n_distinct` scaling gives IMDB join columns inputs up to 4,200 units; clipping changes e000 JOB/JOB-complex predictions 3.8/4.5x while true Seq-Scan elasticity is about 0.01 (`REVIEW.md` D4). E036 counterfactual invariance violations are 30.0% overall and 34.0% for Index Scans (`invariance_monotonicity.csv`). Its input gap shows a p10--p9 ...
- **change:** Branch `agent/e042-log-ndistinct-true` applies signed `log1p(abs(x))` after robust scaling to every `n_distinct` column/filter input. PostgreSQL's negative ratio convention is preserved, default behaviour is unchanged, and true-card training remains the base.
- **score:** 1.2900767212700908
- **verdict:** **Refuted as a deployable plan-selection improvement, with the local input invariant confirmed.** The PostgreSQL-card mean score worsens from 1.605 to 1.675 and JOB-complex reaches 9.089/8.492, crossing the preregistered >7.5 refutation line. The signed-log transform did remove the named `n_distinct` invariance failure, but the predicted JOB-complex Index-Scan response did not replicate across see ...
- **what only subplex showed:** The 1.290 true-card mean and 6/1 benchmark count alone make e042 look like a strong result. Subplex separates three facts that score hides: the intended `n_distinct` invariant is genuinely repaired; the JOB-complex scan curve remains seed-dependent; and the costly PO/loop tails are moved rather than removed. `card_injection` also prevents the oracle-input score from being mistaken for the deployme ...

### e043-operator-sum-true

- **targeted (step 1):** where selection fails (subplex step 1) True cards remove most JOB regret but expose seed-sensitive operator bias: e020/e036 PO `Index Nested Loop vs Hash Join` loses 41.22/139.87 s and AP `Index Scan vs Seq Scan` loses 11.13/36.58 s at only 0--1.9% decisive >10x card error (`report/summary.json`).
- **behaviour (step 2):** what the model does there (subplex step 2 = step4 code) Operator sum has a replicated structural effect under estimated cards: AP Index-vs-Seq loss falls 206.39 -> 10.74/20.82 s, AP slope becomes 0.94/0.87, and PO INL-vs-Hash loss becomes 4.03/5.17 s. It worsens JOB-complex to 7.37 because wrong cards remain; true-card supervision isolates whether the readout gain and cardinality gain are compleme ...
- **cause (step 3):** why: which input or training cause (subplex step 3) Operator sum raises Seq-Scan table-size elasticity 0.0002 -> 0.534/0.329 and removes strong inversions, showing better use of existing inputs rather than a missing feature. E036 exact-input model/oracle q50 2.234/1.088 independently shows model-use headroom. True cards address the separate 76.7/81.0% wrong-card JOB/JOB-complex mechanism.
- **change:** Branch `agent/e043-operator-sum-true` ports the replicated, positive per-operator sum readout from e021/e025 onto current `main` and changes only the featurization to `PostgresTrueCardDetail`. The readout remains behind `operator_sum_readout`; analysis reports true, PostgreSQL, and MCV card tracks separately.
- **score:** 1.3544934842995304
- **verdict:** **Refuted.** Operator sum preserves the registered AP curve response, but it does not remove the true-card operator tail: PO `Index Nested Loop vs Hash Join` loss is 136.14/107.79 s, so both seeds cross the preregistered >80 s refutation line. The PostgreSQL-card score is 1.628/1.903, with seed 10 also crossing the >1.72 refutation line. The diagnostic true-card mean score is 1.354 and is 5 better ...
- **what only subplex showed:** The 1.354 oracle-input mean and 5/1 benchmark count alone make e043 look strong. Subplex shows why it is not the predicted result: the AP response and table-size elasticity genuinely improve, yet both PO decisive losses cross the refutation threshold and complex-workload calibration worsens. This separates useful absolute scan scaling from the unresolved relative operator-margin problem. The frame ...

### e044-loop-aware-rich

- **targeted (step 1):** where selection fails (subplex step 1) With true cardinalities, e036 loses 238.24 s across the seven benchmarks when a selected `(Index) Nested Loop` is ranked below a faster `Hash Join`; e020 loses 92.12 s on the same pairs. The e036 selected side is 4.4x low (-0.64 dex) while Hash is nearly calibrated (-0.04 dex). This is the largest part of the 442.0 s model loss in `tmp/step7/card_attribution/ ...
- **behaviour (step 2):** what the model does there (subplex step 2 = step4 code) E020/e036 JOB-complex Index Scans remain nearly flat with slopes 0.049/0.026. E036 predicts only 93--893 ms across this slice, is 6.0x low on the long band, and puts 14.0% of the scans at one mass (`tmp/step4/.../subplex_job_complex_w_optimal_w_idxs/curve.csv`). The model therefore fails to separate a few returned rows from the cost of repeat ...
- **cause (step 3):** why: which input or training cause (subplex step 3) `results/training_coverage/README.md` point 10 finds that a point lookup costs 3 us per loop below 1 GB but 31--34 us into IMDB's 1.2/1.9 GB tables. Default training has no >=1 GB lookup; complex and hint-index workloads add 313+122=435. The model receives total loop-folded rows, not rows per loop. E036 `input_gap.txt` independently leaves Actual ...
- **change:** Branch `agent/e044-loop-aware-rich` adds opt-in `PostgresTrueCardDetailLogLoops`. It retains total true card and adds `log10(num_loops)` plus `log10(1 + total_card / num_loops)` at every node. It trains on PostgreSQL roots plus complex and hint-index roots, the only selected mix with 435 labelled large-table lookups. Card injection supplies the corresponding plan-time loop count at each deployable ...
- **score:** 1.1250492547510667
- **verdict:** **Confirmed at the combined-treatment level, with incomplete attribution between the two new loop features.** The registered true-card (Index) Nested-Loop-vs-Hash loss, total model loss, JOB-complex Index-Scan slope, exact-input error, and both deployable scores improve in both aligned seeds. The Actual-Loops separator instead worsens and subplex does not map or ablate `log_num_loops` and `log_car ...
- **what only subplex showed:** The 1.125 leaderboard score alone is an oracle-card result and cannot establish deployment value. Subplex shows that the intended loop decision really changes in both seeds, that total model loss rather than only hit rate improves, and that the fair PostgreSQL-card score is 1.324. Card attribution also exposes the seed-sensitive 99.5/324.3-s card loss, while aligned flips identify AP-aggregate as  ...

### e045-lookup-data-control

- **targeted (step 1):** where selection fails (subplex step 1) E020/e036 lose 92.12/238.24 s on true-card `(Index) Nested Loop vs Hash Join` decisions. E036's selected loop side is 4.4x low while Hash is correct, and this pair dominates its 442.0 s model loss (`report/summary.json`, `card_attribution.txt`). This cell tests whether labels alone explain that loss.
- **behaviour (step 2):** what the model does there (subplex step 2 = step4 code) The JOB-complex Index-Scan slopes are only 0.049/0.026 in the two true-card seeds; e036 remains 6.0x low on long scans with a 14.0% prediction mass (`curve.csv`). E035 already showed that complex roots alone collapse the slope to 0.087; candidate-plan hint support is the untested data contribution.
- **cause (step 3):** why: which input or training cause (subplex step 3) Default roots contain no point lookup into a >=1 GB table. Complex plus hint-index roots add 313+122=435, with 17--23 us per-loop labels closer to IMDB's 31--34 us. However the baseline input still folds loops into total cardinality, so it cannot distinguish one lookup returning 1,000 rows from 1,000 one-row lookups. E036 `input_gap.txt` leaves A ...
- **change:** Branch `agent/e045-lookup-data-control` keeps the exact `PostgresTrueCardDetail` representation and adds only `complex_workload_200k_s1` and `workload_200k_s1_full_hints_idx` to the e020/e036 recipe. Comparing it with e044 isolates whether lookup support can help without an explicit loop decomposition.
- **score:** 1.1623771729069914
- **verdict:** **Refuted.** Contrary to the data-only control hypothesis, adding complex and hint-index roots robustly changes the named mechanism without an explicit loop decomposition: true-card (Index) Nested-Loop-vs-Hash loss falls from 92.12/238.24 s to 20.20/29.98 s, and total model loss falls from 312.1/442.0 s to 234.1/188.0 s. The diagnostic true-card mean score improves 8.5%, from 1.271 to 1.162. This  ...
- **what only subplex showed:** The 1.162 true-card score and 7/0 reference count hide two facts that only subplex exposes. First, the control mechanism moved far more than predicted: training support alone removes 78--87% of the named loop-vs-Hash loss and 25--57% of total model loss. Second, that improvement is not robust to deployable cards: card attribution shows 686--821 s of added loss, while seed comparison localizes stab ...

### e046-loop-input-control

- **targeted (step 1):** where selection fails (subplex step 1) With true cards, `(Index) Nested Loop vs Hash Join` loses 92.12 s in e020 and 238.24 s in e036. The selected loop side is 4.4x low against a calibrated Hash side in e036, making repeated lookup pricing the largest identified component of model loss (`summary.json`, `card_attribution.txt`).
- **behaviour (step 2):** what the model does there (subplex step 2 = step4 code) E020/e036 JOB-complex Index Scans have slopes 0.049/0.026 rather than expanding with runtime; e036's estimates occupy only 93--893 ms and are 6.0x low on the long slice (`curve.csv`). Explicit loop count should widen this curve even before adding the rare large-table examples.
- **cause (step 3):** why: which input or training cause (subplex step 3) The parser folds loop multiplicity into cardinality. `input_gap.txt` still finds a 2.112x Actual-Loops runtime split and exact-input model/oracle q50 2.234/1.088. Raw `est_loops` failed in e005 because it was linearly scaled, trained on estimated cards, and had no big-table lookup support. This control instead uses exact true-tier loops and a log ...
- **change:** Branch `agent/e046-loop-input-control` changes only the featurization to `PostgresTrueCardDetailLogLoops`: total true cardinality plus `log10(num_loops)` and `log10(1 + rows_per_loop)`. Training remains `workload_200k_s1`, so comparison with e044 isolates the interaction with rich lookup labels and comparison with e020/e036 isolates the input design.
- **score:** 1.21227676490951
- **verdict:** **Inconclusive overall, with the local loop-ranking effect confirmed.** Explicit log loops plus log rows per loop cuts the registered true-card (Index) Nested-Loop-vs-Hash loss by about 90% in both aligned seeds and steepens the JOB-complex Index-Scan curve in both. It also improves the deployable PostgreSQL-card score from 1.603/1.606 to 1.345/1.498. However, total true-card model loss rises from ...
- **what only subplex showed:** The 1.212 leaderboard score makes e046 look uniformly dominant. Subplex shows a sharper result: the registered loop failure really collapses across seeds and PostgreSQL-card sensitivity falls, but AP scan loss grows by hundreds of seconds and total model loss worsens. `seed_compare.txt` establishes which benchmark directions hold in both seeds, while card attribution shows that the deployable gain ...

### e047-loop-aware-full

- **targeted (step 1):** where selection fails (subplex step 1) E044 is the first two-seed candidate to beat SUMO on both deployable tracks: PostgreSQL-card scores are 1.301/1.347 and repaired-card scores 1.220/1.315. Its true-card `(Index) Nested Loop vs Hash` loss is 13.39/7.37 s, down from 92.12/238.24 s in aligned e020/e036 controls, and total model loss is 217.5/173.2 s rather than 312.1/442.0 s (`seed_compare.txt`,  ...
- **behaviour (step 2):** what the model does there (subplex step 2 = step4 code) The e020/e036 JOB-complex Index-Scan slopes 0.049/0.026 rise to 0.245/0.177 in e044, removing the flat repeated-lookup response. The remaining PO-index curve is flat near 170 ms only through 83 ms, while the costly JOB-complex lookup slice now separates long scans (`curve.csv`, `curve.txt`).
- **cause (step 3):** why: which input or training cause (subplex step 3) The round-8 factorial identifies an interaction. Lookup data alone lowers model loss but makes the PostgreSQL-card score 1.714/1.700; loop inputs alone repair JOB but create 261/394 s of Index-vs-Seq loss. Together they give the e044 results above. Exact-input model/oracle q50 improves 3.194/1.088 to 2.450/1.087. A longer run tests whether valida ...
- **change:** Promote the exact e044 code and data recipe from 40 to 100 epochs on both seeds. No architecture, input, data, optimizer, or checkpoint-selection rule changes; branch `agent/e047-loop-aware-full` contains the same default-off `PostgresTrueCardDetailLogLoops` implementation.
- **score:** 1.1195113487390191
- **verdict:** **Refuted as a longer-training confirmation, despite retaining strong selection in both seeds.** All registered Step-1, Step-3 and deployable-score thresholds pass, but the registered JOB-complex Index-Scan slope changes from 0.177 in parent seed 10 to **-0.650**, crossing the explicit `<=0.05` refutation line. The score therefore cannot confirm preservation of the named curve mechanism in every s ...
- **what only subplex showed:** The 1.120 score and 7/0 benchmark row alone make e047 look like an unqualified promotion. Subplex shows the more useful result: decisive loop loss, total model loss and both deployable-card tracks remain strong, but the exact registered curve mechanism fails dramatically in seed 10. It also shows that this failure does not currently decide the loop-vs-Hash picks, separating selection-margin robust ...

### e048-loop-count-only

- **targeted (step 1):** where selection fails (subplex step 1) E044 lowers aligned true-card `(Index) Nested Loop vs Hash` loss from 92.12/238.24 to 13.39/7.37 s and total model loss from 312.1/442.0 to 217.5/173.2 s. The two new fields were changed together, so the framework cannot yet assign this gain to loop multiplicity or rows per loop.
- **behaviour (step 2):** what the model does there (subplex step 2 = step4 code) JOB-complex Index-Scan slope rises from 0.049/0.026 in e020/e036 to 0.245/0.177 in e044. This is the registered behavioral change to retain: repeated lookups no longer collapse into a flat band.
- **cause (step 3):** why: which input or training cause (subplex step 3) Default input folds `act_loops * rows_per_loop` into total card. E044 adds both log loop count and log rows per loop, but subplex cannot map either field and still reports Actual Loops as a 2.247x separator. Because the node already receives total true card, explicit loop count is sufficient to recover rows per loop and is the direct representati ...
- **change:** Branch `agent/e048-loop-count-only` adds default-off `PostgresTrueCardDetailLogLoopCount`, retaining only `log10(act_loops)` beside the original total-card features. Data and all other settings exactly match e044, including the 435 labelled large-table lookup examples.
- **score:** 1.1258203380178702
- **verdict:** **Inconclusive for attributing e044's gain to loop count alone.** Loop count alone preserves the registered decisive loop losses, JOB-complex Index-Scan slope, deployable-card scores and strong selection in both seeds, but exact-input model q50 worsens to **3.770**, crossing the explicit `>=3.2` Step-3 refutation line. The score therefore did not move through the complete preregistered cause. Agai ...
- **what only subplex showed:** The 1.126 score alone makes e048 look like a complete one-feature reproduction of e044. Subplex shows the sharper result: loop-count-only retains the intended decisive pair and curve response, while global exact-input use regresses past the no-loop control, total model loss worsens, and AP-aggregate remains a cross-seed side effect. This separates robust selected-margin behavior from broad subplan ...

### e049-rows-per-loop-only

- **targeted (step 1):** where selection fails (subplex step 1) E044 reduces true-card `(Index) Nested Loop vs Hash` loss from 92.12/238.24 to 13.39/7.37 s and total model loss from 312.1/442.0 to 217.5/173.2 s. Since both loop fields entered together, this experiment is the complementary field ablation required to explain that gain.
- **behaviour (step 2):** what the model does there (subplex step 2 = step4 code) E044 changes JOB-complex Index Scans from slopes 0.049/0.026 to 0.245/0.177. The rows-per-loop coordinate directly separates one lookup returning many rows from many point lookups, so it may retain the improved curve even without receiving loop count explicitly.
- **cause (step 3):** why: which input or training cause (subplex step 3) The model already receives total true card. Adding `log10(1 + total_card / loops)` makes per-lookup work visible and makes loop count algebraically recoverable, but only through a harder nonlinear relation. If this run loses e044's gain while e048 retains it, direct multiplicity—not duplicated decomposition—is the cause. `input_gap.txt` currently ...
- **change:** Branch `agent/e049-rows-per-loop-only` adds default-off `PostgresTrueCardDetailLogRowsPerLoop`, retaining only log rows per loop beside the original total-card features. The rich e044 training mix and all other settings are unchanged.
- **score:** 1.104552014693939
- **verdict:** **Confirmed on the registered true-card mechanism:** rows per loop alone preserves the loop-tail correction in both seeds, the JOB-complex Index-Scan response and exact-input q50 move as predicted, and both seeds beat the fixed reference on all 7 benchmarks. The predicted ordering behind e048 is refuted, however: e049 is not consistently worse than loop-count-only, and its much worse PostgreSQL-ca ...
- **what only subplex showed:** The 1.105 mean score alone makes e049 look strictly better than e044. Subplex shows instead that its gain is specifically a lower true-card model loss, while injected PostgreSQL estimates add more than 526 s and erase e044's deployable advantage. The decisive-pair and curve evidence also shows that rows per loop really fixes the registered loop failure rather than winning through unrelated benchma ...

### e050-loop-aware-scan-hints

- **targeted (step 1):** where selection fails (subplex step 1) After fixing repeated lookups, e044 still loses 43.56/52.43 s in total on `Index Scan vs Seq Scan`. Its AP-aggregate ratio is 1.111/1.168 versus 1.062/1.063 for e020/e036. Decisive AP and AP-aggregate nodes have 0% >10x cardinality error, so this is a model/data failure rather than the join-card problem.
- **behaviour (step 2):** what the model does there (subplex step 2 = step4 code) E044's AP-aggregate global slope is already 0.99, but it still makes 63--76 wrong picks and leaves Index-vs-Seq decisive losses of 19--32 s per benchmark/seed. This is a local access-path margin failure, not the old flat global curve. PO-index separately remains flat near 170 ms below 83 ms.
- **cause (step 3):** why: which input or training cause (subplex step 3) PostgreSQL-root training has 18,847 expensive uncorrelated index scans, but never beside the Seq Scan alternative for the same query. The stratified scan workload adds 22,093 such paired alternatives across non-IMDB databases. E036's correlation intervention moves access-path predictions only 0.1--0.8%, although low-correlation high-selectivity s ...
- **change:** Branch `agent/e050-loop-aware-scan-hints` keeps e044's loop-aware code and rich lookup data and adds only `scan_only_s1_access_path_hints_stratified` from all 19 non-IMDB databases. This isolates paired access-path support; true-card input, architecture, loss, and optimizer are unchanged.
- **score:** 1.125992312617381
- **verdict:** **Refuted:** paired scan alternatives made the registered correlation response larger but increased total Index-vs-Seq loss from 43.56/52.43 s to 67.29/73.18 s, crossing the `>60 s` refutation line in both seeds; both seeds remain 7 better / 0 worse than the fixed Zero-Shot reference, but the mean score is unchanged from e044.
- **what only subplex showed:** The unchanged 1.126 mean score hides opposite seed outcomes (1.084 versus 1.168). Step 1 identifies the failed target as larger Index-vs-Seq loss, Step 2 exposes the seed-10 slope inversion and Seq-Scan overprediction, and Step 3 shows why a larger correlation response is insufficient: it is nearly common-mode across AP-aggregate alternatives rather than a reliable margin signal. Subplex's correla ...

