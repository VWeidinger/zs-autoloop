# subplex feedback (written by the agent, reviewed by the supervisor)

Format per entry: `## <date> <phase>`, then what you tried, what was missing, and a concrete proposal.

## 2026-12-02 ANALYSE e001-baseline-pgopt-full

Compared benchmark flips and decisive nodes with the complex-workload counterfactuals. The framework shows both moved, but cannot attribute an individual changed pick to table size, cardinality, or another correlated input. Add a CPU report that applies one-input-at-a-time interventions to each selected/optimal decisive-node pair and reports the resulting rank-margin change, aggregated by benchmark and decisive operator pair.

## 2026-12-02 ANALYSE e002-scan-hints

The experiment changed the training workloads, but step 7 was available only for the reference training index, so the 1.7% labelled-twin support diagnosis had no after value. Add a per-run workload-support report that reuses plan structure without GPU annotation and reports labelled/unlabelled twin coverage by added workload, including the labels responsible for the largest prediction-scale changes.

## 2026-12-02 ANALYSE e005-loop-feature

The loop elasticity in `comparison.csv` perturbs `est_loops` together with folded `est_card`, so it cannot isolate the newly added loop input. The pure `loops_only_x10` check is also labelled `not-an-input` although the checkpoint declares `PostgresEstWithNumLoops`. Detect the checkpoint feature schema and report a pure-loop ICE elasticity (with fixed `est_card`) when `est_loops` is present, reserving `not-an-input` for models whose schema truly omits it.

## 2026-12-02 ANALYSE e003-subplan-loss

The predicted scan-root elasticity baseline came from `subplex_workload_200k_s1`, but per-run step 3 emitted only `subplex_complex_workload_200k_s1`, so no exact same-dataset after value existed. Run the counterfactual on both standard and complex 200k workloads, or let the hypothesis declare a required dataset and preserve that dataset in the per-run report.

## 2026-12-02 ANALYSE e011-index-cond

Step 3 did not intervene on the newly added `is_index_cond` input, so it could not determine whether the selection changes came from direct use of that role after the proxy est-card elasticity missed its target. Add feature-schema-aware categorical toggles and report prediction deltas by operator/lookup slice plus selected-vs-optimal rank-margin changes for decisive benchmark nodes.

## 2026-12-02 ANALYSE e006-hint-context

The experiment's preregistered before-values use the same-seed e000 comparator, but `flips_*.csv` and decisive summaries compare only against the fixed historical reference. Add `--compare-model` support to the CPU report stage and emit parent/comparator flip counts, runtime deltas, and decisive-pair changes; this would avoid reconstructing 62 JOB and 15 JOB-complex plan flips from candidate tables.

## 2026-12-03 ANALYSE e008-rank-hints

The `pm-zs_rank` checkpoint resolves to `ZeroShotRankingModelConfig`, which annotation does not support, so all preregistered step-1 decisive pairs, step-2 curves, and step-3 counterfactuals lacked after-values. Add a `ZeroShotRankingModelConfig` loading/annotation adapter that emits the same node and root schema as plain Zero-Shot, plus a coverage test that runs report, curve, and counterfactual stages on a small ranking checkpoint. Until that exists, have experiment validation warn that this family cannot produce the required framework evidence.

## 2026-12-03 ANALYSE e013-outcol-prune

The model change failed while annotating `physical_operator`, after AP and AP-aggregate annotations
had completed, so the normal pipeline emitted no summary and skipped every later independent
benchmark and step. Continue past per-benchmark annotation failures where possible, then run report
and curve on completed datasets and emit a partial summary with explicit coverage and errors. This
would preserve causal evidence without hiding the model-code defect or fabricating missing values.

## 2026-12-03 ANALYSE e019-outcol-prune-repl

The run completed report and curve outputs, then its own model code failed during counterfactual
featurization. The pipeline emitted no `stages_status.json` and skipped `feature_gap.txt`,
`input_gap.txt`, shape and watchlist outputs, so successful and failed coverage must be inferred from
files and the log. Write stage status incrementally in a `finally` path, isolate model-dependent
counterfactual/input extraction from model-independent diagnostics, and continue independent CPU
stages after recording the model-code exception.

## 2026-12-03 ANALYSE e020-true-card-upper

The `PostgresTrueCardDetail` model consumes actual cardinality, but step 6 still perturbs PostgreSQL
`est_card`; its reported est-card elasticity and oracle-card effect are therefore zero by construction,
not a measurement of the new input's influence. Add feature-schema-aware interventions that perturb the
cardinality actually consumed by the checkpoint, label it explicitly in `input_gap`, and report the
selected-vs-optimal rank-margin change by benchmark and decisive pair. For diagnostic true-card models,
also support the four train/test PG-card/true-card combinations so training and evaluation effects can be
separated, especially when a zero-card-error control benchmark such as AP changes unexpectedly.

## 2026-12-03 ANALYSE e017-index-cond-repl

Two seeds reproduced AP Index-vs-Seq regret near 39 s, but the counterfactual still cannot test the only
changed input and `input_gap.txt` says its signature drops `is_index_cond`. Extend model-input extraction
and counterfactuals with a feature-schema-aware `is_index_cond` toggle, then report prediction and
selected-vs-optimal margin deltas for AP decisive nodes. This would distinguish direct flag use from a
seed-stable correlated ranking change.

## 2026-12-03 ANALYSE e021-operator-sum

The hypothesis targeted the reference tree-structure report's global negative-implied-self and
strong-edge-inversion rates, but per-run step 3 emitted only the limited Merge-Join probe and annotated
only complex 200k. I had to call the CPU tree-coherence API manually to obtain comparable complex
after-values, while the exact standard-200k after-value remained unavailable. Run the coherence part
of `step6.tree_structure` for every external model on both standard and complex 200k, emit a small
summary in the run folder, and make the entry point honor `SUBPLEX_TMP_DIR` and external run paths.

## 2026-12-03 ANALYSE e023-card-free

The model added a deterministic 16-bin literal sketch, but `input_gap.txt` still describes filter literals
as dropped and the counterfactual has no intervention for that new feature block. Extend model-input
extraction to include custom featurization fields in the exact signature, then add a literal-only
intervention that changes predicate literals while holding operators, statistics and cardinality fixed.
Report prediction deltas and selected-vs-optimal margin changes at decisive nodes; this would distinguish
literal collisions from a sketch that the model structurally ignores.

## 2026-12-04 ANALYSE e022-child-attention

The hypothesis targeted the reference Hash Join table-count response (+0.14 estimate versus -0.28
truth), but per-run counterfactual, feature-gap and input-gap outputs contain no comparable
`sub_n_tables` after-value. Add a CPU structure-response stage over each external model's annotations
that emits standardized estimate/truth responses to subtree table count and `est_children_card` by
operator, using exactly the reference report's definitions. Store the comparator and after rows together
so structural aggregation changes can be causally checked without rerunning GPU attribution.

## 2026-12-04 ANALYSE e031-predicate-set

The change replaces logical predicate-tree routing with direct atomic-predicate set pooling, but the
decoded-input signature and counterfactuals do not represent predicate graph topology. Add a
topology-aware intervention that holds atomic predicate operators/statistics fixed while comparing tree
and set aggregation, and report prediction plus selected-vs-optimal margin deltas at decisive scan nodes.
This would distinguish direct use of the new routing from correlated AP curve changes across checkpoints.

## 2026-12-04 ANALYSE e032-monotone-card

The new readout adds a base decoder to summed per-operator bias and positive card-slope terms. Existing
counterfactuals verify whole-model monotonicity and elasticity, but cannot identify which component changed
AP/PO rank margins while the registered JOB scan curve worsened. Add an external-model component-ablation
hook that emits each additive prediction term and recomputes selected-vs-optimal margins with base, operator
bias, and card slope removed in turn, aggregated by benchmark and decisive operator pair.

## 2026-12-04 ANALYSE e025-operator-sum-repl

Operator sum replicated the AP floor and slope fix, but lookup Index-Scan table-size elasticity changed from
+0.915 on seed 9 to -0.138 on seed 10. Whole-model counterfactuals cannot identify which positive node
contribution causes that reversal. For additive readouts, export each node's contribution and aggregate it by
operator/context, then recompute selected-vs-optimal margins after ablating each contribution group. This would
separate unstable lookup decoding from stable standalone scan contributions.

## 2026-12-04 ANALYSE e027-startup-mask

The startup hypothesis required two JIT-conditioned after-values that the normal pipeline does not emit:
lost seconds where a decisive benchmark subtree contains the `jit_paid_here` leaf, and the standard-200k
tiny-JIT scan curve used for its 138/442-ms baseline. Join benchmark nodes to raw plans and add covariate
flags to `decisive_*.csv`, then annotate both standard and complex 200k and emit curves grouped by
`jit_paid_here`, JIT present, operator and pg-cost band. This would make startup-localisation targets
same-dataset and automatic rather than requiring a custom raw-plan join and a complex-workload proxy.

## 2026-12-04 ANALYSE e028-startup-per-loop

The shared startup head is trained but subplex and the training log expose no auxiliary prediction
quality, so a failed transfer cannot be separated into "the head did not learn startup" versus "it
learned startup but the shared encoder did not transfer it to total time." For auxiliary heads, export
masked validation q-error/bias and annotated per-node auxiliary predictions, then join them to the same
raw covariates and decisive subtrees used for the primary prediction.

## 2026-12-04 ANALYSE e029-operator-experts

Whole-model relabel counterfactuals show that operator sensitivity increased, but cannot expose or
ablate the new per-operator residual vectors at selected/optimal decisive nodes. Add a checkpoint hook
that exports base and expert residual representations, disables one expert at a time, and recomputes
rank margins aggregated by benchmark and decisive operator pair. This would identify which expert
caused the PO Index-Nested-Loop gain, PO-index Merge-vs-Hash regression, and AP direction reversal.

## 2026-12-07 ANALYSE e033-sumo-baseline-proxy

SUMO annotation and steps 1-2 succeeded, but counterfactual loading reported that zero of 166 checkpoint
tensors fit the reconstructed architecture, while decoded-input extraction failed because run metadata
lacked `feature_statistics`. Add an integration fixture for a current `pm-zs_sumo` external checkpoint that
runs annotation, counterfactual and input-gap end to end; persist the resolved feature-statistics path and
the full SUMO config in the run manifest rather than reconstructing them from the model string. Also make
the external-model return code/stage summary non-success when required step-3 sub-stages fail, since this run
returned subplex code 0 despite both causal-input stages being unavailable.

## 2026-12-08 ANALYSE e036-true-card-repl

`card_injection` cleanly reports per-benchmark ratios and q-errors under PostgreSQL and MCV-corrected cards,
but not the selected/optimal plan IDs, flips, or decisive nodes for those interventions. Emit candidate-level
predictions or standard Step-1 reports for each cardinality track, including changes from PostgreSQL to MCV
cards. This would localize which rank margins produce the 1.606 versus 1.413 scores and distinguish a card
correction from seed-sensitive global recalibration.

## 2026-12-08 ANALYSE e037-true-card-index-cond

The experiment's only added field is `is_index_cond`, but the rerun `input_gap.txt` still says that field is
dropped from the exact `Index Cond` signature, and counterfactuals cannot toggle it. Make decoded signatures
feature-schema-complete for custom featurizations and add a categorical `is_index_cond` intervention that
reports prediction and selected-vs-optimal margin changes by benchmark. Warn or fail the causal stage when an
experiment-declared input is omitted, so a better model q50 cannot be mistaken for evidence that the field was used.

## 2026-12-09 ANALYSE e038-baseline-seeds

This experiment exists specifically to measure seed stability, but the proxy policy produced Step 3 only for seed 10;
seed 11 has no counterfactual, feature-gap or input-gap artifacts. Add an all-seed mode for seed-control and replication
experiments, and emit one aligned report comparing each seed with its designated parent/reference: score and benchmark
range, direct selected-plan flips, decisive-pair lost seconds, registered curve quantities, and causal elasticities with
their across-seed spread. This would prevent opposing AP/JOB-complex tails from disappearing into a mean score and make
the hypothesis's elasticity-stability question answerable without manually joining per-run artifacts.

## 2026-12-09 ANALYSE e039-true-card-shuffle

This hypothesis targets training-order path dependence, but Step 3 again exists only for the first seed and no artifact
links the epoch's batch permutation to selected-versus-optimal margins. Extend the requested all-seed comparison with a
training-trajectory view: record the sampler epoch/permutation identifier and report validation-epoch margin and pick
volatility for the final Step-1 decisive statements. This would distinguish variance merely moved between AP and PO from
variance actually reduced by reshuffling, instead of inferring the training cause only from final checkpoints.

## 2026-12-09 ANALYSE e042-log-ndistinct-true

This two-seed input-normalization experiment has counterfactual/input-gap evidence only for seed 9, while
`card_injection` exposes the decisive PostgreSQL-card regression only as aggregate ratios. Apply the existing
all-seed and card-injection Step-1 proposals together: emit aligned per-seed invariance/response quantities plus
PostgreSQL/MCV selected-plan flips, decisive nodes and lost seconds. That would show which repaired `n_distinct`
perturbations changed the hard-join margins instead of leaving the causal link split across incompatible tracks.

## 2026-12-09 ANALYSE e043-operator-sum-true

This two-seed additive-readout experiment again has Step 3 only for seed 9, while its PostgreSQL/MCV-card
interventions expose only aggregate ratios. Combine the existing all-seed and card-injection proposals with
the e025 node-contribution export: report per-operator/context contribution ablations, flips and decisive lost
seconds under each card track. That would test directly which additive term creates the replicated PO
loop-vs-Hash tail while standalone AP slope and Seq-Scan table-size elasticity improve.

## 2026-12-10 ANALYSE e046-loop-input-control

The featurization adds `log_num_loops` and `log_card_per_loop` from true-tier `act_loops`/`act_card`, but
`input_gap.txt` leaves Actual Loops unmapped and the counterfactual's `loops_only_x10` still perturbs
`est_loops` while labelling loops a non-input. Discover custom numeric features from the resolved model schema,
map their raw provenance, and emit separate ablations/interventions for log loops and log rows per loop under
each card tier, including selected-versus-optimal margin changes by decisive pair. Warn when an experiment's
declared feature lacks a semantic mapping; otherwise the loop gain cannot be separated from duplicate log card.

## 2026-12-10 ANALYSE e045-lookup-data-control

This data-only cell adds complex and hint-index workloads containing 435 labelled large-table point lookups;
the registered loop-vs-Hash loss falls in both seeds, but current step 7 provides only the static coverage
count and cannot connect the added examples to changed decisive margins or separate the two workloads.
Emit a per-run before/after training-support report by workload: labelled-twin counts and label distributions
for each decisive subtree, plus leave-one-workload-out prediction or nearest-example influence on the
selected-vs-optimal margin. This would distinguish learning from the targeted lookup labels from broader
recalibration caused by the much larger workload expansion.

## 2026-12-10 ANALYSE e044-loop-aware-rich

The combined factorial cell lowers loop-vs-Hash and total model loss in both seeds and repairs the AP and
deployable-card failures of the one-factor cells, but the existing reports cannot attribute that interaction.
Apply the e046 schema-aware ablations for `log_num_loops` and `log_card_per_loop` together with the e045
per-workload support/influence report, then recompute decisive margins with each field and workload removed
alone and jointly. This would distinguish true loop multiplicity x lookup-support synergy from duplicate
log-card recalibration and quantify why the combination repairs each control's access-path tail.

## 2026-12-11 ANALYSE e047-loop-aware-full

The registered JOB-complex Index-Scan slope is retained in seed 9 but reverses from +0.177 to -0.650
in seed 10, while seed 10 still has only 4.59 s of loop-vs-Hash loss. Step 3 exists only for seed 9 and
`seed_compare.txt` does not align registered curves or custom-feature responses. Extend the all-seed report
to include registered curve rows and schema-aware ablations of `log_num_loops` and `log_card_per_loop`,
then recompute decisive margins with each field disabled. This would explain how good margins survive a
global slope inversion and distinguish a stable local effect from seed-specific calibration.

## 2026-12-11 ANALYSE e048-loop-count-only

The single-field ablation retains low loop-vs-Hash loss and positive JOB-complex Index-Scan slopes, but
exact-input q50 worsens from 2.450 in e044 to 3.770, while `loops_only_x10` still perturbs the unused
`est_loops` field. Add a schema-aware paired-checkpoint report for e044/e048/e049 that intervenes on
`log_num_loops` and `log_card_per_loop` separately and jointly, then recomputes exact-input q50, registered
curve rows, and selected-versus-optimal margins. This would distinguish local feature sufficiency from
global recalibration and make the three ablations directly comparable.

## 2026-12-11 ANALYSE e050-loop-aware-scan-hints

`filter_check --counterfactual --correlation` reports only the absolute median prediction change for
correlation 0 and 1. This experiment needed the signed response separately for forced Index and Seq plans
and, most importantly, the paired Index-minus-Seq margin change; the aggregate alternatives moved by the
same 5.9%, which the current summary hides. Report signed per-access-path responses, their differential,
paired-margin flips and lost seconds so correlation sensitivity cannot be mistaken for useful ranking signal.
