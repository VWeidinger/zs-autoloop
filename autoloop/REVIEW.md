# Supervisor review

## 2026-12-03 - review after round 3 (applies to rounds 4 and 5)

Good: one-factor experiments with pre-registered targets, and honest refutations (e012 refuted e010). Keep
that discipline. But the first three rounds were too conservative: 15 of 17 experiments only combined
existing flags, nothing changed the model structure, and the training data was only ever extended.
Change that.

### 1. Seeds: what counts as a result
- e010 (1.633) did not replicate (1.831 / 1.891 on seeds 10 / 11). Single-seed differences of 10-15 % can be noise.
- Replicate only promising results: an experiment that beats the baseline proxy e000 (1.804) by more than 5 %
  gets a second seed before anything builds on it. A worse single-seed result is not replicated, unless subplex
  shows that the targeted mechanism moved as predicted (then the idea may be right and the seed unlucky).
- Round 4: replicate e011 (1.546), e007 (1.570) and e013 (1.617) on seed 10.

### 2. Model structure: rebuilding is allowed now
Evidence: the lookup Index-Scan est-card elasticity stays at 0.01-0.13 (truth 0.43) across e004, e007, e010 and
e011. Index Scans stay flat at ~136 ms over five decades of runtime. AP shows a ~756 ms floor. The model does not
learn these responses from new inputs: something in the structure makes it sluggish.

You may now change the architecture substantially, inside the plain zeroshot code path and behind a flag, so
subplex keeps working. Not allowed: a new model family that subplex cannot annotate (see SUBPLEX_GUIDE.md),
e.g. a standalone transformer model.

Directions (challenge them, choose by the diagnosis):
- **Node networks:** replace the per-node MLPs with new layers, residual or gated connections, normalisation,
  or per-operator-type networks (experts). Check whether the model is too large or over-regularised, and test a
  smaller one.
- **Message passing:** attention over the children instead of summing them. Use fewer passes if repeated
  aggregation smooths small inputs away.
- **Filter encoding:** redesign how predicates are encoded, e.g. as a set of predicates carrying their column
  statistics, instead of the current filter tree.
- **Readout and regression:** per-operator outputs that are summed or combined SUMO-style, so every node
  carries cost (this extends the subtree-supervision direction). Components that are monotone in cardinality,
  so the card response cannot collapse to zero. A loss or target scaling that removes the floor.

For every structural experiment, name the subplex number it must move (an elasticity, a step 2 slope, the
floor) and measure it.

### 3. Cardinalities: a ladder of three models
At decisive nodes, JOB and JOB-complex have > 10x card errors in 75.6 % and 90.5 % of picks; AP and PO-idx in
0 % and 4.7 %. So the AP/PO failures are model bias, and the JOB failures are largely input error. Quantify that:
- **Upper bound (diagnostic, not a candidate):** train and test with true cardinalities
  (`PostgresTrueCardDetail`), with the e000 recipe.
- **Card-free model (research idea):** no est_card, and no inputs derived from it. The model has to learn
  selectivity directly from the PostgreSQL statistics it already receives (table and column statistics,
  filter literals, and histogram/MCV information if it is available in the parsed plans). This is one model,
  not a second card estimator. It may lose on JOB at first. The question is whether it is less brittle where
  PostgreSQL's estimates are badly off.
- **Baseline (PostgreSQL estimates)** sits between them.

Report per benchmark where each model sits; that splits the error into a cardinality part and a model part.
Round 4: the upper bound. The card-free model in round 4 if you can implement it in the PLAN phase, else in
round 5.

### 4. Training data: select, not only add
- Use step 7 to find failure modes that have no labelled training support or whose training databases disagree.
  Then filter, stratify, reweight or drop workloads or databases, and show the change in support with
  `evidence_for`. Justify every data choice with step 7 or with the consistency check below, never with IMDB
  scores alone.
- Optional, your decision: an IMDB-free consistency check of the training data (CPU, during PLAN). Look for
  duplicate or near-identical plans with very different runtimes, parents faster than their children,
  timeouts and cold-cache outliers, and databases whose cost/runtime relation disagrees with the others. If it
  finds a clearly bad subset, test one run without it.

### 5. Exploration and effort
- Every round, at least 3 of the 8 runs are **bold**: a structural change, a new data selection, or the
  card-free model. They are judged by whether they move the diagnosed subplex number, not only by the score.
  A bold idea may take two rounds: implement and smoke-test it in one, tune it in the next.
- No more experiments that only flip existing flags, except replications and the true-card upper bound.
- Your PLAN phase may now use up to $35 and 120 minutes. Use that for real implementation and careful CPU smoke
  tests; there is no need to finish quickly. Keeping tool output small still matters: that is about
  efficiency, not effort.

### Round 4: the 8 runs (8 GPUs may now run at the same time)
- 3 replications: e011, e007 and e013 on seed 10.
- 1 true-card upper bound.
- 4 bold runs: at least two structural, plus the card-free model and/or a step 7 data selection.

## 2026-12-03 evening - addendum for round 5 (sections 1-5 still apply)

### 6. Startup time as a second target: at least one experiment in round 5
New data, prepared for you (read-only): `/mnt/labstore/vweidinger/subplex/learned_db/runs/parsed_plans3_aug/`
(and `parsed_plans50_aug/` for the JIT-feature branch). These are copies of the parsed training workloads
(`workload_200k_s1`, `complex_workload_200k_s1`, `full_qo_complex_workload_200k_s1`; IMDB excluded): same
plans, same order, same labels, plus fields from the raw EXPLAIN ANALYZE output on every node. Read the
`README.md` there first (field list, loop convention). Use it with `plans_dir:` set to that absolute path
and the usual `workload_names`. The test workloads stay the harness's parsed_plans3 ones.

The experiment: a per-node auxiliary head that predicts the **startup time** (`act_startup_time`) next to the
total time, with a shared encoder, behind a flag. Selection still uses the total-time prediction. Mask the
startup loss with the root flag `aug_exec_ok` (timed-out plans only have the plan-time fields).
Why: lazy JIT compilation, hash builds and sorts are paid before the first tuple. JIT is the top
missing-feature candidate for the baseline (e000 `feature_gap.txt`: `jit_present`, `jit_total_ms`), and our
JIT features stayed weak and unlocalised. A startup target puts that cost on the node where it happens.

**Loops, which you must handle explicitly:** PostgreSQL prints Actual Startup/Total Time per loop. The data
follows the parser's convention: `act_startup_time = Actual Startup Time x Actual Loops` (loop total, like
`act_time`), and `act_startup_time_per_loop` keeps the printed value. For the inner side of a nested loop:
- The per-loop average hides an expensive first loop and cheap rescans.
- Per-loop times are rounded to 0.001 ms, so for many-loop index scans the startup equals the total and
  carries a large rounding error.
- `est_startup_cost` and `pg_cost` are per loop, while `est_card` already includes `est_loops`.
Decide how the head treats this (predict per loop and scale by loops, or mask/weight many-loop nodes, or a
separate first-loop term), write the choice into hypothesis.md, and test it on CPU before submitting. If
the PLAN budget allows, run two variants of the loop handling.
Predicted framework change: name it, e.g. the JIT effect in `feature_gap.txt`/`input_gap.txt`, the step 2
slice of JIT-compiled or Hash/Sort nodes, and the step 1 picks with a JIT-paying decisive node.
Not wanted: uncertainty/variance heads. Learning machine or compiler behaviour (fine-tuning on the target
system) is only the long-term motivation for a separate startup target; do not build it now.

### 7. New step 3 evidence on every run: the inputs the model never sees
From now on the harness also runs, on every run, the missing-feature scan (`feature_gap.txt`) and the gap
against the model's decoded input (`input_gap.txt`); see AGENT_BRIEF section 9 and SUBPLEX_GUIDE "Raw
plans". Use them in Step 3 of every hypothesis and analysis. Known so far:
- JIT dominates the e000 missing-feature list.
- Hash spills are "derivable": they follow from est rows x width vs work_mem, so the model failed to learn
  them.
- 31 % of JOB-light candidate plans spill (hash batches > 1 or a sort to disk), and every model
  underestimates them (median est/act 0.57-0.65). The training data has almost no spills. Spills have not
  decided picks yet (e007 lost 12 s JOB-light and 38 s JOB-complex through spilling picks), so treat them as
  a Q-error and diagnosis topic, not the main target.
- Plan-time fields (`est_startup_cost`, `join_type`, `inner_unique`, `agg_strategy`,
  `planned_hash_batches`) are allowed as **inputs** later. Not in round 5: the IMDB test and subplex subplan
  sets do not carry them yet, so such a model could not be evaluated or explained.
- Execution-time fields (`act_startup_time`, `hash_batches`, `sort_on_disk`, `peak_memory_kb`, cache
  counters, ...) are targets, diagnosis and data-selection tools, never inputs.

### Round 5: the 8 runs
- At least 1 startup-time experiment (section 6), 2 if you test two loop treatments.
- Replicate (seed 10) only the round-4 results that beat e000 by > 5 % (section 1).
- The rest: bold runs (section 5), each grounded in step 3 evidence, now including `feature_gap.txt` and
  `input_gap.txt`.
