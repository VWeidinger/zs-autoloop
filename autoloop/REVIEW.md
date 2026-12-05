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
- PLAN may use up to $35 and 120 minutes when a structural change needs it. That is a ceiling, not a target:
  do not spend tokens without need, and keep tool output small.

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

## 2026-12-05 - evidence for round 6 (measured by the supervisor; check and use it)

### A. Rules
- **Build on plain Zero-Shot (`pm-zeroshot-*`) only.** SUMO is the bar, not the base. Rebuilding SUMO ideas inside
  the Zero-Shot code is allowed: per-operator outputs, subplan supervision, a cardinality head. Building on
  `pm-zs_sumo` models or their code is not. e033 (SUMO with the e000 recipe) is a queued comparison run only.
- **The bar:** PostgreSQL (score 1.616, JOB score 4.53) and the SUMO reference (1.476, JOB score 3.02); see
  LEADERBOARD.md. A result counts with 2 seeds and above the seed noise (5-10 %).

### B. Why JOB / JOB-complex fail: what the training data never shows
Measured on the parsed plans (join nodes, deduplicated):

| | train workload_200k_s1 | train many-joins hints | JOB-light | JOB | JOB-complex |
|---|---|---|---|---|---|
| tables per plan (median / max) | 3-4 / 5 | 11 / 16 (labelled: up to 8) | 5 / 5 | 11 / 17 | 15 / 16 |
| join on a non-key column at the node | 15 % | 18 % | 14 % | 29 % | 41 % |
| >= 1 non-key join below the node | 24 % | 28 % | 41 % | 77 % | 88 % |
| LIKE filter below the node | **0 %** | 44 % | 0 % | 61 % | 69 % |
| join card error > 10x | 15 % | 8 % | 28 % | 29 % | 36 % |

- **The standard training set (`workload_200k_s1`, also `_full_hints_idx`) has no LIKE and no IN predicate at all.**
  JOB and JOB-complex are full of them (JOB-complex: 12.8k LIKE, 14.4k IN). The model has never been trained
  on these filter encodings. Files that do contain them: `complex_workload_200k_s1` (never used so far!),
  `full_qo_complex_workload_200k_s1` (e007/e018) and `complex_workload_many_joins_hints`.
- **JOB-complex was built to break estimators:** 30 hand-written queries with joins on non-PK/FK columns, joins on
  string columns and complex filter predicates (Wehrstein et al., AIDB 2025). Our numbers confirm it: 41 % of
  its join nodes join on a non-key column, and 88 % have one below.
- **Plan size:** JOB plans have 11-17 tables, and the training plans at most 5. The only JOB-sized training data
  is `complex_workload_many_joins_hints` (baseball, credit, financial, geneea, tournament; about 7.6k
  plans with runtime labels, the rest timeouts). It has never been used.
- **Mixing in the index-hint data is not the lever:** Zero-Shot trained on `full_hints_idx` (pm-zeroshot-hi)
  scores 1.794, the same as pg_opt (1.808). It brings more index scans, merge joins and sorts (closer to JOB's
  operator mix) but no LIKE/IN and no bigger joins. SUMO's lead over Zero-Shot is therefore most likely
  architecture (per-operator outputs and subplan supervision), which e033 will check under equal data.

### C. Is the cardinality error predictable across databases? (supervisor test, CPU)
A gradient-boosted model trained only on the training databases' join nodes predicts log(act/est) from
plan-time features: tables below, non-key and string joins (here and below), LIKE/IN below, estimated
selectivity, child estimates, operator.
- On IMDB the predicted error correlates with the true one: Spearman 0.40-0.48, and 0.43-0.56 when the many-joins
  data is added.
- With many-joins it corrects JOB-light on 72 % of the join nodes (> 10x errors 28 % -> 21 %) and JOB on 58 %
  (29 % -> 23 %). JOB-complex barely improves.
- The strongest signal is the number of **non-key joins below a node**: in training, > 10x errors occur on 40 % of
  the nodes with one, against 7 % without.

So the model *can* learn when PostgreSQL's estimate is unreliable, if it gets these signals and labels.

### D. What to try in round 6 (Zero-Shot only; each needs a subplex prediction as usual)
1. **Training data with JOB's predicate types:** add `complex_workload_200k_s1` (LIKE/IN, single plan per query)
   to `workload_200k_s1`, and separately `complex_workload_many_joins_hints` (JOB-sized). One factor per run.
2. **Card-reliability features per node** (plan-time, from the statistics already in the files):
   - non-key joins here and below (a join column is a key when n_distinct = -1);
   - string joins;
   - number of LIKE / IN predicates below;
   - number of joins below;
   - estimated join selectivity.
3. **Cardinality head:** an auxiliary per-node output predicting log(act_card / est_card), supervised with the
   act_card labels that every training node already has. Its prediction or hidden state feeds the parent.
   This is the E2E-Cost / QueryFormer multi-task idea, and TiCard's log correction; SUMO's code has a similar
   `cardinality_estimation` option, which you may rebuild in Zero-Shot but not use directly.
4. **True-card track:** the best base on true cardinalities, to measure the model part apart from the
   cardinality part (e020: JOB 1.33, JOB-complex 1.87 remain with true cards).
5. **Not recommended: `sample_vec`** (1000-row sample bitmaps in augmented_plans3). On filtered base-table scans,
   PostgreSQL's estimate is better than the sample estimate on 80-98 % of the scans. 75-77 % of the JOB and
   JOB-complex scans have zero sample hits, because their filters are too selective. The cardinality problem is
   at joins, not at scans.
