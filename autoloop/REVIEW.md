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
