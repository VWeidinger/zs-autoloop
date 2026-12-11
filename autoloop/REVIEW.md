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

### B. What the training data does not show (re-measured 2026-12-07; replaces the numbers of 2026-12-05)
All 19 training databases, plans with a measured runtime, every logical join (query + set of tables) counted once.
"> 10x" = PostgreSQL's join cardinality estimate is off by more than 10x.

| | workload_200k_s1 | complex_workload_200k_s1 | many_joins_hints | full_qo_complex | JOB | JOB-complex |
|---|---|---|---|---|---|---|
| labelled plans (queries) | 886k | 177k | 7.7k (5 dbs) | 49k (721) | 21k (113) | 5.9k (30) |
| tables per query, median / max | 3 / 6 | 3 / 6 | 6 / 8 | 3 / 6 | 8 / 17 | 9 / 16 |
| queries with LIKE or IN | none | yes | yes | yes | most | nearly all |
| queries with a strict `>` | none | none | none | none | 50 % | 50 % |
| > 10x, all joins | 17 % | 16 % | 6 % | 10 % | 54 % | 62 % |
| > 10x, 2 tables | 9 % | 8 % | 1 % | 5 % | 15 % | 16 % |
| > 10x, 5 tables | 38 % | 37 % | 12 % | 22 % | 58 % | 64 % |
| > 10x, 6-8 tables | 66 % | 65 % | 14 % | (7 joins) | 79 % | 84 % |
| > 10x, 9+ tables | none | none | none | none | 89 % | 95 % |

- LIKE and IN never occur in `workload_200k_s1` or `_full_hints_idx`, so their one-hot operator inputs are untrained
  there. subplex `filter_check`: a LIKE costs 30 ns per row; e000 and e020 assume 4-6 ns, e007 and e018 (trained with
  LIKE) 19 and 32 ns. It is hardly a lever for selection, since all plans of a query share the filter: replacing every
  unseen operator by a known one moves e000 from 1.804 to 1.779 and e020 from 1.249 to 1.250. Also e007/e018 trained with LIKE/IN (full_qo_complex) and
  stayed at 6.65 / 8.04 on JOB-complex (e000: 6.47).
- Strict `>` and `<` are missing in the training plans too, but harmless: ldb_models encodes them as `>=` and `<=`.
- The training errors come from few databases: basketball 73 %, tpc_h 54 %, genome 39 % of the 2-5-table joins are
  > 10x off in the complex workload; nine databases are at 3 % or less.
- many_joins_hints adds plan size, not cardinality error (6 %).
- **Two-table joins are misjudged for another reason than non-key joins.** In JOB and JOB-complex 25 % of the key joins
  are off by > 10x, but only 2-3 % of the non-key joins. The filter on the small table picks an unusually frequent
  value: `keyword = 'character-name-in-title'` joined to movie_keyword is estimated at 34 rows and has 41,879.
  Zero-Shot sees neither the literal nor its frequency. Larger joins add the non-key fan-out on top.
- Source: subplex `results/training_coverage/README.md`. You can run `subplex.step7.workload_coverage` yourself (CPU; set
  SUBPLEX_TMP_DIR to your area) to check any training mix against the benchmarks.

### C. Is the cardinality error predictable across databases? (supervisor test, CPU)
Gradient boosting on plan-time features, trained on 200k + complex, never on IMDB:
- **The level: yes.** > 10x errors JOB 54 % -> 36 %, JOB-complex 62 % -> 41 % (median q-error 31 -> 6). Most of it is
  "more tables = more underestimated": the number of tables alone reaches 42 % / 45 %.
- **The order: hardly.** Among joins of the same query with the same number of tables, the spread of the error is
  the same before and after (JOB-complex 1.11 -> 1.10 dex). Plan selection needs exactly this order.
- Leave-one-database-out over the 19 training databases: no gain on average (15.1 % -> 15.1 %).
The 2026-12-05 statements "JOB-complex barely improves", "corrects 72 % of the JOB-light joins" and "many-joins data
improves the transfer" came from a biased node sample and do not hold.

### D. What to try in round 6 (Zero-Shot only; each needs a subplex prediction as usual)
1. **`workload_200k_s1` + `complex_workload_200k_s1`**: already queued by the supervisor as e034 (PostgreSQL cards) and e035
   (true cards), together with e000 and e020 a 2x2. Do not plan them again. After it,
   the IMDB complex subplans that subplex uses are closer to the training distribution: say so when comparing curves.
   `many_joins_hints` is a separate, smaller test of plan size.
2. **Card-reliability features per node:** tables and joins below first, then non-key joins and LIKE/IN below.
3. **Cardinality head:** auxiliary per-node output log(act_card / est_card), supervised with act_card, feeding the
   parent. Judge it by the order within a query (see C), not only by the q-error. Rebuilding SUMO's
   `cardinality_estimation` idea in Zero-Shot is allowed, using SUMO code is not.
4. **Column statistics on a log scale** (bold, promising): `n_distinct` is scaled linearly (scale 243), so IMDB's join
   columns enter with up to 4,200 units. Clipping it at inference, cardinalities unchanged, moves e000's JOB predictions
   by a factor of 3.8 (JOB-complex 4.5); the real runtime hardly depends on it (step 6 elasticity about 0.01 on Seq
   Scans). Clipping is no fix (JOB 2.06 -> 2.93, JOB-complex 6.47 -> 3.87). Train with log-scaled `n_distinct` (sign
   kept, behind a flag) and check that this sensitivity is gone.
5. **True-card track:** now the main recommendation, see section E.
6. **Not recommended: `sample_vec`** (1000-row sample bitmaps in augmented_plans3). On filtered base-table scans,
   PostgreSQL's estimate is better than the sample estimate on 80-98 % of the scans. 75-77 % of the JOB and
   JOB-complex scans have zero sample hits, because their filters are too selective. The cardinality problem is
   at joins, not at scans.

### E. Train on true cardinalities, test with estimated ones (2026-12-07, the strongest lead so far)
e020 was trained on true cardinalities. Its leaderboard row (1.249) also *tests* with them and is only an upper bound.
The supervisor tested the same checkpoint with cardinalities that exist before execution (one seed each):

| trained on | test cardinalities | score | JOB score | JOB | JOB-complex |
|---|---|---|---|---|---|
| PostgreSQL's (e000) | PostgreSQL's | 1.804 | 3.66 | 2.06 | 6.47 |
| true (e020) | PostgreSQL's | 1.603 | 3.93 | 2.12 | 7.26 |
| PostgreSQL's (e000) | + most common values | 1.667 | 2.77 | 2.09 | 3.68 |
| true (e020) | + most common values | **1.443** | **2.72** | 1.57 | 4.70 |

"+ most common values": the filter of a small key table (at most 300,000 rows) is evaluated before planning, the keys are
looked up in the at most 100 values ANALYZE keeps (30,000-row sample), and every join above is corrected.
Command, about 10 min on CPU, for every run trained with `act_card` features:

    cd ~/subplex && export SUBPLEX_TMP_DIR=/mnt/labstore/vweidinger/agent_zs-autoloop/subplex/<run_id>/tmp
    uv run --frozen --offline python -m subplex.step7.card_injection --run <run_id>

It prints the score for both kinds of test cardinalities. Rules:
- **Two tracks.** "PostgreSQL's cards" is the fair comparison with SUMO and PostgreSQL. "+ most common values" uses extra
  statistics and is reported separately as such. Never compare a score with true test cardinalities with either.
- This is the only IMDB data allowed at test time: column statistics and key-table lookups, as `card_injection` does it.
  Training and checkpoint selection stay free of IMDB.
- **Round 6:** replicate e020 with seed 10 (is 1.603 / 1.443 stable?), and combine true-card training with the best
  structure so far (index conditions, e011 / e017). e035 is already queued; run the command on it too.
- **Not recommended: the correction as a separate input.** Only 1.1 % of the training joins need a factor above 10x, 37-47 %
  of the JOB joins. In a stand-in test, learned models passed on 3-20 % of it (trees) or -4 to 61 % (small networks).

### F. Training is about twice as fast now (2026-12-07)
`main` contains faster data loading and evaluation: 183 s instead of 385 s per epoch, a 40-epoch proxy in about 2.1 h, with
results bitwise identical to e000 (`/mnt/labstore/vweidinger/profile_zs/REPORT.md`, section 0). Old results stay valid.
- **A branch that starts from an older `agent/*` branch (replicates, combinations) must run `git merge main` first**,
  otherwise it trains with the slow code. All `agent/*` branches up to e032 merge without conflicts.
- If a change touches data loading, samplers, collators or `validate.py`, run `src/ldb_models/tests/test_training_speedups.py`.
  Workers now live for the whole run: a change to the dataset between epochs does not reach them.
- The time saved goes into a second seed per experiment (section H), not into longer runs.

### G. Zero-Shot never reshuffles its training data (2026-12-07)
`shuffle_train_data` is False for Zero-Shot and True for SUMO. The 152,000 training plans are mixed once (every batch holds
all 19 databases), then every epoch repeats the same batches in the same order. SUMO also warms up for 5 epochs, so e033
trains 45 epochs: it differs from e000 in these two points as well, say so when comparing them.
Cheap experiment without code changes: the e000 recipe, or the true-card one, with `-shuffle_train_data` in the model type
(`pm-zeroshot-include_pg_opt_workloads-reproducible_message_passing-shuffle_train_data-epochs40`). Whether it helps is
open; expect an effect on the variance and the tails rather than on the median.

## 2026-12-08 - round 7

### H. Results of round 6 and what follows
The `step3-input-gap` failure of e033-e037 was a subplex bug after the data-loading merge. It is fixed, the stage has been
re-run for all five runs (`input_gap.txt` exists). e034-e037 only got a note about the failure, so they are analysed again now.

**Train on true cardinalities, test with estimated ones: it replicates.** Supervisor results of `card_injection`
(`<run>/tmp/step7/card_injection/`, no need to repeat them for e036 and e037):

| run | PostgreSQL's cards: score / JOB score | + most common values: score / JOB score |
|---|---|---|
| e020, seed 9 | 1.603 / 3.93 | 1.443 / 2.72 |
| e036, seed 10 | 1.606 / 3.57 | 1.413 / 2.28 |
| e037, index conditions, seed 9 | 1.569 / 3.78 | 1.434 / 2.76 |
| e000, trained on PostgreSQL's cards | 1.804 / 3.66 | 1.667 / 2.77 |

PostgreSQL 1.616, SUMO reference 1.476 (other data and features), SUMO with the e000 recipe (e033) 1.790. On the extra-statistics
track all three runs are below the SUMO reference. On PostgreSQL's cards the gap to it is still 6-9 %: that is the open target.

**Round 7:**
- **Base for new ideas: true-card training.** Judge every such run by the two `card_injection` scores, never by the true-card score.
- **Target the PostgreSQL-cards track.** JOB and JOB-complex stay at 1.8-2.1 / 7.0-7.4 there. Ideas with evidence: cardinality
  noise or a mix of true and estimated cards during training (robust against estimates, not card-free), log-scaled `n_distinct`
  (D4), reshuffling (G), and combining with the AP/PO gains of e007 (hinted plans) or e021 (operator sum).
- e038 (two more seeds of e000) is queued by the supervisor to measure the noise of the baseline.
- **More runs, not more ideas:** up to 16 runs per round on all free GPUs, but at most 8 experiments, with two seeds each.
  Replicate an old single-seed result only if a new idea builds on it.

## 2026-12-09 - review after round 7 (supervisor)

### I. Tooling fixed and added
- **subplex analysed e040 and e041 on randomly changed inputs.** It reads every workload through the *training* loader, so
  training-only collate options (`train_true_est_card_mix/blend`) were active. Fixed (subplex 4279ccc); their
  subplex output is redone, both are analysed again. Their leaderboard scores and card tracks were right all along.
- **New on every zeroshot run (`step7-cards`, all seeds):** `tmp/step7/card_injection/card_injection_score.csv` (scores with
  PostgreSQL's, repaired and true cardinalities) and `tmp/step7/card_attribution/card_attribution.txt` (per benchmark: seconds
  the model loses with true cardinalities, seconds the cardinalities add, and the join where the estimate breaks). Do not
  run card_injection yourself any more.
- **New per experiment:** `<subplex_root>/<experiment>/seed_compare.txt` compares all seeds with the seeds of the baseline
  (e000 + e038 for PostgreSQL-card runs, e020 + e036 for true-card runs). It answers your request for an aligned all-seed
  report. Step 3 stays on the first seed.

### J. Where the lost seconds come from (subplex step7.card_attribution, e036)
| | seconds |
|---|---|
| optimal, 853 queries | 2,350 |
| lost by the model **with true cardinalities** | **442** (PO 271, AP 72, JOB 54, JOB-complex 33) |
| added by PostgreSQL's estimates | **371** (JOB-complex 289, JOB-light 168, JOB 76; PO -137, i.e. better with estimates) |
| won back by the repaired estimates | 239 |

- **78 % of the card loss starts at one join: `keyword` + `movie_keyword`** (35 queries, 290 s, estimate off by 310x at the median),
  of which the repair wins back 205 s. JOB-light's 168 s come from 2 queries (`movie_companies + movie_info_idx + title`, 68x).
- **The model loss is mostly one decision: Nested Loop vs Hash Join, 238 s.** With true cardinalities the picked
  nested-loop plan is underpredicted by 4.4x (median, -0.64 dex), the hash plan is right (-0.04). Second: Index Scan vs Seq
  Scan, 63 s, the index plan underpredicted by the same 0.65 dex. Both are the cost of index lookups repeated in a loop.
- **The training data hardly shows such plans:** 0.33 index lookups on the inner side of a nested loop per plan, a lookup
  run >= 10,000 times in 8 % of the plans; JOB has 6.1 per plan and 85 %, JOB-complex 6.8 and 79 %. Hinted workloads have more:
  `workload_200k_s1_full_hints_idx` 33 %, `_gt30` 41 %, `_lt30` 23 %, `full_qo_complex` 21 % (1.8 lookups per plan).

### K. Round 8
- **Two levers, measured separately:** the model loss (442 s) is now larger than the card loss (371 s) on the true-card base.
  Most ideas so far targeted the cardinality inputs; the biggest model term is untouched.
- Ideas with evidence: (1) true-card training with the hinted workloads above (more lookup-heavy plans: e007 did this on
  PostgreSQL's cards and gained in AP/PO); (2) a representation in which a lookup costs per loop and the loop count comes
  from the outer child (with true cardinalities the loop count is exact, unlike in e005, which failed on estimated ones);
  (2b) the startup idea of round 5 belongs here: e028 (per-loop startup as an auxiliary output) reached 1.704 on one seed,
  inside the baseline spread of e038 (1.689-1.804), and was never tried on true cardinalities. A node output split into
  startup + per-loop cost x loops, both used for the total that selection sees, tests (2) and the startup idea at once:
  judge it by the Nested-Loop-vs-Hash model loss in `card_attribution.txt` for both seeds, not by the score alone;
  (3) keep the `keyword` join in mind: it is where the estimates break, but the repair already covers most of it.
- Judge by `seed_compare.txt` and the two deployable tracks. A change that lowers the model loss should show it in
  `card_attribution.txt` (model loss column) for both seeds.


### L. What PostgreSQL's estimator knows that the model does not (supervisor, 2026-12-09)
Measured with subplex (`step7.estimator_gap`, `step7.card_attribution`, `step7.filter_check --correlation`; numbers in
subplex `results/training_coverage/README.md`, point 10). Data facts, no training run behind them.
- **Card loss starts at joins, not at filters.** `card_attribution.txt` now has an "origin kind" table: for e000, e020 and
  e036, 89-91 % of the card loss starts at a join whose inputs are estimated within 10x, 5-7 % at a single-table filter
  (2 JOB-complex queries on `company_name.country_code`), the rest at nothing > 10x off. PostgreSQL's single-table
  estimates are right for comparisons and ranges (JOB p90 <= 1.07x); only LIKE, AND and OR go wrong. Histograms,
  literals or filter statistics as model inputs can therefore win at most the 5-7 %. Do not spend a round on them.
- **A lookup into a big table costs 10x more, and training never shows it.** Point lookups (inner index scan, <= 1.5 rows
  per loop): 3 us per loop up to 1 GB of heap, 31-34 us into `movie_info` and `cast_info` (1.2 / 1.9 GB), which JOB and
  JOB-complex do about 1,160 times. PostgreSQL's own training plans (`workload_200k_s1`) contain **no** point lookup into
  a table >= 1 GB; `complex_workload_200k_s1` has 142 (23 us), `workload_200k_s1_full_hints_idx` 78 (17 us). It is not disk
  (32 GB shared_buffers, all hits) and not the B-tree height. The model sees total rows, not the loop count, so even with
  such data it cannot tell 1 lookup of 1,000 rows from 1,000 lookups of 1 row. This sharpens K (2): the per-loop
  representation and training data with big-table lookups need each other. e034/e035 added complex data without the
  loop count and gained nothing, and no run has tried both together.
- **Correlation is in the input and nearly ignored.** Measured, an index scan returning > 50 % of a table takes 2.4x a seq
  scan at |correlation| < 0.2 and 1.3x at > 0.8. Setting every column's correlation to 0 or 1 moves e036's access-path
  predictions by 0.1-0.8 % and JOB's by 2.5-12 %, with pick changes that go opposite ways for e020 and e036.
  Correction (2026-12-10): PostgreSQL's own plans do contain expensive index scans (18,847 with > 10 % selectivity on an
  uncorrelated column), but one plan per query, never next to the seq scan of the same query.
  `scan_only_s1_access_path_hints_stratified` has 22,093 with that alternative (e002 used it, on estimated cardinalities).
  The PostgreSQL-card baseline loses 141-148 s per access-path benchmark on uncorrelated columns in two of three seeds
  and 11-15 s in the third. The true-card models lose 5-21 s there, so on the true-card base this is a small lever.
- **Not worth an input:** the index type (all indexes of all 20 databases are B-trees) and the index height.

### M. Suggestions for rounds 8 and 9 (supervisor, 2026-12-10; ranked, evidence in K and L)
Base for everything: the true-card recipe of e020/e036 (train on true cardinalities, judged on the two deployable
tracks), 2 seeds, `seed_compare.txt` and the "model loss" and "origin kind" tables of `card_attribution.txt`.
1. **Loop-aware lookups (main target, model loss 238 s Nested Loop vs Hash).** Every parsed plan already has `est_loops`
   (= the outer side's planned rows) and `act_loops`; ldb_models has `PostgresEstWithNumLoops` (est) and SUMO's
   `PostgresEstLoopsIdxCond` to copy from. Give the inner side the loop count on a log scale and the rows per loop
   (true track: `act_loops`, `act_card / act_loops`). Train with `include_complex_workloads` and
   `include_hint_idx_workloads` on top of the PostgreSQL plans: the only point lookups into tables >= 1 GB (435) are
   there, none in `workload_200k_s1`. Consider weighting plans with such lookups up. e005 failed with raw, linearly
   scaled `est_loops` on estimated cardinalities and PostgreSQL's plans only, which is a different test.
   The card test now carries the loop counts of each tier (`act_loops` is never the measured one outside the true tier),
   so a loop-aware model's PostgreSQL-card score is honest.
   Success = lower Nested-Loop-vs-Hash model loss in both seeds and an unchanged or better PostgreSQL-card score.
2. **Startup + per-loop cost as the node output (K 2b) on the same base,** if 1 runs: the same lever, as a structural
   change instead of a feature.
3. **Alternative access paths on true cardinalities (smaller lever):** `include_scan_only_hint_workloads_stratified`
   on the e020 recipe. Check with `step7.filter_check --counterfactual --correlation` whether the model now reacts to
   correlation (e036: 0.1-0.8 % on access paths). Run it only next to 1, not instead of it.
4. **Do not spend runs on** histograms, filter literals, index type or index height as inputs (L), or on more
   architecture changes of the message passing without one of the above: child attention (e026) and the operator sum
   (e043) did not hold up on a second seed.

### N. Round 7 closed (supervisor, 2026-12-10)
e040 and e041 are analysed again on correct inputs. None of e039-e043 beat the true-card base in both seeds (e037 1.268
stays best on the true track). Rounds 8 and 9 follow M; review after round 9.

### O. Corrections to L and M (supervisor, 2026-12-11)
- **Why lookups into `cast_info` and `movie_info` are dear:** not the table size, as L says. The raw plans' "Rows Removed by
  Filter" show that they *fetch* 39 and 56 rows per lookup (median) and the filter drops nearly all of them. By rows
  fetched per lookup: <= 1.5 3 us, 5-20 6-16 us, 20-100 10-36 us, > 100 29-85 us, in small tables too. At equal rows fetched
  these two tables are still 2-4x dearer, so size is the smaller part. The parser drops the field; `act_card` is after the filter.
  What the model still lacks next to the loop count is therefore the rows *fetched* per lookup. Plan-time stand-in: rows of
  the inner table / distinct values of the index column (no execution-time field may become an input).
- **Data alone:** L and M said the extra data is useless without the loop count. e045 shows otherwise on the true track (model
  loss 188-234 s), but it makes the PostgreSQL-card track worse (1.70-1.71).
- **Filters:** the 5-7 % of the card loss at single tables is a comparison of two columns (`name_pcode_nf = name_pcode_sf`),
  not `country_code`. `card_attribution.txt` now lists it as "column comparison".
- **e044's PostgreSQL-card score is verified:** on all 949k nodes of the three JOB benchmarks the test input holds only
  PostgreSQL's cardinalities and loop counts.
