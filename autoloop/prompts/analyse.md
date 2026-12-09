PHASE: ANALYSE experiment {{experiment}} (round {{round}})

Read AGENTS.md, autoloop/experiments/{{experiment}}/hypothesis.md, spec.yaml and result.json.

Runs:
{{status}}

Budget left for you (LLM cost): {{budget_left}}

The harness has already run all three subplex steps on every run of this experiment. The output is
in {{subplex_root}}/<run_id>/, described in brief section 9:
- step 1: report/summary.json, decisive_<b>.csv, flips_<b>.csv, compare_*.csv
- step 2: tmp/step4/<run_id>/subplex_<benchmark>/ and the complex-workload curve
- step 3, inputs the model uses: tmp/step6/counterfactual/<run_id>/<dataset>/ (elasticities)
- step 3, inputs the model never sees: tmp/step4/<run_id>/subplex_complex_workload_200k_s1/feature_gap.txt
  (raw EXPLAIN ANALYZE keys the parser drops: hash spills, sort to disk, peak memory, startup, JIT, ...;
  verdicts "missing input" / "derivable" (a modelling gap) / "regime marker" / "no effect"), plus shape.txt
  and watchlist.txt
- step 3, against the model's real input: tmp/step5/<run_id>/subplex_complex_workload_200k_s1/input_gap.txt
  (input limit vs model limit per input resolution; keys that vary among identical inputs; response to the
  statistics the model receives)
- step 3, filter predicates: tmp/step7/filter_check/filter_check.txt (what a LIKE, IN or comparison costs per row,
  measured against the model; error by filter operator and column type on the same tables)
- cardinalities (zeroshot runs): tmp/step7/card_injection/card_injection_score.csv (score with PostgreSQL's, with repaired
  and, for runs trained on PostgreSQL's, with true cardinalities: already computed, do not run card_injection again) and
  tmp/step7/card_attribution/card_attribution.txt (per benchmark: seconds the model loses with true cardinalities vs
  seconds the cardinalities add; the join where the estimate breaks)
- seeds: {{subplex_root}}/{{experiment}}/seed_compare.txt compares all seeds of this experiment with the seeds of its
  baseline (benchmark verdicts, robust query gains and losses, decisive pairs, cardinality tracks). Base every
  "it improved" on it: a result that does not hold for every seed is not one. Step 3 (counterfactual, gaps) exists for the
  first seed only; it explains the mechanism, the seed comparison says whether the effect is real.
- stages_status.json says which of these step 3 stages ran or failed (a failure in the run's own model code
  is a finding: report it)
The reference models are in {{subplex_root}}/_reference/. The parent run, if any, is in its own folder.

Do this:
1. For every quantity in the hypothesis's "Predicted framework change" table, read the value after the
   change and compare it with the value before (reference or parent) and with the prediction. If you
   need more, run further subplex analyses yourself, CPU only, on this run's outputs (commands in brief
   section 9). Keep `SUBPLEX_TMP_DIR` under this run's folder.
2. Check the per-benchmark ratios against the reference and the IMDB 200k q-error guard.
3. If the run was killed, use the gate verdicts in runs/<run>/state.json and train.log to decide
   whether the idea or the gate was wrong. Its subplex output exists if a checkpoint was written.
4. Write autoloop/experiments/{{experiment}}/analysis.md from the template, with all sections: Verdict,
   Step 1, Step 2, Step 3, Explanation, Framework value. Framework value covers what only subplex showed,
   and where it fell short. If something was missing, add a proposal to autoloop/SUBPLEX_FEEDBACK.md.
   - The explanation must say whether the change acted through the cause you named in step 3. A score
     gain without the predicted framework change is "inconclusive", not "confirmed".
   - The leaderboard marks an experiment without a complete analysis.md as not explained.
5. Append ≤ 8 lines to autoloop/NOTEBOOK.md: the framework finding, what moved, and what that means
   for the next round. Commit on main.

Do not start new experiments in this phase.
