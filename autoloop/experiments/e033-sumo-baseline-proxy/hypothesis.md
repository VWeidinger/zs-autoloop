# e033-sumo-baseline-proxy (human-written comparison run)

## Step 1
Where selection fails is known from e000 and the reference rows on the leaderboard: JOB and JOB-complex
(loop-vs-Hash decisive nodes, > 10x cardinality errors in 75-90 % of the picks) and AP Index-vs-Seq. The SUMO
reference (PPV50-JIT, hint-idx data) scores 1.476 / JOB score 3.02, better than every Zero-Shot run so far.

## Step 2
SUMO predicts every operator and sums them, with subplan supervision, so its step 2 curves should show less
of the Zero-Shot floor and flat Index-Scan band. Compare tmp/step4 curves with e000 on the same subsets.

## Step 3
The difference between SUMO and Zero-Shot is architecture and supervision (per-operator outputs, subplan
loss, loop-aware featurisation), not input data: both see PostgreSQL estimates and the same training files.

## Change
None to the code: SUMO baseline config (pm-zs_sumo, SUMOBaselineModelConfig: subplan_weight 5,
PostgresEstWithNumLoops) with the e000 recipe: workload_200k_s1 of the 19 training databases, parsed_plans3,
40 epochs, seed 9, reproducible message passing.

## Predicted framework change
If SUMO's advantage is architectural, this run lands near the SUMO reference (score about 1.5, JOB score about
3.0) and beats e000 (1.804) on JOB and AP. If it lands near e000, the reference's advantage came from its
training data (hint-idx workloads) or JIT features, not from SUMO itself. subplex coverage for SUMO is best
effort: if annotation fails, the run is analysed from its score only.
