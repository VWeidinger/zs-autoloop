# e035-complex-data-true-card: analysis

## Verdict

**Refuted:** adding complex roots moved the named filter-coverage mechanism and improved average calibration, but every registered selection quantity worsened versus e020 beyond or at the seed-noise boundary (score 1.249 -> 1.364, JOB 1.329 -> 1.420, JOB-complex 1.869 -> 1.973); against the fixed Zero-Shot reference the diagnostic true-card run is 5 better / 2 worse.

| registered quantity | before: e020 | after: e035 | prediction | result |
|---|---:|---:|---|---|
| seven-benchmark score | 1.249 | **1.364** | improve by more than seed noise | +9.2% worse: fail |
| JOB ratio | 1.329 | **1.420** | improve by more than seed noise | +6.9% worse: fail |
| JOB-complex ratio | 1.869 | **1.973** | improve by more than seed noise | +5.6% worse: fail |

All recorded subplex stages succeeded after the input-gap rerun. This experiment tests true cards at evaluation and is an oracle diagnostic, not a deployable comparison with PostgreSQL or SUMO.

## Step 1 - where selection changed

JOB wrong picks rose 46 -> 60. The two selected-loop-vs-Hash pairs rose from 20.49 s lost in e020 (12.01 s Index Nested Loop vs Hash Join plus 8.48 s Nested Loop vs Hash Join) to **33.41 s** (25.53 + 7.88 s). Selected-plan-only underestimation grew from 7 to 30 diagnoses, and median selected-plan error moved from -0.053 to -0.153 dex. Between the two checkpoints, 43 JOB statements changed choice: 14 improved and 29 worsened, adding 14.29 selected seconds.

JOB-complex stayed at six wrong picks, but loop-vs-Hash loss rose **21.51 -> 38.11 s** and median selected-plan error worsened -0.535 -> -0.863 dex. Five choices changed: two improved and three worsened, adding 5.86 s. The decisive-node PostgreSQL-card-error shares remain high at 60.0%/83.3% for JOB/JOB-complex (e020 65.2%/83.3%); these describe the unused PG estimates, not the true cards supplied to either model.

The largest side effect is JOB-light. Only 27 statements changed, split 13 better / 14 worse, but they added **572.14 s** because 578.84 s of regressions overwhelmed 6.70 s of gains. AP saved 11.01 s, while AP-aggregate and PO added 18.02/11.72 s and PO-index saved 2.07 s.

| benchmark | e020 | e035 | parent delta | versus fixed reference |
|---|---:|---:|---:|---|
| JOB-light | 1.021 | 1.612 | +57.9% | worse |
| JOB | 1.329 | 1.420 | +6.9% | better |
| JOB-complex | 1.869 | 1.973 | +5.6% | better |
| AP | 1.101 | 1.062 | -3.5% | better |
| AP-aggregate | 1.062 | 1.117 | +5.1% | better |
| PO | 1.206 | 1.244 | +3.1% | worse |
| PO-index | 1.329 | 1.321 | -0.6% | better |

IMDB 200k median Q-error is **1.117**, versus 1.132 for e020 and the 1.751 guard, so the guard passes. The small Q-error gain does not translate into better ranking.

On the deployable cardinality tracks, e035 scores **1.632 / JOB score 4.120** with PostgreSQL cards, versus e020's 1.603 / 3.93; JOB/JOB-complex are 2.343/7.245. With MCV correction it scores **1.439 / 2.656**, versus e020's 1.443 / 2.72; JOB/JOB-complex are 1.601/4.406. The PG track is 1.0% worse than PostgreSQL's 1.616 and 10.6% worse than SUMO's 1.476; the separate extra-statistics track is 2.5% better than SUMO. Incrementally, both aggregate changes are below noise and mixed: complex roots worsen the PG-card track, while on MCV cards JOB worsens and JOB-complex improves.

## Step 2 - how the model's behaviour changed

On the benchmark subplans, average curve error improves but the scan response needed for ranking becomes flatter. JOB all-operator L1 improves 0.2523 -> 0.2109 dex, yet its post-break slope falls 0.819 -> 0.613. More importantly, JOB Index Scans change from a breakpoint at 160 ms followed by slope **0.740** to a single nearly flat slope of **0.110**; the dominant mass grows 12.2% -> 21.8% and moves from 389 to 676 ms. This matches the rise in loop-vs-Hash losses and underestimation diagnoses.

JOB-complex all-operator L1 similarly improves 0.2432 -> 0.2059 dex and its post-break slope rises 0.719 -> 0.766. But Index Scans lose e020's post-57-ms slope of **0.247** and become flat at slope **0.087**; their dominant mass rises 9.5% -> 21.6% at 676 ms, and their maximum prediction contracts 4,725 -> 3,399 ms. The average curve therefore hides the operator slice that decides the costly ranks.

The IMDB complex subplans are closer to e035's training distribution, as preregistered. Their L1 changes only 0.2035 -> 0.1967 dex, while the all-operator post-break slope falls 0.840 -> 0.753, used dynamic range falls 35% -> 33%, and the floor rises **50.1 -> 136.5 ms**, covering 30.9% -> 41.8% of nodes. Thus broader roots modestly improve central calibration while increasing range compression and the low-runtime floor.

## Step 3 - whether the cause moved

The training-support cause moved exactly as designed: `workload_200k_s1` contains no LIKE, IN or IS NULL predicates, while `complex_workload_200k_s1` has LIKE in 24% and IN in 29% of queries; its >10x join-cardinality-error rate is 16% versus 17% before. The filter check shows that e035 learned those operators, but not uniformly correctly:

| filter response, ns/row | measured | e020 | e035 |
|---|---:|---:|---:|
| LIKE | 30.4 | 5.5 | **17.9** |
| NOT LIKE | 38.3 | 11.6 | **33.4** |
| IN | 6.47 | 6.99 | **19.4** |

Matched error improves for LIKE (q50 1.36 -> 1.32) and IN (1.54 -> 1.30), although LIKE-bearing subplans remain worse than matched subplans without LIKE (1.32 versus 1.20), and IN cost overshoots truth by 3.0x. At exact decoded-input resolution, model q50 improves **3.194 -> 2.896** while the leave-one-out oracle remains 1.088. This isolates a 9.3% improvement in learned input use, not new information.

The missing-input controls are unchanged, as expected for a data-only change: `jit_present` runtime-at-risk is 0.1501 -> 0.1495 and derivable hash-spill/batch risk is 0.0828 -> 0.0846. The model still has 601/1,713 feature-identical groups with >=3x runtime spread.

The change therefore acted through the named training-coverage cause at the prediction level, but that cause was not a selection bottleneck. LIKE/IN predicates are generally shared by every plan of a query; teaching their unit costs improves absolute error without reliably changing within-query order. The decisive scan slopes and rank margins moved in the wrong direction, so the framework change does not confirm the score hypothesis.

## Explanation

Adding complex roots teaches previously unseen predicate costs and reduces average log error on both benchmark and complex-workload subplans. Those are real effects of the intended data change. They are insufficient for plan selection: the added roots also concentrate predictions around a higher floor and flatten the JOB/JOB-complex Index-Scan slices. JOB gains 14 wrong picks, JOB-complex's residual loop tail nearly doubles, and one JOB-light tail dominates the score regression.

This explains why the hypothesis is refuted rather than inconclusive. The predicted score and hard-benchmark ratios move materially in the wrong direction, while subplex shows that the named coverage change did happen but was not causally aligned with the costly rank errors. Do not add complex roots unchanged to the true-card base; target estimated-card robustness or data that changes within-query operator margins rather than shared filter costs.

## Framework value

The score alone shows a 9.2% regression but not the mixed mechanism. Subplex showed that complex data successfully teaches LIKE/NOT-LIKE response and improves exact-input model q50, while simultaneously flattening the decisive Index-Scan curves, raising the floor, and creating a 572-s JOB-light tail. It also showed why better average Q-error and curve L1 do not imply better plans: the operator slice and tails move oppositely.

The framework falls short on the deployable cardinality intervention: `card_injection` reports aggregate benchmark ratios but not plan IDs, flips or decisive nodes, so any PostgreSQL/MCV-card score change cannot be localized to margins. That proposal is already recorded under e036 in `autoloop/SUBPLEX_FEEDBACK.md`; no duplicate entry was added. The standard pipeline also has no direct training-example provenance for the new complex roots, although the filter check supplies the registered coverage test.
