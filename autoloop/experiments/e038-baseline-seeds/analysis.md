# e038-baseline-seeds: analysis

## Verdict

**Inconclusive as a stable baseline:** seed 10 scores 1.792 inside the predicted 1.70--1.90 band, but seed 11 scores 1.689 just below it; the three-recipe score range is 6.8%, while Subplex shows much larger and opposing benchmark-tail, curve and elasticity changes. The e038 two-seed mean is 4 better / 2 same / 1 worse than the fixed Zero-Shot reference, but the two seeds individually are 2 better / 3 same / 2 worse and 3 better / 2 same / 2 worse.

## Step 1 - where selection changed

The exact registered score prediction is only approximately supported:

| quantity | e000 seed 9 (before) | e038 seed 10 | e038 seed 11 | prediction / result |
|---|---:|---:|---:|---|
| score | 1.804 | 1.792 | **1.689** | 1.70--1.90: s10 pass, s11 misses by 0.011 |
| JOB score | 3.655 | 3.576 | 4.203 | no numeric bound; 17.5% span |
| IMDB 200k q50 | 1.303 | 1.233 | 1.242 | all below the 1.751 guard |

The mean score is 1.741, 3.5% below e000, but averaging conceals opposite benchmark tails:

| benchmark | fixed reference | e000 s9 | e038 s10 | e038 s11 | e038 mean verdict vs reference |
|---|---:|---:|---:|---:|---|
| JOB-light | 1.077 | 1.160 | 1.016 | 1.206 | 1.111, worse |
| JOB | 2.353 | 2.065 | 2.318 | 2.279 | 2.298, better |
| JOB-complex | 6.928 | 6.469 | 5.516 | 7.753 | 6.635, better |
| AP | 1.507 | 1.728 | 1.703 | 1.069 | 1.386, better |
| AP-aggregate | 1.473 | 1.642 | 1.667 | 1.084 | 1.375, better |
| PO | 1.186 | 1.158 | 1.170 | 1.181 | 1.175, same |
| PO-index | 1.367 | 1.222 | 1.378 | 1.343 | 1.360, same |

Across the identical recipe's three seeds, AP spans 61.6%, AP-aggregate 53.8%, JOB-complex 40.5%, JOB-light 18.7%, JOB 12.2%, PO-index 12.7%, and PO only 1.9%. Both e038 seeds are worse than PostgreSQL's 1.616 score and SUMO's 1.476.

Step 1 locates this variation in a few decisive tails rather than a uniform accuracy shift. AP wrong picks and Index-Scan-vs-Seq-Scan lost seconds are 131 / 206.39 s for e000, 138 / 199.36 s for seed 10, and only 61 / 18.19 s for seed 11. Conversely, JOB-complex wrong picks are 21 / 21 / 24, while loop-vs-Hash loss is 182.19 / 128.57 / 254.83 s. Seed 10 improves JOB-complex despite its selected-side median error remaining -1.217 dex; seed 11's selected-side error is -1.246 dex and one Nested-Loop-vs-Hash tail alone loses 187.52 s. JOB-light supplies another seed-11 tail: one Nested-Loop-vs-Nested-Loop class loses 167.54 s.

Wrong-pick counts are therefore insufficient by themselves. JOB has 90 / 74 / 83 wrong picks, yet its ratios are 2.065 / 2.318 / 2.279; seed 10 makes fewer but costlier mistakes. PO-index similarly changes from 51 wrong and 9.69 s Merge-vs-Hash loss to 63 / 57.35 s and 58 / 43.06 s.

## Step 2 - how the model's behaviour changed

Some curve features repeat. On JOB-complex, Index Scans remain flat across 0.024--34,368 ms in all three seeds. The fitted mass is 36% near 129 ms for e000, 34% near 141 ms for seed 10, and 25% near 148 ms for seed 11. Thus seed changes the level and tail margins but does not solve lookup-scan blindness.

The severity is not stable. JOB-complex Index-Scan curve L1 is 0.106 / 0.129 / 0.565 dex, and the long-runtime underprediction is 4.8x / 12.0x / 7.1x. The all-operator curve L1 is 0.258 / 0.261 / 0.450 dex. Seed 10 obtains the best JOB-complex ratio while having the worst 12.0x long-scan bias, showing that its gain comes from favorable rank margins in a few queries rather than better global calibration.

AP behaves in the opposite direction. E000 is slope 0.95 until 3,801 ms and then flattens; seed 10 is irregular (0.50, 1.34, then 0.17) and retains 199.36 s of Index-vs-Seq loss. Seed 11 has one slope of 0.97, L1 0.104 dex, and only 18.19 s loss. This is a real behavioral change from seed alone, not a new model mechanism.

The broad complex-workload floor does repeat around 135--148 ms, but its curve L1 is 0.219 / 0.215 / 0.276 dex. PO-index is the most stable curve: all-operator L1 is 0.177 / 0.178 / 0.176 dex, even though its decisive Merge-vs-Hash seconds vary substantially.

## Step 3 - whether the cause moved

No cause or model change was tested, so a score difference cannot confirm a causal idea. For the two seeds with Step 3 evidence (e000 seed 9 and e038 seed 10), some diagnosed responses are stable:

| causal quantity | e000 s9 | e038 s10 | truth | interpretation |
|---|---:|---:|---:|---|
| lookup Index-Scan est-card elasticity | 0.054 | 0.046 | 0.432 | stable blindness |
| lookup Index-Only-Scan est-card elasticity | 0.021 | 0.009 | 0.390 | stable blindness |
| Seq-Scan table-size elasticity | 0.381 | 0.301 | 0.587 | same direction, under-reacting |
| lookup Index-Scan table-size elasticity | 0.545 | **-0.492** | 0.160 | sign reversal |
| Index-Scan output n_distinct elasticity | 0.003 | **-0.454** | -0.044 | seed-10 over-reaction |
| propagated leaf-card elasticity, Hash Join | 0.262 | 0.324 | 0.160 | positive over-reaction |

The unchanged-input controls agree that this is learned-response variation. Exact-input model q50 moves 2.256 to 2.129 while the leave-one-out oracle remains 1.100; q90 moves 3,624.5 to 3,182.4 while the oracle remains 10.19. JIT remains the leading raw-plan regime marker: `jit_present` runtime-at-risk is 0.1550 to 0.1527, with `jit_total_ms` 0.1013 to 0.1002. No added information explains the different picks.

Seed 11 has Step 1 and Step 2 outputs but no `stages_status.json`, counterfactual directory, `feature_gap.txt`, or `input_gap.txt`. The proxy policy normally runs Step 3 only on the first seed, but that prevents this seed-control experiment from answering its registered question about elasticity stability across both new seeds. This missing comparison is recorded in `autoloop/SUBPLEX_FEEDBACK.md`.

The IMDB guard is not the source of the variation: seed-10/11 q50 values are 1.233/1.242, both below the 1.251 fixed reference and far below the 1.751 limit, while their AP and JOB-complex decisions move in opposite directions.

## Explanation

The experiment establishes a baseline score noise floor of about 7% for this recipe: e000 seed 9 and e038 seeds 10/11 range from 1.689 to 1.804. More importantly, a single scalar noise allowance is inadequate per benchmark. AP and JOB-complex vary by 62% and 41%, and their tails cancel in the geometric mean. Claims below roughly 7% in score are not distinguishable from baseline seed noise; larger claims still require the named decisive loss and causal response to replicate across seeds.

Subplex also distinguishes stable failure structure from unstable severity. All seeds retain flat JOB-complex lookup scans and ignored lookup cardinality. What changes is which other proxy the model uses, how strongly it uses it, and which rare rank margin becomes decisive: seed 10 reverses lookup table-size response, seed 11 learns a much better AP curve, and JOB/JOB-complex tails move independently. Stable median q-error does not stabilize plan selection.

Because the only intervention is the random seed, this run cannot identify whether initialization, the fixed training-batch order, or validation-q50 checkpoint selection produces the variation. It does show that single-seed score improvements and even mean benchmark wins must not be interpreted as mechanism evidence.

## Framework value

The mean score alone suggests a modest baseline improvement and the mean benchmark row reports four wins. Subplex shows that this is cancellation: seed 10 is strong on JOB-complex and weak on AP, seed 11 is strong on AP and weak on JOB-complex/JOB-light. Decisive-node seconds expose the rare tails, curves show that lookup blindness persists beneath the changing ratios, and counterfactuals separate stable card blindness from seed-sensitive sign reversals. Those are the quantities future two-seed experiments must reproduce.

The framework falls short on multi-seed analysis. It neither emits a direct aligned seed-comparison report nor runs Step 3 on seed 11, so it cannot give the registered between-seed elasticity distribution. A proposal in `autoloop/SUBPLEX_FEEDBACK.md` requests all-seed causal artifacts for seed-control experiments plus an aligned summary of scores, direct plan flips, decisive losses, curve quantities and elasticities.
