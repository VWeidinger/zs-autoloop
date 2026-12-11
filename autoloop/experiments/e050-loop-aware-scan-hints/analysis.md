# e050-loop-aware-scan-hints: analysis

## Verdict

**Refuted:** paired scan alternatives made the registered correlation response larger but increased total Index-vs-Seq loss from 43.56/52.43 s to 67.29/73.18 s, crossing the `>60 s` refutation line in both seeds; both seeds remain 7 better / 0 worse than the fixed Zero-Shot reference, but the mean score is unchanged from e044.

## Step 1 - where selection changed

The registered Index Scan vs Seq Scan loss across benchmarks rises from **43.56/52.43 s** in e044 to **67.29/73.18 s**. This is opposite the `<35 s` prediction and refutes the access-path treatment in both seeds. Within AP and AP-aggregate alone, the pair loses 34.65/44.08 s before and 60.32/70.25 s after. Cardinality error is not the explanation: the decisive AP and AP-aggregate nodes remain at 0% with a greater-than-10x card error.

The AP/AP-aggregate ratios move from **1.111/1.111 and 1.068/1.168** to **1.091/1.155 and 1.327/1.262**. Seed 9 narrowly misses the AP-aggregate `<=1.15` target; seed 10 crosses the `>1.25` refutation threshold on both benchmarks. AP-aggregate wrong picks and median selected-plan error move from **76/-0.042 and 63/+0.021 dex** to **46/+0.028 and 69/-0.131 dex**: the error-magnitude target passes in both seeds and the `<60` pick target only in seed 9. In seed 10, AP has 119 wrong picks, including 110 where the optimal plan is overestimated, versus 59/57 in e044.

Against the aligned true-card controls, `seed_compare.txt` finds 19 robust AP-aggregate gains worth 9.20 s but 17 robust losses worth 32.00 s. The added data therefore changes real margins, but its robust losses dominate on the targeted aggregate benchmark.

| benchmark | fixed ref | e044 s9 / s10 | e050 s9 / s10 |
|---|---:|---:|---:|
| JOB-light | 1.077 | 1.040 / 1.010 | 1.007 / 1.031 |
| JOB | 2.353 | 1.234 / 1.186 | 1.172 / 1.233 |
| JOB-complex | 6.928 | 1.275 / 1.150 | 1.085 / 1.165 |
| AP | 1.507 | 1.111 / 1.068 | 1.091 / 1.327 |
| AP-aggregate | 1.473 | 1.111 / 1.168 | 1.155 / 1.262 |
| PO | 1.186 | 1.023 / 1.014 | 1.012 / 1.012 |
| PO-index | 1.367 | 1.211 / 1.191 | 1.075 / 1.184 |

The seed scores move from 1.140/1.110 in e044 to **1.084/1.168**, leaving the mean at 1.126 versus 1.125. IMDB 200k q50 is **1.128/1.128**, below the `1.4 x 1.251 = 1.751` guard in both seeds.

## Step 2 - how the model's behaviour changed

The curves split by seed rather than becoming more stable. On AP, e044's global slopes are 0.92/0.88 with residuals 0.118/0.108 dex. E050 seed 9 improves slightly to slope 0.93 and residual 0.095, but seed 10 becomes piecewise: slope **0.29 up to 1,451 ms**, then 1.33, with residual 0.202 dex. That low-runtime compression accompanies the seed-10 AP ratio of 1.327.

AP-aggregate behaves similarly. E044 seed 9 has slope 0.99 and residual 0.143; e050 seed 9 has slope 1.02 up to 4,206 ms and residual 0.116. E044 seed 10 already overpredicts Seq Scans by 2.3x, but e050 worsens this to **3.5x** and introduces a **-0.18 slope inversion below 608 ms**; curve residual rises from 0.156 to 0.268 dex. Thus the paired roots help one seed's global calibration while destabilising the local margins and low-runtime response in the other.

## Step 3 - whether the cause moved

The preregistered correlation intervention was run CPU-only on the first seed. E036 moved access-path predictions by only 0.1--0.8%; in e050, setting all correlations to zero changes the median prediction by **3.75% on AP and 5.81% on AP-aggregate**, above the 2% target, while setting them to one changes it by 0.71%/1.00%. Comparing the two interventions, low correlation raises forced Index-Scan estimates by **6.12% on AP and 5.88% on AP-aggregate**, the correct direction.

The response is not sufficiently access-path-specific. On AP, the corresponding Seq-Scan estimate rises 2.70%, leaving a small differential; on AP-aggregate it rises **5.87%**, essentially identical to the Index alternative. The intervention changes the AP ratio only from 1.091 to 1.086/1.086 and AP-aggregate from 1.155 to 1.162/1.154 for correlation 0/1. The training change therefore made the model react to correlation, but did not robustly turn that response into the required Index-vs-Seq margin. Step 3 moved only partially through the named cause, while Step 1 moved in the wrong direction.

The decoded-input control improves modestly from model/oracle q50 **2.450/1.087 to 2.338/1.087**, confirming that model use rather than input resolution remains limiting. The raw gap scan is otherwise unchanged at the top: JIT remains a regime marker with runtime at risk 0.1470 -> 0.1451. Actual Loops still separates identical inputs by 2.272x versus 2.247x in e044.

The loop-aware behavior is preserved: true-card `(Index) Nested Loop vs Hash Join` loss is **5.15/10.68 s**, below the `<35 s` target. PostgreSQL-card scores are **1.296/1.496** and repaired-card scores **1.223/1.416**, all within the `<=1.50` threshold, though seed 10 is materially worse than e044's 1.347/1.315. All harness Step-3 stages succeeded; causal artifacts exist only for seed 9 by proxy policy.

## Explanation

Paired access-path labels do teach a larger, correctly signed correlation response, so the intervention reaches part of the named training cause. They do not teach a stable relative cost between the two alternatives: the aggregate roots move almost equally under correlation, and seed 10 overprices Seq Scans, compresses the low-runtime curve and selects many more Index plans incorrectly. The outcome is therefore refuted rather than confirmed: a causal quantity moved, but the registered selection loss worsened in both seeds and the score gain does not hold across seeds.

The added scan data does not undo e044's repeated-lookup fix, and seed 9 gains on JOB-complex and PO-index. Those side gains cancel the seed-10 access-path regression in the mean score; they are not evidence for the access-path hypothesis. Keep e044's loop-aware rich recipe without this scan-only workload.

## Framework value

The unchanged 1.126 mean score hides opposite seed outcomes (1.084 versus 1.168). Step 1 identifies the failed target as larger Index-vs-Seq loss, Step 2 exposes the seed-10 slope inversion and Seq-Scan overprediction, and Step 3 shows why a larger correlation response is insufficient: it is nearly common-mode across AP-aggregate alternatives rather than a reliable margin signal.

Subplex's correlation report gives only the absolute median prediction change, not the signed response by forced access path or the change in the paired Index-minus-Seq margin. Those quantities had to be derived from its cached counterfactual predictions. A feedback proposal requests that differential directly; all other evidence required for the verdict was available.
