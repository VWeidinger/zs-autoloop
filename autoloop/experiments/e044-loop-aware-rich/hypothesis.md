# e044-loop-aware-rich

## Step 1 - where selection fails (subplex step 1)

With true cardinalities, e036 loses 238.24 s across the seven benchmarks when a selected
`(Index) Nested Loop` is ranked below a faster `Hash Join`; e020 loses 92.12 s on the same pairs.
The e036 selected side is 4.4x low (-0.64 dex) while Hash is nearly calibrated (-0.04 dex).
This is the largest part of the 442.0 s model loss in `tmp/step7/card_attribution/card_attribution.txt`.

## Step 2 - what the model does there (subplex step 2 = step4 code)

E020/e036 JOB-complex Index Scans remain nearly flat with slopes 0.049/0.026. E036 predicts only
93--893 ms across this slice, is 6.0x low on the long band, and puts 14.0% of the scans at one mass
(`tmp/step4/.../subplex_job_complex_w_optimal_w_idxs/curve.csv`). The model therefore fails to
separate a few returned rows from the cost of repeating their lookup many times.

## Step 3 - why: which input or training cause (subplex step 3)

`results/training_coverage/README.md` point 10 finds that a point lookup costs 3 us per loop below
1 GB but 31--34 us into IMDB's 1.2/1.9 GB tables. Default training has no >=1 GB lookup; complex and
hint-index workloads add 313+122=435. The model receives total loop-folded rows, not rows per loop.
E036 `input_gap.txt` independently leaves Actual Loops as a 2.112x separator and has exact-input
model/oracle q50 2.234/1.088. E005's raw linear estimated-loop input used neither true cards nor this support.

## Change

Branch `agent/e044-loop-aware-rich` adds opt-in `PostgresTrueCardDetailLogLoops`. It retains total
true card and adds `log10(num_loops)` plus `log10(1 + total_card / num_loops)` at every node. It trains
on PostgreSQL roots plus complex and hint-index roots, the only selected mix with 435 labelled large-table
lookups. Card injection supplies the corresponding plan-time loop count at each deployable tier.

## Predicted framework change

| step | quantity (file) | now, seed 9 / 10 | predicted | refuted if |
|---|---|---:|---:|---:|
| 1 | true-card (I)NL-vs-Hash lost s (`summary.json`) | 92.12 / 238.24 | <74 / <190 | either exceeds its aligned baseline |
| 1 | total model loss (`card_attribution.txt`) | 312.1 / 442.0 s | >=15% lower both | either higher |
| 2 | JOB-cx Index-Scan slope (`curve.csv`) | 0.049 / 0.026 | >0.10 both | <=0.03 either |
| 3 | exact-input model/oracle q50 (`input_gap.txt`, seed 9) | 3.194 / 1.088 | model <2.7, oracle <=1.15 | model >=3.2 |
| 3 | Actual-Loops runtime separator (`input_gap.txt`) | 2.112x | <1.7x | >=2.1x |
| - | PostgreSQL/repaired-card score; IMDB q50 | 1.603--1.606 / 1.413--1.443 | <=1.61 / <=1.45 both; q50 <=1.751 | PG mean >1.68 or guard fails |

## Smoke test

The focused loop decomposition and loader-regression tests pass (11 tests). CPU quick training on a
non-IMDB hint-index workload with the rich-data flags and loop-aware featurization completed three epochs,
validation, and 1,984 non-IMDB complex predictions. A separate one-epoch CPU run completed 43,328 predictions.
