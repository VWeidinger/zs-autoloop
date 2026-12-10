# e049-rows-per-loop-only

## Step 1 - where selection fails (subplex step 1)

E044 reduces true-card `(Index) Nested Loop vs Hash` loss from 92.12/238.24 to 13.39/7.37 s and
total model loss from 312.1/442.0 to 217.5/173.2 s. Since both loop fields entered together, this
experiment is the complementary field ablation required to explain that gain.

## Step 2 - what the model does there (subplex step 2 = step4 code)

E044 changes JOB-complex Index Scans from slopes 0.049/0.026 to 0.245/0.177. The rows-per-loop
coordinate directly separates one lookup returning many rows from many point lookups, so it may retain
the improved curve even without receiving loop count explicitly.

## Step 3 - why: which input or training cause (subplex step 3)

The model already receives total true card. Adding `log10(1 + total_card / loops)` makes per-lookup
work visible and makes loop count algebraically recoverable, but only through a harder nonlinear relation.
If this run loses e044's gain while e048 retains it, direct multiplicity—not duplicated decomposition—is
the cause. `input_gap.txt` currently cannot make this distinction and reports a 2.247x Actual-Loops effect.

## Change

Branch `agent/e049-rows-per-loop-only` adds default-off
`PostgresTrueCardDetailLogRowsPerLoop`, retaining only log rows per loop beside the original total-card
features. The rich e044 training mix and all other settings are unchanged.

## Predicted framework change

| step | quantity (file) | controls / e044 | predicted | refuted if |
|---|---|---:|---:|---:|
| 1 | true-card (I)NL-vs-Hash lost s (`summary.json`) | 92.12/238.24 -> 13.39/7.37 | 15--70 each; worse than e048 | <30 both while e048 is worse |
| 1 | total model loss (`card_attribution.txt`) | 217.5 / 173.2 s e044 | <330 both | >400 either |
| 2 | JOB-cx Index-Scan slope (`curve.csv`) | .245 / .177 e044 | >.05 both | <=.03 either |
| 3 | exact-input model/oracle q50 (`input_gap.txt`, s9) | 3.194/1.088 control; 2.450/1.087 e044 | model <3.1 | model >=3.3 |
| - | PostgreSQL / repaired score; q50 | e044 1.301/1.347; 1.220/1.315 | PG mean <=1.60; q50 <=1.751 | PG mean >1.68 or guard fails |

## Smoke test

The opt-in featurization tests pass (2 tests). The CPU smoke completed three epochs, validation, and
1,984 non-IMDB hint-index predictions.
