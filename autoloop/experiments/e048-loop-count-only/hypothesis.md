# e048-loop-count-only

## Step 1 - where selection fails (subplex step 1)

E044 lowers aligned true-card `(Index) Nested Loop vs Hash` loss from 92.12/238.24 to 13.39/7.37 s
and total model loss from 312.1/442.0 to 217.5/173.2 s. The two new fields were changed together,
so the framework cannot yet assign this gain to loop multiplicity or rows per loop.

## Step 2 - what the model does there (subplex step 2 = step4 code)

JOB-complex Index-Scan slope rises from 0.049/0.026 in e020/e036 to 0.245/0.177 in e044. This is
the registered behavioral change to retain: repeated lookups no longer collapse into a flat band.

## Step 3 - why: which input or training cause (subplex step 3)

Default input folds `act_loops * rows_per_loop` into total card. E044 adds both log loop count and log
rows per loop, but subplex cannot map either field and still reports Actual Loops as a 2.247x separator.
Because the node already receives total true card, explicit loop count is sufficient to recover rows per
loop and is the direct representation of repeated work. This ablation tests that causal claim.

## Change

Branch `agent/e048-loop-count-only` adds default-off `PostgresTrueCardDetailLogLoopCount`, retaining
only `log10(act_loops)` beside the original total-card features. Data and all other settings exactly
match e044, including the 435 labelled large-table lookup examples.

## Predicted framework change

| step | quantity (file) | controls / e044 | predicted | refuted if |
|---|---|---:|---:|---:|
| 1 | true-card (I)NL-vs-Hash lost s (`summary.json`) | 92.12/238.24 -> 13.39/7.37 | <30 both | >60 either |
| 1 | total model loss (`card_attribution.txt`) | 217.5 / 173.2 s e044 | <280 both | >330 either |
| 2 | JOB-cx Index-Scan slope (`curve.csv`) | .245 / .177 e044 | >.10 both | <=.05 either |
| 3 | exact-input model/oracle q50 (`input_gap.txt`, s9) | 3.194/1.088 control; 2.450/1.087 e044 | model <2.8 | model >=3.2 |
| - | PostgreSQL / repaired score; q50 | e044 1.301/1.347; 1.220/1.315 | <=1.50 / <=1.50 both; q50 <=1.751 | PG mean >1.60 or guard fails |

## Smoke test

The opt-in featurization tests pass (2 tests). A CPU smoke completed one epoch, validation, and 1,984
non-IMDB hint-index predictions before stopping at the time bound.
