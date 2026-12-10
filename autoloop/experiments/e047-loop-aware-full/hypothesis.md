# e047-loop-aware-full

## Step 1 - where selection fails (subplex step 1)

E044 is the first two-seed candidate to beat SUMO on both deployable tracks: PostgreSQL-card scores
are 1.301/1.347 and repaired-card scores 1.220/1.315. Its true-card `(Index) Nested Loop vs Hash`
loss is 13.39/7.37 s, down from 92.12/238.24 s in aligned e020/e036 controls, and total model loss
is 217.5/173.2 s rather than 312.1/442.0 s (`seed_compare.txt`, `card_attribution.txt`).

## Step 2 - what the model does there (subplex step 2 = step4 code)

The e020/e036 JOB-complex Index-Scan slopes 0.049/0.026 rise to 0.245/0.177 in e044, removing the
flat repeated-lookup response. The remaining PO-index curve is flat near 170 ms only through 83 ms,
while the costly JOB-complex lookup slice now separates long scans (`curve.csv`, `curve.txt`).

## Step 3 - why: which input or training cause (subplex step 3)

The round-8 factorial identifies an interaction. Lookup data alone lowers model loss but makes the
PostgreSQL-card score 1.714/1.700; loop inputs alone repair JOB but create 261/394 s of Index-vs-Seq
loss. Together they give the e044 results above. Exact-input model/oracle q50 improves 3.194/1.088
to 2.450/1.087. A longer run tests whether validation training retains this explained interaction.

## Change

Promote the exact e044 code and data recipe from 40 to 100 epochs on both seeds. No architecture,
input, data, optimizer, or checkpoint-selection rule changes; branch `agent/e047-loop-aware-full`
contains the same default-off `PostgresTrueCardDetailLogLoops` implementation.

## Predicted framework change

| step | quantity (file) | e044 s9 / s10 | predicted | refuted if |
|---|---|---:|---:|---:|
| 1 | true-card (I)NL-vs-Hash lost s (`summary.json`) | 13.39 / 7.37 | <25 both | >45 either |
| 1 | total model loss (`card_attribution.txt`) | 217.5 / 173.2 s | <260 both | >320 either |
| 2 | JOB-cx Index-Scan slope (`curve.csv`) | .245 / .177 | >.10 both | <=.05 either |
| 3 | exact-input model/oracle q50 (`input_gap.txt`, s9) | 2.450 / 1.087 | model <2.8, oracle <=1.15 | model >=3.2 |
| - | PostgreSQL / repaired score; q50 | 1.301/1.347; 1.220/1.315 | <=1.40 / <=1.40 both; q50 <=1.751 | PG mean >1.50 or guard fails |

## Smoke test

The focused feature tests pass (2 tests). A CPU smoke completed one training epoch plus validation
and 1,984 non-IMDB hint-index predictions before the deliberately bounded smoke was stopped.
