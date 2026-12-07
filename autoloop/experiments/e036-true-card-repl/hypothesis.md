# e036-true-card-repl

## Step 1 - where selection fails (subplex step 1)

The reference loses 119.19/224.94 s on JOB/JOB-complex loop-vs-Hash pairs, where 75.6/90.5%
of decisive nodes have cardinality error above 10x. E020 seed 9 cuts those losses to 20.49/21.51 s
and wrong picks to 46/6 (`e020-true-card-upper-s9/report/summary.json`). This is a one-seed result.
More importantly, `card_injection` tests the same checkpoint with deployable inputs: PostgreSQL cards
score 1.603 (JOB/JOB-cx 2.12/7.26), while MCV-corrected cards score 1.443 (1.57/4.70).

## Step 2 - what the model does there (subplex step 2 = step4 code)

E000's JOB/JOB-complex Index Scans are flat near 137 ms. E020 changes JOB Index Scans to slope 0.74
after 160 ms and reduces their long-scan bias from 4.4x to 1.55x under. JOB-complex remains harder:
the Index-Scan curve has slope 0.247 and 1.22x long-scan underprediction
(`e020-true-card-upper-s9/tmp/step4/.../curve.csv`). The seed-10 model must reproduce this response,
not merely its oracle-card leaderboard score.

## Step 3 - why: which input or training cause (subplex step 3)

True-card supervision removes training-time PostgreSQL cardinality noise. The decisive-node concentration
is much stronger than the population-wide card effect, explaining why it changes selection. The supervisor's
deployable intervention then shows a separate training effect: even after restoring PostgreSQL test cards,
e020 scores 1.603 versus e000's 1.804, and MCV correction amplifies it to 1.443. `feature_gap.txt` and
`input_gap.txt` remain negative controls: this replication adds no execution-time input or new decoded field.

## Change

Repeat the exact e020 plain-Zero-Shot recipe with seed 10 on branch `agent/e036-true-card-repl`, after
merging current `main` so it uses the bitwise-equivalent faster loader. Train with `PostgresTrueCardDetail`.
During analysis, report three tracks separately: true test cards (diagnostic), PostgreSQL test cards (fair
SUMO/PG comparison), and MCV-corrected test cards (extra-statistics track).

## Predicted framework change

| step | quantity (file) | now | predicted | refuted if |
|---|---|---:|---:|---:|
| 1 | true-card JOB/JOB-cx loop-vs-Hash lost s (`summary.json`) | 20.49 / 21.51 s9 | <60 / <80 s | either >100 s |
| 1 | PostgreSQL-card / MCV `card_injection` score | 1.603 / 1.443 s9 | <1.72 / <1.55 | >1.78 / >1.62 |
| 2 | JOB-cx Index-Scan slope; long bias (`curve.csv`) | 0.247; 1.22x under | >0.15; <2.5x | slope <0.08 or bias >3.5x |
| 3 | missing/decoded-input controls (`feature_gap.txt`, `input_gap.txt`) | JIT gap remains; no new field | no material change | gain attributed to a new input |
| - | true-card IMDB q50 guard | 1.132 s9 | <=1.751 | >1.751 |

## Smoke test

One CPU epoch with `PostgresTrueCardDetail`, seed 10, 64 capped non-IMDB Movielens training samples,
and a non-IMDB baseball test workload completed training, validation, checkpointing, and 43,328 predictions.

