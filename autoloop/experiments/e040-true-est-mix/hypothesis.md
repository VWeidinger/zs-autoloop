# e040-true-est-mix

## Step 1 - where selection fails (subplex step 1)

E036 scores 1.292 with true test cards but 1.606 with PostgreSQL cards; JOB/JOB-complex move from
1.341/1.609 to 1.836/6.947 (`report/summary.json`, `card_injection.csv`). E000 attributes 108.46/182.19 s
of JOB/JOB-complex regret to loop-vs-Hash pairs, with 76.7/81.0% decisive >10x card errors.

## Step 2 - what the model does there (subplex step 2 = step4 code)

Even with true inputs, e036's JOB-complex Index Scans are flat (slope 0.026), 6.0x low on the long
slice, and 14.0% share one mass (`curve.csv`). A model trained only at the true-card endpoint has no
constraint on the intermediate and PostgreSQL-card inputs used by `card_injection`.

## Step 3 - why: which input or training cause (subplex step 3)

Training/test card mismatch is causal: e020/e036 replicate at 1.603/1.606 under PostgreSQL cards but
1.249/1.292 under true cards. Pure card removal failed at 2.470, so the input is necessary; the right
intervention is exposure to both coherent card trees. E036 input-gap q50/oracle 2.234/1.088 shows model-use headroom.

## Change

Branch `agent/e040-true-est-mix` keeps `PostgresTrueCardDetail`, but for each training plan chooses the
entire true-card tree or the entire PostgreSQL-estimated-card tree with probability 0.5. Validation and
all test loaders remain untouched; the flag defaults off.

## Predicted framework change

| step | quantity (file) | now | predicted | refuted if |
|---|---|---:|---:|---:|
| 1 | PostgreSQL-card score / JOB score (`card_injection_score.csv`) | 1.603--1.606 / 3.57--3.93 | <1.56 / <3.5 mean | score >1.68 mean |
| 1 | PostgreSQL-card JOB-cx ratio (`card_injection.csv`) | 6.95--7.26 | <6.5 mean | >7.5 mean |
| 2 | true-card JOB-cx Index-Scan slope / mass (`curve.csv`) | 0.026; 14.0% e036 | >0.05; <15% | slope <=0 and mass >20% |
| 3 | exact-input model/oracle q50 (`input_gap.txt`) | 2.234 / 1.088 | model <2.6, oracle unchanged | model >3.2 |
| - | MCV score; true-card q50 guard | 1.413--1.443; 1.135 | <=1.50; <=1.751 | MCV >1.58 or guard fails |

## Smoke test

`test_true_est_card_mix.py` and `test_training_speedups.py` pass (12 tests). A CPU one-epoch run on
non-IMDB data completed training, validation, checkpointing, and 55,552 predictions with the mix flag.
