# e037-true-card-index-cond

## Step 1 - where selection fails (subplex step 1)

There are two complementary costly failures. First, the reference's JOB/JOB-complex loop-vs-Hash losses
are 119.19/224.94 s with 75.6/90.5% >10x decisive-node card error; e020 true-card training cuts them to
20.49/21.51 s. Second, AP has 0% >10x decisive-node card error but loses 138.06 s on Index-vs-Seq
(206.39 s in e000). Adding index-condition role cuts that loss to 39.53/39.25 s in e011/e017, so this AP
effect is seed-stable (`report/summary.json`).

## Step 2 - what the model does there (subplex step 2 = step4 code)

E020 changes the JOB-complex Index-Scan curve from e000's flat ~137 ms to slope 0.247, leaving only
1.22x long-scan underprediction. Index-condition alone does not fix the hard-join curve: e017 stays flat
near 113--139 ms and its JOB-complex loop-vs-Hash tails remain costly. The combination should keep e020's
cardinality response while preserving the seed-stable AP separation.

## Step 3 - why: which input or training cause (subplex step 3)

True-card labels address training-time cardinality noise; `is_index_cond` supplies the missing predicate role
that distinguishes an index lookup condition from an ordinary residual filter. E017's exact-input model q50
is 2.009 versus 2.256 for the baseline, while e020's is 3.194, so the combined input has room to improve how
true-card training uses otherwise identical predicate statistics (`tmp/step5/.../input_gap.txt`). The JIT
missing-feature signal is a negative control because neither change adds execution-time inputs.

## Change

Add `PostgresTrueCardWithIsIndexCond`, a one-factor subclass of `PostgresTrueCardDetail` whose only change is
`FILTER_FEATURES = [operator, is_index_cond]`, on plain Zero-Shot branch
`agent/e037-true-card-index-cond`. This rebuilds no SUMO code. The model is trained on true cards and will be
analysed on true, PostgreSQL, and MCV-corrected test-card tracks separately.

## Predicted framework change

| step | quantity (file) | now | predicted | refuted if |
|---|---|---:|---:|---:|
| 1 | JOB/JOB-cx loop-vs-Hash lost s (`summary.json`) | 20.49 / 21.51 e020 | <70 / <90 | either >120 s |
| 1 | AP Index-vs-Seq lost s (`summary.json`) | 39.25 e017; 11.13 e020 | <45 | >75 |
| 2 | JOB-cx Index-Scan slope; long bias (`curve.csv`) | 0.247; 1.22x under e020 | >0.15; <2.5x | slope <0.08 or bias >3.5x |
| 3 | exact-input model/oracle q50 (`input_gap.txt`) | 3.194 / 1.100 e020 | model <2.8; oracle <=1.2 | model >3.5 |
| 3 | JIT gap (`feature_gap.txt`) | leading missing-feature marker | unchanged | gain attributed to execution input |
| - | true-card IMDB q50 guard | 1.132 e020 | <=1.751 | >1.751 |

## Smoke test

Three focused configuration/encoding tests passed. One CPU epoch with the combined featurization, 64 capped
non-IMDB Movielens training samples, and a non-IMDB baseball test workload completed training, validation,
checkpointing, and 43,328 predictions.

