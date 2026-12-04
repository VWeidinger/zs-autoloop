# e030-card-dropout

## Step 1 - where selection fails (subplex step 1)

JOB/JOB-complex lose 119.19/224.94 s on loop-vs-Hash, and 75.6/90.5% of decisive nodes have
>10x card error. True cards cut those losses to 20.49/21.51 s, so the estimates contain essential
ranking signal but their rare errors dominate the tail.

## Step 2 - what the model does there (subplex step 2 = step4 code)

E000 Index Scans stay near 136 ms over 0.003--9,749 / 0.024--34,368 ms on JOB/JOB-complex and
long scans are 4.4x/4.8x low. Pure card-free training worsened loop regret to 255.29/244.67 s,
showing that complete invariance is not the answer.

## Step 3 - why: which input or training cause (subplex step 3)

Card-free exact-input runtime spread rose 2.51x -> 8.11x and omitted `est_card` retains partial
R2 0.380. E000 input-gap model q50 2.256 versus oracle 1.100 shows room to learn a fallback from
unchanged statistics. The missing-feature scan calls hash spill derivable and JIT a regime marker;
neither supplies a replacement cardinality input.

## Change

On `agent/e030-card-dropout`, independently replace scaled `est_card` and `est_children_card` with
their RobustScaler centre on 20% of training rows only. Inference always receives untouched PG
estimates. This is a moderate robustness regulariser between baseline and the refuted card-free
endpoint, not a second estimator.

## Predicted framework change

| step | quantity (file) | now | predicted | refuted if |
|---|---|---:|---:|---:|
| 1 | JOB / JOB-cx loop-vs-Hash lost s | 119.19 / 224.94 | <110 / <210 | >150 / >270 |
| 2 | JOB / JOB-cx long Index-Scan bias | 4.4x / 4.8x under | both <4.0x | either >5.5x |
| 3 | lookup est-card elasticity / exact-input q50 | 0.054 / 2.256 | >0.03 / <2.15 | elasticity ~0 / q50 >3.0 |
| - | score / q50 guard | 1.808 / 1.251 | <1.76 / <1.751 | >1.95 / >1.751 |

## Smoke test

The CPU test verifies dropout is training-only, affects only card fields, and leaves other inputs
untouched. A one-epoch CPU train/validation smoke completed with q50 1.956.
