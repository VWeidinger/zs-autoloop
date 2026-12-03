# e014-subplan-w05

## Step 1 - where selection fails (subplex step 1)

Weight-1 subtree supervision reduced AP Index-vs-Seq regret from 138.06 to 74.65 s and JOB-complex
loop-vs-Hash regret from 224.94 to 165.06 s. It also increased AP wrong picks from 95 to 116,
showing that it repairs expensive tails while leaving a calibration trade-off.

## Step 2 - what the model does there (subplex step 2 = step4 code)

E010 removes the reference's 29.5% JOB-complex floor mass, but its Index-Scan residual spread remains
3.3x and the curve under-reacts with slope 0.44 above 113 ms. A lower dose may retain the removed
floor without pushing inexpensive subplans as far.

## Step 3 - why: which input or training cause (subplex step 3)

E010 confirms missing subtree labels as a cause by moving Seq-Scan table elasticity 0.0002->0.588
(truth 0.587). It overshoots lookup Index/Index-Only table elasticities to 0.873/0.902 versus
0.160/0.129 true. This experiment tests whether half weight improves that causal calibration.

## Change

Use the tested optional subtree-runtime loss at weight 0.5 instead of e010's 1.0. This is a
one-factor dose experiment; the default remains off.

## Predicted framework change

| step | quantity (file) | now | predicted | refuted if |
|---|---|---:|---:|---:|
| 1 | AP Index-vs-Seq / JOB-cx loop-vs-Hash lost s | 138.06 / 224.94 ref | <100 / <210 | >135 / >250 |
| 2 | JOB-cx dominant mass / Index-Scan spread | 29.5% / ref; 2.7% / 3.3x e010 | <8% / <3.3x | >15% / >4x |
| 3 | Seq / lookup Index table elasticity | 0.588 / 0.873 e010 | >0.40 / 0.25--0.70 | <0.25 / >0.90 |
| - | score / IMDB q50 guard | 1.808 / 1.251 | <1.75 / <1.751 | >1.90 / >1.751 |

## Smoke test

One CPU epoch on 8/2 non-IMDB Seznam train/validation plans completed training, checkpointing, and
10-plan prediction (exit 0). Plan loss was 7.48 and weighted subtree loss was 4.54.
