# e032-monotone-card

## Step 1 - where selection fails (subplex step 1)

JOB/JOB-complex lose 119.19/224.94 s on loop-vs-Hash and 75.6/90.5% of decisive nodes have
>10x card error. True cards cut those losses to 20.49/21.51 s, while pure card removal raises them
to 255.29/244.67 s: cards must remain, but their response needs an architectural constraint.

## Step 2 - what the model does there (subplex step 2 = step4 code)

Lookup Index Scans stay flat near 136 ms across five decades on JOB and six on JOB-complex;
long scans are 4.4x/4.8x low. Input scaling and more root data did not reliably restore slope.

## Step 3 - why: which input or training cause (subplex step 3)

Lookup Index/Index-Only est-card elasticity is 0.054/0.021 versus 0.432/0.390 truth. The input-gap
oracle q50 1.100 versus model 2.256 says the information is substantially usable; the feature-gap
scan calls spills derivable and JIT a separate regime. Card-free's 8.11x exact-input spread confirms
that throwing away the input is not viable.

## Change

On `agent/e032-monotone-card`, zero card fields only in the unconstrained base encoder and route
all `est_card`/`est_children_card` dependence through a positive per-operator head summed over plan
nodes. Softplus-constrained slopes guarantee a non-negative local derivative while retaining cards;
default behavior is unchanged when the flag is off.

## Predicted framework change

| step | quantity (file) | now | predicted | refuted if |
|---|---|---:|---:|---:|
| 1 | JOB / JOB-cx loop-vs-Hash lost s | 119.19 / 224.94 | <100 / <190 | >150 / >270 |
| 2 | JOB-cx Index-Scan slope / long bias | ~0 / 4.8x under | >0.20 / <3.5x | <0.05 / >5.5x |
| 3 | lookup Index / IOS est-card elasticity | 0.054 / 0.021 | 0.15--0.65 / 0.12--0.60 | either <0.05 or >0.9 |
| - | score / q50 guard | 1.808 / 1.251 | <1.72 / <1.751 | >2.0 / >1.751 |

## Smoke test

CPU tests prove positive output and non-negative gradients for each card input. A one-epoch CPU
train/validation smoke completed with q50 2.275; this bold proxy therefore keeps a generous gate.
