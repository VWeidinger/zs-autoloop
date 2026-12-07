# e029-operator-experts

## Step 1 - where selection fails (subplex step 1)

PO-index has 64 wrong picks and loses 47.40 s on Merge-vs-Hash with only 4.7% >10x decisive-card
error. PO loses another 46.2 s on Index-Nested-Loop versus Merge/Hash. These are operator-specific
model biases rather than the wrong-card regime dominating JOB.

## Step 2 - what the model does there (subplex step 2 = step4 code)

PO-index is flat near 762 ms through 733 ms, with 25.0% of predictions at 741 ms. The shared plan
node encoder compresses physically different joins before the readout can rank their tails.

## Step 3 - why: which input or training cause (subplex step 3)

The counterfactual operator relabel effect is 0.034/-0.002 dex where truth moves -0.336 dex.
E000 input-gap q50/q90 is 2.256/3,624.5 versus oracle 1.100/10.185, so identical available inputs
have large model-use headroom. `feature_gap.txt` instead ranks JIT as a regime marker; no missing raw
field explains the PO join-pair target.

## Change

Behind `operator_experts` on `agent/e029-operator-experts`, retain the shared plan-node MLP and add
a separately learned residual MLP for each physical `op_name`. Residual heads start at zero, so the
default model and initial representation are unchanged; operator-specific gradients need not
compromise in one shared encoder.

## Predicted framework change

| step | quantity (file) | now | predicted | refuted if |
|---|---|---:|---:|---:|
| 1 | PO-idx Merge-vs-Hash lost s | 47.40 | <35 | >55 |
| 2 | PO-idx low-runtime slope / 741-ms mass | ~0 / 25.0% | >0.10 / <15% | <0.02 / >30% |
| 3 | model operator-relabel effect / input-gap q50 | 0.034,-0.002 dex / 2.256 | magnitude >0.10 dex / <2.10 | magnitude <0.03 / >3.0 |
| - | PO-idx ratio / q50 guard | 1.367 / 1.251 | <1.30 / <1.751 | >1.50 / >1.751 |

## Smoke test

The CPU test confirms expert routing is plan-only and zero-initialised. A one-epoch non-IMDB CPU
run completed training and validation (q50 2.032 in the tiny smoke).
