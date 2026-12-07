# e027-startup-mask

## Step 1 - where selection fails (subplex step 1)

AP and PO-index model-bias pairs lose 138.06/47.40 s despite only 0/4.7% >10x decisive-card
error. The startup experiment will additionally slice wrong picks by whether the decisive subtree
contains the node paying JIT, and test whether their lost seconds fall relative to e000.

## Step 2 - what the model does there (subplex step 2 = step4 code)

E000 compresses scan predictions near 138 ms across several runtime decades. Separately, step 6
finds 8,878 tiny-cost scan/Hash nodes taking at least 100 ms, all in JIT+optimize queries, with
median actual time 442 ms. A total-time loss does not localise this startup work.

## Step 3 - why: which input or training cause (subplex step 3)

E000 `feature_gap.txt` ranks `jit_present`/`jit_total_ms` first at runtime-at-risk 0.1550/0.1013;
local `jit_paid_here` is derivable but still carries 0.0397 and a 1.77x error effect. In
`input_gap.txt`, identical decoded inputs still differ with JIT total/functions (runtime shares
0.817/0.800). This is a modelling/localisation gap, not permission to use execution fields as input.

## Change

On `agent/e027-startup-mask`, add a shared-encoder per-node auxiliary head for cumulative
`act_startup_time`; its prediction never selects plans. Mask by root `aug_exec_ok` and keep only
nodes with `act_loops <= 1`. This loop-total treatment avoids multiplying 0.001-ms rounding error
and avoids pretending repeated inner rescans have identical startup cost. Weight log-Huber startup
loss by 0.1. Training uses the read-only augmented copies; test inputs remain parsed_plans3.

## Predicted framework change

| step | quantity (file) | now | predicted | refuted if |
|---|---|---:|---:|---:|
| 1 | lost s in picks with a JIT-paying decisive subtree | e000 slice baseline | >15% lower | no decrease |
| 2 | tiny JIT-paying scan estimate / actual | ~138 / 442 ms | estimate >180 ms | estimate <140 ms |
| 3 | `jit_paid_here` runtime-at-risk / error effect | 0.0397 / 1.77x | <0.032 / <1.55x | >0.045 / >1.9x |
| - | score / q50 guard | 1.804 / 1.303 e000 | <1.78 / <1.751 | >1.95 / >1.751 |

## Smoke test

Two focused CPU tests pass. A one-epoch CPU run on 64 capped non-IMDB augmented samples completed
training and validation; an ordinary parsed-plans3 test file also collated and ran inference with
all startup masks zero, confirming the auxiliary target is training-only.
