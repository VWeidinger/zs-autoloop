# e028-startup-per-loop

## Step 1 - where selection fails (subplex step 1)

AP/PO-index lose 138.06/47.40 s on model-bias pairs. As in e027, the run will measure wrong-pick
lost seconds whose decisive subtree contains the JIT-paying node; this variant asks whether including
moderately repeated nodes transfers better to join alternatives.

## Step 2 - what the model does there (subplex step 2 = step4 code)

The baseline scan plateau is near 138 ms while 8,878 tiny-cost JIT scan/Hash nodes have median
442-ms runtime. Inner index scans are additionally context-blind: at matched estimates they run
+0.18 dex slower under INL on standard 200k, with loops/JIT explaining much of the span.

## Step 3 - why: which input or training cause (subplex step 3)

`feature_gap.txt` gives JIT presence/total runtime-at-risk 0.1550/0.1013 and local
`jit_paid_here` 0.0397; `input_gap.txt` shows the JIT difference remains inside exact model inputs.
PostgreSQL prints startup per loop, and multiplying its 0.001-ms rounding by thousands of loops is
noisy, but discarding all rescans (e027) may omit useful context.

## Change

Use the same shared startup head as e027, but predict `act_startup_time_per_loop` and include nodes
only through 100 actual loops. This avoids loop multiplication and masks the extreme many-loop
rounding regime; it knowingly averages away an expensive first loop, the contrast being tested.
Selection still uses only total-time prediction and execution fields are targets only.

## Predicted framework change

| step | quantity (file) | now | predicted | refuted if |
|---|---|---:|---:|---:|
| 1 | JIT-paying decisive-subtree lost s | e000 slice baseline | >15% lower | no decrease |
| 2 | tiny JIT-paying scan estimate / INL context gap | ~138 vs 442 ms / +0.18 dex | >180 ms / model moves >0.05 dex | estimate <140 ms and context unchanged |
| 3 | `jit_paid_here` risk / effect | 0.0397 / 1.77x | <0.032 / <1.55x | >0.045 / >1.9x |
| - | score / q50 guard | 1.804 / 1.303 e000 | <1.78 / <1.751 | >1.95 / >1.751 |

## Smoke test

The startup unit tests pass. A CPU epoch with `startup_aux_per_loop` and max loops 100 completed
training and validation on the augmented non-IMDB workload; the per-loop flags parsed as registered.
