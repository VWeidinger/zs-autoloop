# e009-pg-cost

## Step 1 - where selection fails (subplex step 1)

PO-with-indexes has 64 wrong reference picks and ratio 1.367. Merge-vs-Hash alone loses 47.40 s,
yet only 4.7% of decisive nodes have >10x cardinality error: this is model bias. E000 has 51 wrong
picks; its top Hash-vs-INL and Merge-vs-Hash pairs still lose 18.48 s and 9.69 s.

## Step 2 - what the model does there (subplex step 2 = step4 code)

E000 `subplex_physical_operator_w_idx/curve.txt` has a near-flat low-runtime region (slope 0.05 from
0.093--190 ms) and overpredicts those subplans 29.1x. Operator alternatives are poorly separated.

## Step 3 - why: which input or training cause (subplex step 3)

`comparison.csv` reports pg-cost causal elasticity 0 because Zero-Shot does not receive it, versus
0.497 true for Index Scan and 0.759 for INL. PostgreSQL cost itself scores 1.15 on PO-idx, and SUMO's
optimizer-informed features score 1.16, so this missing signal directly matches the decisive mode.

## Change

Use existing default-off `PostgresEstWithPGCost`, adding `pg_cost` to each plan node and changing
nothing else. This isolates the optimizer signal from training-data and loss changes.

## Predicted framework change

| step | quantity (file) | now | predicted | refuted if |
|---|---|---:|---:|---:|
| 1 | PO-idx wrong picks / top-two lost s (`summary.json`) | 51 / 28.17 | <45 / <20 | >55 / >32 |
| 2 | PO-idx low-runtime slope (`curve.txt`) | 0.05 | >0.15 | <0.08 |
| 3 | pg-cost elasticity Index Scan / INL (`comparison.csv`) | 0/0 | >0.30/>0.40 | both <0.10 |
| - | PO-idx ratio / IMDB q50 guard | 1.222 / 1.303 | <1.18 / <1.751 | >1.35 / >1.751 |

## Smoke test

One CPU epoch with `PostgresEstWithPGCost` on a 10-plan non-IMDB workload completed training,
validation, checkpointing, and prediction with exit 0.
