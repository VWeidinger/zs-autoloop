# e005-loop-feature

## Step 1 - where selection fails (subplex step 1)

The pp3 reference's dominant JOB errors are loop alternatives: `Index Nested Loop vs Hash Join` and
`Nested Loop vs Hash Join` lose 69.67 s and 49.52 s. On JOB-complex the same pairs lose 123.75 s and
101.19 s; selected subtrees have median error -0.941 dex and 90.5% have >10x cardinality error
(`_reference/ref-zs-pg_opt/report/summary.json`).

## Step 2 - what the model does there (subplex step 2 = step4 code)

JOB-complex Index Scans are flat near 776 ms across 0.024–34,368 ms. Nested Loops in the material
2,242–72,652 ms band are underpredicted 8.4x with 100% misses in that direction
(`_reference/ref-zs-pg_opt/tmp/step4/ref-zs-pg_opt/subplex_job_complex_w_optimal_w_idxs/curve.txt`).
The loop multiplicity is therefore not reflected in the predicted subtree cost.

## Step 3 - why: which input or training cause (subplex step 3)

The parser folds per-loop rows into `est_card`, but the reference featurization does not expose
`est_loops`. Step 6 identifies lookup est-card/est-loops elasticity near zero versus 0.32–0.67 true
and recommends separating loop count. This is missing input structure, distinct from e004's
resolution test.

## Change

On `agent/e005-loop-feature`, select the existing `PostgresEstWithNumLoops` featurization, adding
`est_loops` as one plan-node input while leaving data, loss, and all other inputs unchanged. The
default featurization remains unchanged.

## Predicted framework change

| step | quantity (file) | now | predicted | refuted if |
|---|---|---:|---:|---:|
| 1 | JOB INL/NL-vs-Hash lost s (`summary.json`) | 119.19 s | < 90 s | > 110 s |
| 1 | JOB-complex INL/NL-vs-Hash lost s | 224.94 s | < 170 s | > 210 s |
| 2 | JOB-complex Nested Loop underprediction (`curve.txt`) | 8.4x | < 4x | > 7x |
| 2 | JOB-complex Index Scan plateau span | 0.024–34,368 ms | upper end < 5,000 ms | upper end > 20,000 ms |
| 3 | lookup elasticity to loop count (`comparison.csv`) | absent / 0 (truth 0.32–0.67) | > 0.15 | < 0.05 |
| - | JOB / JOB-complex ratios; q50 guard | 2.353 / 6.928; 1.251 | < 2.15 / < 6.40; <= 1.75 | neither improves or guard fails |

## Smoke test

A one-epoch CPU run with `PostgresEstWithNumLoops`, 8/2 non-IMDB train/val plans, and a 10-plan
non-IMDB test set completed training, validation, checkpointing and prediction (exit 0). The printed
configuration confirmed `PostgresEstWithNumLoops` and default-off behavior elsewhere.
