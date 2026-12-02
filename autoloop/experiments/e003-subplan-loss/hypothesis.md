# e003-subplan-loss

## Step 1 - where selection fails (subplex step 1)

The pp3 reference has 95 wrong AP picks and loses 138.06 s on decisive `Index Scan vs Seq Scan`
choices. It also makes 35 wrong PO picks: `Index Nested Loop vs Merge Join` and `Index Nested Loop vs
Hash Join` lose 25.09 s and 21.15 s, with 0% decisive-node >10x card error. These are model biases at
interior operators, not merely wrong cardinalities (`_reference/ref-zs-pg_opt/report/summary.json`).

## Step 2 - what the model does there (subplex step 2 = step4 code)

The complex-workload curve is flat near 759 ms through 669 ms actual runtime and puts 31.8% of all
predictions at 741 ms. AP is even flatter: about 756 ms with 71% at 741 ms. PO stays flat near 751 ms
through 767 ms actual (`_reference/ref-zs-pg_opt/tmp/step4/.../curve.txt`). Thus unlike query roots,
the decisive interior nodes receive nearly the same estimate.

## Step 3 - why: which input or training cause (subplex step 3)

Step 7 shows trained roots at q50 1.053 but never-targeted interior subplans at q50 2.421. At T2-d4,
only 1.7% have a labelled twin; 37.7% have only unlabelled twins and carry 73.7% of SSE. Step 6 puts
69.8% of squared log error on the 7.1% of subplans below 1 ms. The data contain these nodes and their
runtimes, but the baseline loss supervises only roots.

## Change

On `agent/e003-subplan-loss`, enable subtree-runtime predictions and add their QLoss at weight 10 to
the ordinary root loss. The implementation is default-off, aligns predictions and labels, and carries
per-plan subplan lengths through validation. This converts each training query's interior nodes into
direct targets without adding data or changing inference inputs.

## Predicted framework change

| step | quantity (file) | now | predicted | refuted if |
|---|---|---:|---:|---:|
| 1 | AP `Index Scan vs Seq Scan` lost s (`summary.json`) | 138.06 s | < 100 s | > 125 s |
| 1 | PO INL-vs-Merge/Hash lost s (`summary.json`) | 46.24 s | < 32 s | > 42 s |
| 2 | complex mass at 741 ms (`curve.txt`) | 31.8% | < 15% | > 25% |
| 2 | flat-region endpoint (`curve.txt`) | 669 ms | < 150 ms | > 500 ms |
| 3 | scan-root table-size elasticity (`comparison.csv`) | 0.002 (truth 0.519) | > 0.15 | < 0.05 |
| - | AP / PO ratios; q50 guard | 1.507 / 1.186; 1.251 | < 1.40 / < 1.15; <= 1.75 | neither improves or guard fails |

## Smoke test

`uv run --frozen pytest -q tests/test_zeroshot_subplan_loss.py` passed. A one-epoch CPU run with
`subplan_estimation-subplan_weight10`, 8/2 non-IMDB train/val plans and a 10-plan non-IMDB test set
completed training, validation, checkpointing and prediction (exit 0); both plan loss and weighted
subplan loss were nonzero.
