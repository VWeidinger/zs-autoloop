# e050-loop-aware-scan-hints

## Step 1 - where selection fails (subplex step 1)

After fixing repeated lookups, e044 still loses 43.56/52.43 s in total on `Index Scan vs Seq Scan`.
Its AP-aggregate ratio is 1.111/1.168 versus 1.062/1.063 for e020/e036. Decisive AP and AP-aggregate
nodes have 0% >10x cardinality error, so this is a model/data failure rather than the join-card problem.

## Step 2 - what the model does there (subplex step 2 = step4 code)

E044's AP-aggregate global slope is already 0.99, but it still makes 63--76 wrong picks and leaves
Index-vs-Seq decisive losses of 19--32 s per benchmark/seed. This is a local access-path margin failure,
not the old flat global curve. PO-index separately remains flat near 170 ms below 83 ms.

## Step 3 - why: which input or training cause (subplex step 3)

PostgreSQL-root training has 18,847 expensive uncorrelated index scans, but never beside the Seq Scan
alternative for the same query. The stratified scan workload adds 22,093 such paired alternatives across
non-IMDB databases. E036's correlation intervention moves access-path predictions only 0.1--0.8%, although
low-correlation high-selectivity scans cost 2.4x a Seq Scan versus 1.3x at high correlation (review L).

## Change

Branch `agent/e050-loop-aware-scan-hints` keeps e044's loop-aware code and rich lookup data and adds only
`scan_only_s1_access_path_hints_stratified` from all 19 non-IMDB databases. This isolates paired access-path
support; true-card input, architecture, loss, and optimizer are unchanged.

## Predicted framework change

| step | quantity (file) | e044 s9 / s10 | predicted | refuted if |
|---|---|---:|---:|---:|
| 1 | Index-vs-Seq total lost s (`seed_compare.txt`) | 43.56 / 52.43 | <35 both | >60 either |
| 1 | AP / AP-agg ratio (`summary.json`) | 1.111/1.111; 1.068/1.168 | <=1.12 / <=1.15 both | either benchmark >1.25 |
| 2 | AP-agg wrong picks and selected error | 76/-0.042; 63/0.021 | <60 both; absolute error <.15 | >80 either |
| 3 | access-path prediction response to correlation (`filter_check --counterfactual --correlation`) | e036 0.1--0.8% | median >2%, direction matches truth | <=0.8% |
| - | true-card (I)NL-vs-Hash loss; PG/repaired score; q50 | 13.39/7.37; 1.301/1.347; 1.220/1.315 | loop loss <35; PG/repaired <=1.50; q50 <=1.751 | loop loss >60, PG mean >1.60, or guard fails |

## Smoke test

The loop-feature tests pass (2 tests). A CPU smoke on the new non-IMDB stratified scan workload completed
three epochs, validation, and 1,984 predictions.
