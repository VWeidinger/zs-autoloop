# e002-scan-hints

## Step 1 - where selection fails (subplex step 1)

The pp3 reference makes 95/222 wrong access-path picks. In
`_reference/ref-zs-pg_opt/report/summary.json`, 45 decisive `Index Scan vs Seq Scan` choices lose
138.06 s; the first four in `decisive_access_path_selection.csv` alone lose 69.29 s. Their
cardinality errors are approximately zero, so this targets scan-cost bias rather than bad PG cards.

## Step 2 - what the model does there (subplex step 2 = step4 code)

`_reference/ref-zs-pg_opt/tmp/step4/ref-zs-pg_opt/subplex_access_path_selection/curve.txt` is flat at
about 756 ms, with slope 0.001 and 71% of predictions at 741 ms. For true runtimes 1,532–24,644 ms,
111 material subplans containing 78.6% of runtime are underpredicted by 4.2x.

## Step 3 - why: which input or training cause (subplex step 3)

The training set labels aggregate query roots, not the scans that decide AP. The step-7
`training_evidence.txt` has only 1,233/71,829 (1.7%) labelled T2-d4 twins, while 27,106 (37.7%) have
only unlabelled twins carrying 73.7% of SSE. Step 6 reports scan-root table-size elasticity 0.002
versus 0.519 true. Direct scan workloads should turn the existing scan information into labelled
targets.

## Change

On `agent/e002-scan-hints`, keep the model unchanged and add the non-IMDB
`scan_only_s1_access_path_hints_stratified` workload for every available training database, alongside
the pg-optimal roots. This changes only scan supervision and directly addresses the support gap.

## Predicted framework change

| step | quantity (file) | now | predicted | refuted if |
|---|---|---:|---:|---:|
| 1 | AP `Index Scan vs Seq Scan` lost s (`summary.json`) | 138.06 s | < 90 s | > 125 s |
| 2 | AP long-runtime underprediction (`curve.txt`) | 4.2x | < 2.5x | > 3.8x |
| 2 | AP mass at 741 ms (`curve.txt`) | 71% | < 40% | > 60% |
| 3 | scan-root table-size elasticity (`comparison.csv`) | 0.002 (truth 0.519) | > 0.20 | < 0.08 |
| - | AP / AP-agg ratios; other benchmarks; q50 | 1.507 / 1.473; reference; 1.251 | < 1.35 / < 1.35; no >5% loss; <= 1.75 | AP unchanged or any >10% loss |

## Smoke test

`uv run --frozen python main.py --mode train --model_type pm-zeroshot-include_pg_opt_workloads-include_scan_only_hint_workloads_stratified-reproducible_message_passing-epochs1 --device cpu --num_workers 0 --cap_training_samples 64` with the non-IMDB airline scan-hint file and a 10-plan non-IMDB test file completed one epoch, validation, checkpointing, and prediction (exit 0; 896/232 train/val plans).
