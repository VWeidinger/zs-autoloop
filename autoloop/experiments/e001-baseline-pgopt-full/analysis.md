# e001-baseline-pgopt-full: analysis

## Verdict

**Inconclusive baseline replication:** the unchanged model scored 1.767 versus 1.808 for the historical reference (-2.3%, below the approximately 5% noise threshold), with 4 better / 1 worse / 2 same benchmarks, but the human-written hypothesis specified no predicted framework quantities and the underlying behaviour changed in conflicting ways.

The run finished normally (exit 0; gate passed). Its IMDB 200k median q-error was 1.252 versus 1.251, below the guard limit of 1.751 (`1.4 * 1.251`).

## Step 1 - where selection changed

`report/summary.json` and `flips_*.csv` give the following comparison. “Flips” are statement-level better/worse counts and `net_s` is the run minus reference selected runtime.

| benchmark | ratio, reference -> run | relative verdict | wrong picks, reference -> run | flips better/worse | net_s |
|---|---:|---|---:|---:|---:|
| JOB-light | 1.0766 -> 1.0574 | same (-1.8%) | 50 -> 53 | 24 / 22 | -18.538 |
| JOB | 2.3535 -> 2.1625 | better (-8.1%) | 82 -> 71 | 47 / 24 | -29.672 |
| JOB-complex | 6.9312 -> 6.9580 | same (+0.4%) | 21 -> 25 | 5 / 8 | +1.455 |
| AP | 1.5069 -> 1.6161 | worse (+7.3%) | 95 -> 77 | 48 / 30 | +30.987 |
| AP-aggregate | 1.4730 -> 1.3793 | better (-6.4%) | 86 -> 69 | 35 / 18 | -31.219 |
| PO | 1.1858 -> 1.1424 | better (-3.7%) | 35 -> 40 | 13 / 13 | -13.482 |
| PO-index | 1.3668 -> 1.3300 | better (-2.7%) | 64 -> 55 | 20 / 10 | -9.002 |

The runtime-weighted decisive nodes explain why wrong-pick counts alone are misleading:

- AP had 18 fewer wrong picks, but `Index Scan vs Seq Scan` loss rose from 138.06 s (45 picks) to 170.73 s (53); its top three regressions added 8.717, 4.861, and 4.069 s. The diagnosis shifted from 46 optimal-plan over-estimates / 14 too-close cases to 7 / 35.
- AP-aggregate gained mostly by reducing `Simple Aggregate vs Simple Aggregate` loss from 48.78 s (48) to 6.63 s (27), despite `Index Scan vs Seq Scan` rising from 108.23 s to 115.49 s.
- JOB reduced `Index Nested Loop vs Hash Join` loss from 69.67 s (18) to 44.19 s (12) and wrong picks from 82 to 71, although `Nested Loop vs Hash Join` loss increased from 49.52 s to 64.04 s. Step 5 alone saved 19.735 s, while steps 28 and 70 regressed by 21.115 s and 13.185 s.
- PO reduced `Index Nested Loop vs Merge Join` / `Hash Join` losses from 25.09 / 21.15 s to 7.59 / 5.82 s, but introduced 10.19 s of `Merge Join vs Hash Join` and 8.72 s of aggregate-pair loss. PO-index reduced `Merge Join vs Hash Join` from 47.40 s to 12.98 s.
- JOB-complex retained the same loop failure: selected-side median error changed from -0.941 to -1.013 dex and decisive-node >10x cardinality error remained 90.5% -> 88.0%. Two large wins (steps 1 and 30: -70.303 and -37.807 s) were cancelled by large regressions (steps 28 and 26: +39.141 and +34.743 s).

## Step 2 - how the model's behaviour changed

The complex-workload curve changed far more than the score or q-error. The reference was flat at about 759 ms through 669 ms actual runtime, with 31.8% of predictions at the 741 ms mass point. The run instead had slope 0.24 through 204 ms and 1.01 above it, with only 4.1% at a 117 ms mass point. Thus the old floor largely disappeared.

This was not a calibration improvement. On IMDB complex, all-operator curve L1 residual worsened from 0.147 to 0.480 dex and spread from 1.2x to 1.9x. Index Scan moved from a flat approximately 771 ms curve (L1 0.107) to a 70--158 ms plateau through 188 ms followed by slope 0.96 (L1 0.748). Benchmark curves show the same trade-off:

| subplan dataset | curve L1, reference -> run | selection result |
|---|---:|---|
| AP, all operators | 0.002 -> 0.110 dex | worse |
| AP-aggregate, all operators | 0.142 -> 0.086 dex | better |
| PO, all operators | 0.117 -> 0.174 dex | better |
| PO-index, all operators | 0.125 -> 0.247 dex | better |
| JOB, all operators | 0.087 -> 0.672 dex | better |
| JOB-complex, all operators | 0.111 -> 0.784 dex | same |

The JOB gain therefore came from changed ordering, not globally better subplan calibration. The score alone would hide this distinction.

## Step 3 - whether the cause moved

There was no named intervention and no preregistered Step-3 prediction. Against the round-1 diagnosis, however, the causal counterfactuals moved substantially:

| counterfactual quantity on IMDB complex | reference | run | truth / interpretation |
|---|---:|---:|---|
| Seq Scan table-size elasticity | 0.000 | 0.757 | truth 0.587; ignored -> tracks |
| Index Scan root-card elasticity, all | -0.000 | 0.287 | truth 0.245; ignored -> tracks |
| Index Scan root-card elasticity, lookup | -0.001 | 0.053 | truth 0.432; still under-reacts |
| Index Only Scan root-card elasticity, lookup | 0.000 | 0.013 | truth 0.390; still ignored |
| propagated leaf-card elasticity, Hash Join | 0.199 | 0.281 | truth 0.160; now over-responsive numerically |
| output-column n_distinct x10 violation share | 34.8% | 72.5% | physically should be approximately 0 |
| root-card x10 monotonicity violation share | 19.5% | 6.4% | lower is better |
| table-size x10 monotonicity violation share | 12.7% | 22.4% | higher is worse |
| wrap-in-aggregate effect | 0.018 dex | 0.047 dex | truth 0.007 dex; moved away |

The scan elasticity cause identified in round 1 did move, despite no model change, and scan q50 in this probe improved from 3.34 to 1.91. But lookup scans remained blind, output-column sensitivity doubled, and table-size monotonicity worsened. PostgreSQL root cost remained causally ignored. These conflicting movements cannot establish that the small score gain acted through the diagnosed cause.

## Explanation

This run is a second draw of the baseline training/checkpoint process, not an intervention. Its learned function escaped the reference model's approximately 759 ms floor and became responsive to scan table size and non-lookup scan cardinality. That changed many rankings: it removed expensive aggregate and join-operator mistakes and improved JOB, AP-aggregate, PO, and PO-index, but it also selected more costly Index Scans on AP and preserved cardinality-driven loop failures on JOB-complex.

The aggregate gain is within expected run-to-run noise, and identical IMDB q50 masks much worse curve residuals and unstable feature effects. Because the hypothesis contained no “Predicted framework change” table, no predicted quantity exists to confirm; because the scan cause moved in both useful and harmful directions without an intervention, the result is **inconclusive**, not confirmed.

## Framework value

Only subplex showed that an apparently similar baseline (q50 1.251 -> 1.252; score -2.3%) learned a qualitatively different function: the common prediction floor disappeared, scan/table-card elasticities recovered, output-column sensitivity doubled, and benchmark gains came from a few decisive-node loss reductions rather than uniformly better estimates. It also exposed the AP side effect: fewer wrong picks but 30.99 s more runtime because `Index Scan vs Seq Scan` errors became more expensive.

Subplex fell short of causally connecting the global complex-workload counterfactuals to individual benchmark flips. The current evidence can show that elasticity and selections moved together, but not whether a given AP or JOB flip was caused by table size, cardinality, or another correlated input. A proposal for paired decisive-plan counterfactual attribution was added to `SUBPLEX_FEEDBACK.md`.
