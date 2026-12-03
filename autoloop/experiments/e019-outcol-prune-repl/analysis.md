# e019-outcol-prune-repl: analysis

## Verdict

**Inconclusive.** The seed-10 replication scored 1.545, versus 1.617 for the seed-9 parent and
1.808 for the reference, with 6 better / 0 worse / 1 same benchmarks against the reference. The
targeted AP regret passed and the flat AP curve again disappeared, but the long-scan bias narrowly
missed its target and the predicted output-statistics cause still has no after-value. The run's own
projection-pruning code failed on counterfactual subplans, so a replicated score gain cannot be
called causally confirmed.

The run finished normally with exit code 0 at checkpoint epoch 38; it was not killed.

| benchmark | reference | e013 parent | e019 | e019 vs reference |
|---|---:|---:|---:|---|
| JOB-light | 1.077 | 1.133 | 1.064 | same |
| JOB | 2.353 | 2.736 | 2.034 | better |
| JOB-complex | 6.928 | 4.563 | 6.161 | better |
| AP | 1.507 | 1.197 | 1.066 | better |
| AP-aggregate | 1.473 | 1.073 | 1.071 | better |
| PO | 1.186 | 1.147 | 1.101 | better |
| PO-index | 1.367 | 1.387 | 1.256 | better |

E019 improved five ratios over e013 and matched it on AP-aggregate, but JOB-complex regressed from
4.563 to 6.161. IMDB 200k q50 was 1.230, versus 1.226 for e013 and 1.251 for the reference; it
passes the 1.751 guard.

## Step 1 - where selection changed

The targeted AP `Index Scan vs Seq Scan` regret was 138.06 s over 45 decisive picks in the
reference, 54.76 s over 95 picks in e013, and **8.61 s over 33 picks** in e019. This passes the
predicted <90 s target. AP wrong picks changed 95 reference / 106 parent / **61 e019**. Against the
reference, e019 improved 73 statements, worsened 39, and left 110 unchanged for a net -125.20 s;
e013 had improved 55, worsened 66, and saved 87.99 s.

The error did not simply disappear: the leading AP pair reversed to `Seq Scan vs Index Scan`, with
10.15 s regret over 28 picks versus 5.87 s in the reference and 1.18 s in e013. Accordingly, 48 of
e019's 61 AP errors diagnose an overestimated optimal plan, whereas 53 of e013's 106 errors diagnose
an underestimated selected plan. The node-level evidence therefore says seed 10 overcorrected the
old Index-Scan underestimation while still greatly reducing total AP regret.

Step 1 is complete for all seven benchmarks. Beyond AP, e019 cut wrong picks from 82 to 67 on JOB
and from 64 to 46 on PO-index. JOB-complex retained 21 wrong picks; combined `(Index) Nested Loop vs
Hash Join` regret fell from 224.94 s to 178.03 s, but remained the largest tail.

## Step 2 - how the model's behaviour changed

The reference AP curve was flat near 756 ms, put 71.1% of predictions near 741 ms, and
underpredicted long scans by 4.2x over 1,532--24,644 ms. E013 replaced it with slopes 0.73 then
1.47 and a 2.2x long-runtime overprediction band. E019 again removed the plateau: its all-operator
curve has slope **1.32** with 0.147-dex mean absolute residual and only 3% near its largest 891-ms
mass.

The e019 long-runtime band is nevertheless **3.1x overpredicted** over 350--4,507 ms, worse than
e013's 2.2x overprediction and just outside the predicted within-3x interval. It stays below the
4.5x refutation bound. Seq Scans specifically are 3.2x high over 354--4,263 ms and over-react with
slope 1.71 over 133--457 ms. Thus the plateau removal replicated, but calibrated long-scan behavior
did not.

The benchmark and complex-workload curve files exist, so the preregistered Step-2 quantity is
available. The later `shape.txt` and `watchlist.txt` diagnostics are missing because execution
stopped during Step 3.

## Step 3 - whether the cause moved

The preregistered cause was sensitivity to a physically irrelevant output-column intervention. In
the reference, multiplying output-column n_distinct by 10 moves **34.8% overall / 55.2% of Index
Scan** predictions; the targets were <25% / <40%. E013 has no after-value, and e019 again has no
after-value, so neither target can be judged.

E019's counterfactual reproduction check succeeded on 1,500 plans (100% within 0.001 dex), but the
first interventions then invoked projection pruning on isolated subplans and
`get_pk_col_of_table` asserted after finding 17 possible column matches. Only `sample.csv` and
`reproduction.json` were written. No intervention comparison, `feature_gap.txt`, or `input_gap.txt`
exists; `stages_status.json` is also absent. These are missing because the run's model code cannot
featurize the subplans cut from the middle of a plan, not because subplex or the harness is broken.

Consequently e019 does **not** establish that pruning improved selection by suppressing spurious
output-column statistics. The Step-1 and Step-2 changes are consistent with that hypothesis, but
they cannot substitute for the named intervention.

## Explanation

Output-column pruning has now produced a >10% score gain in both seeds (1.617 and 1.545 versus
1.808), and both available AP curves replace the reference plateau with a strong runtime response.
Seed 10 improves every benchmark except same JOB-light against the reference, and AP Index-vs-Seq
regret falls to 8.61 s. This makes the behavioral benefit worth retaining.

The behavior is not yet stable enough to explain as calibration: seed 10 changes the parent AP
long-scan band from 2.2x to 3.1x overprediction and moves regret to the reverse scan pair, while its
JOB-complex ratio is 35.0% worse than the parent. Most importantly, the experiment still cannot say
whether those changes acted through the Step-3 cause. Per the framework rule, the result remains
inconclusive rather than confirmed.

Before promotion or combination, the flag-local projection code must handle isolated scan and
interior-subtree roots, including absent or ambiguous parent/table context, without inventing
output statistics. Add focused tests for extracted scans, joins, and counterfactual variants, then
require subplex to complete the n_distinct intervention and input-gap stages. This is a model-code
fix behind `apply_outcol_pruning`, not a harness workaround.

## Framework value

Only subplex showed that the replicated AP gain comes from shrinking costly Index-vs-Seq regret
138.06 -> 54.76 -> 8.61 s while moving the residual errors to the reverse pair. It also showed that
the reference plateau is reproducibly removed but replaced by a seed-dependent 2.2--3.1x
overprediction band. The score alone would call e019 a clean six-benchmark success and hide both
the calibration reversal and the unresolved causal claim.

The framework fell short because one model-dependent counterfactual failure prevented every Step-3
after-value and did not leave a stage-status manifest, although model-independent gap work could in
principle have been isolated. A proposal to write stage status incrementally and continue independent
stages after a model-code exception was added to `SUBPLEX_FEEDBACK.md`. The underlying featurization
defect still belongs in the model flag.
