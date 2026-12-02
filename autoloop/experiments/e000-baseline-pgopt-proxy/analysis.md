# e000-baseline-pgopt-proxy: analysis

## Verdict

**Inconclusive as a framework replication, but valid as the round's like-for-like proxy comparator:**
the unchanged 40-epoch run scored 1.804 versus 1.808 for the historical reference (-0.2%, within
noise), with 4 better / 3 worse benchmarks, but its per-benchmark picks and learned response function
changed substantially and the human-written baseline hypothesis specified no predicted framework
quantities.

The run finished normally at epoch 33 (exit 0; gate passed). IMDB 200k median q-error was 1.303,
1.041x the 1.251 reference and below the 1.751 guard (`1.4 * 1.251`).

## Step 1 - where selection changed

There is no “Predicted framework change” table to test. Against the pp3 reference,
`report/summary.json` and `flips_*.csv` show that the matching aggregate score is cancellation rather
than stable selection. Flips are statement-level better/worse counts and `net_s` is run minus
reference selected runtime.

| benchmark | ratio, reference -> run | relative verdict | wrong picks, reference -> run | flips better/worse | net_s |
|---|---:|---|---:|---:|---:|
| JOB-light | 1.0766 -> 1.1603 | worse (+7.8%) | 50 -> 50 | 26 / 21 | +81.057 |
| JOB | 2.3535 -> 2.0648 | better (-12.3%) | 82 -> 90 | 28 / 23 | -44.854 |
| JOB-complex | 6.9312 -> 6.4691 | better (-6.7%) | 21 -> 21 | 7 / 7 | -25.031 |
| AP | 1.5069 -> 1.7277 | worse (+14.7%) | 95 -> 131 | 48 / 84 | +62.689 |
| AP-aggregate | 1.4730 -> 1.6423 | worse (+11.5%) | 86 -> 147 | 10 / 71 | +56.369 |
| PO | 1.1858 -> 1.1583 | better (-2.3%) | 35 -> 49 | 16 / 24 | -8.537 |
| PO-index | 1.3668 -> 1.2221 | better (-10.6%) | 64 -> 51 | 25 / 13 | -35.409 |

The decisive nodes identify the compensating failures and gains:

- AP `Index Scan vs Seq Scan` regret rose 138.06 -> 206.39 s and AP-aggregate rose
  108.23 -> 209.59 s. AP selected-plan-underestimated diagnoses rose 33 -> 51; AP-aggregate
  rose 11 -> 54. Its aggregate-pair regret simultaneously fell 48.78 -> 4.14 s.
- JOB `(Index) Nested Loop vs Hash Join` regret fell 119.19 -> 108.46 s and JOB-complex fell
  224.94 -> 182.19 s. The JOB runtime improved despite eight more wrong picks; the JOB-complex
  selected-side median error worsened -0.941 -> -1.445 dex while decisive-node >10x cardinality
  errors fell 90.5% -> 81.0%.
- PO's two loop-vs-join losses fell 46.24 -> 10.50 s, but a 22.43 s `Merge Join vs Hash Join`
  loss appeared. PO-index `Merge Join vs Hash Join` fell 47.40 -> 9.69 s.
- JOB-light's `Merge Join vs Hash` loss rose 9.02 -> 86.42 s; statement 43 alone added 72.31 s.

Thus neither wrong-pick count nor the geometric-mean score describes this proxy's changed tail
errors.

## Step 2 - how the model's behaviour changed

The common approximately 759 ms prediction floor largely disappeared, but calibration did not
uniformly improve. On IMDB complex, the all-operator curve changed from flat near 759 ms through
669 ms to flat near 138 ms through 100 ms and then slope 0.88. The 741 ms mass fell from 31.8% to
3.9% at a new 135 ms mass, while curve L1 worsened 0.147 -> 0.219 dex and spread widened 1.2x ->
1.6x.

| subplan dataset | all-operator slope, reference -> run | curve L1, reference -> run | selection result |
|---|---:|---:|---|
| AP | 0.001 -> 0.885 | 0.002 -> 0.136 | worse |
| AP-aggregate | 0.197 -> 0.938 | 0.142 -> 0.118 | worse |
| PO | 0.421 -> 0.873 | 0.117 -> 0.155 | better |
| PO-index | 0.260 -> 0.647 | 0.125 -> 0.177 | better |
| JOB | 0.014 -> 0.079 | 0.087 -> 0.234 | better |
| JOB-complex | 0.015 -> 0.089 | 0.111 -> 0.258 | better |

AP became responsive but ranked access paths worse. Conversely, the join and physical-operator
benchmarks improved despite larger curve residuals. JOB/JOB-complex Index Scans remained flat, but
their plateau moved from about 772/777 ms to about 137/137 ms. The gains therefore came from changed
relative scales and a few tail flips, not generally better subplan calibration.

## Step 3 - whether the cause moved

There was no intervention and no named Step-3 cause. Nevertheless, the counterfactuals show that
the unchanged training process produced a substantially different learned function:

| IMDB-complex counterfactual | reference | run | truth / desired behaviour |
|---|---:|---:|---|
| Seq Scan table-size elasticity | 0.0002 | 0.381 | 0.587 |
| Index Scan root-card elasticity, all | -0.0004 | 0.184 | 0.245 |
| Index Scan root-card elasticity, lookup | -0.0011 | 0.054 | 0.432 |
| Index Only Scan root-card elasticity, all | 0.000 | 0.257 | 0.510 |
| Index Only Scan root-card elasticity, lookup | 0.000 | 0.021 | 0.390 |
| propagated leaf-card elasticity, Hash Join | 0.199 | 0.262 | 0.160 |
| output-column n_distinct x10 violation share | 34.8% | 63.9% | approximately 0% |
| root-card x10 monotonicity violation share | 19.5% | 1.5% | lower is better |
| table-size x10 monotonicity violation share | 12.7% | 4.3% | lower is better |
| wrap-in-aggregate effect | 0.0178 dex | 0.0314 dex | 0.0070 dex |

Scan table/cardinality response and monotonicity improved, but lookup scans remained largely blind,
Hash Join over-response increased, spurious output-column sensitivity nearly doubled, and the
aggregate wrapper effect moved away from truth. With no model change and no preregistered cause,
these mixed movements cannot causally confirm the near-identical score.

## Explanation

This is a second draw of the baseline training/checkpoint process, shortened to the proxy tier. It
escaped the historical model's approximately 759 ms floor and learned stronger table-size and
cardinality responses. That altered rankings enough to remove expensive PO-index and loop-vs-hash
mistakes, but it also greatly increased access-path regret and introduced one dominant JOB-light
tail regression. The improvements and regressions nearly cancel in the geometric mean.

Because the hypothesis is a human-written reference measurement rather than an intervention, it has
no predicted framework quantities and names no causal mechanism. The score match alone is therefore
**inconclusive**, not confirmed. This run remains the appropriate empirical comparator for the
seed-9, 40-epoch round-1 proxies, but it is not a behaviourally faithful replacement for the
historical reference.

## Framework value

The score alone says the proxy reproduced the reference almost exactly. Subplex showed the opposite
at the mechanism level: the prediction floor moved from about 759 to 138 ms, scan elasticities
reappeared, per-benchmark tail errors traded off, and AP got worse while PO/JOB improved. It also
showed why more wrong JOB picks could still save runtime and why the same wrong-pick count on
JOB-light could hide an 81.06 s regression.

Subplex still cannot attribute each changed decisive-plan ranking to one counterfactual input, and
the baseline hypothesis provides no preregistered quantities against which to judge those movements.
The paired decisive-plan counterfactual attribution needed for the first limitation is already
proposed in `SUBPLEX_FEEDBACK.md` under the e001 analysis; no duplicate proposal was added.
