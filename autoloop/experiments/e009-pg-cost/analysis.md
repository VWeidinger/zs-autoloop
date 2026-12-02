# e009-pg-cost: analysis

## Verdict

**Refuted as a causal hypothesis; the nominal score gain is inconclusive.** The killed checkpoint won
6 benchmarks and lost 1 against the pp3 reference, but it ignored `pg_cost`, retained the PO-index
plateau, missed the PO-index ratio target, and worsened PO-index versus the seed-9 proxy comparator.

## Step 1 - where selection changed

The prediction used e000 as its seed-9 before value. PO-index wrong picks fell 51 -> 37, meeting the
<45 target. The two e000-leading operator-pair losses also met the stated <20 s target: Hash Join vs
Index Nested Loop fell 18.48 -> 14.40 s and Merge Join vs Hash Join fell 9.69 -> 2.70 s, a combined
28.17 -> 17.10 s. However, this did not reduce PO-index runtime: its ratio worsened 1.222 -> 1.325,
missing the <1.18 prediction. A new `Simple Aggregate vs Simple Aggregate` mode lost 61.62 s, so the
current two largest pair losses total 76.02 s, above the >32 s refutation threshold if "top-two" is
re-ranked after the change rather than holding the forecast's two pairs fixed.

The diagnosis moved from 20 optimal-overestimated / 19 selected-underestimated / 12 too-close picks
in e000 to 23 / 5 / 9 in e009. Median selected/optimal subtree error moved -0.391/-0.024 to
-0.209/+0.131 dex: the original underestimation mode shrank, but overestimation of the optimal plan
became dominant. Against the historical reference, 46 statements improved by 42.20 s, 17 worsened
by 31.86 s, and 37 were unchanged (10.34 s net saved); steps 83 and 80 alone added 11.38 and
10.99 s and account for most of the remaining PO-index loss.

## Step 2 - how the model's behaviour changed

The PO-index low-runtime slope fell from 0.05 to 0.01 instead of exceeding 0.15, crossing the <0.08
refutation threshold. The plateau was unchanged in extent: 0.093--190 ms at about 151 ms became
0.129--192 ms at about 113 ms. Low-runtime overprediction eased only from 29.1x to 23.5x. Thus the
feature shifted the plateau's level but did not separate the operator alternatives along runtime.

## Step 3 - whether the cause moved

It did not act through the named cause. On the matched complex-workload counterfactual, pg-cost
causal elasticity moved from 0 to **0.000006** for Index Scan (truth 0.495) and from 0 to **0.016**
for Index Nested Loop (truth 0.759). Both miss the >0.30/>0.40 prediction and cross the "both <0.10"
refutation threshold. Although the feature was present, the trained model effectively ignored it;
the Step-1 pair gains therefore cannot be attributed to learned PostgreSQL-cost sensitivity.

## Explanation

Adding a signal is insufficient under root-only QLoss when training does not force the network to
use it. Near-zero pg-cost elasticity left the low-runtime plateau intact, so the model did not acquire
the proposed optimizer-informed separation. The old Hash/INL and Merge/Hash losses happened to
fall, but a larger same-root aggregate failure appeared and PO-index regressed 8.4% from e000.

The epoch-20 gate observed JOB-mean 3.288 above its 2.975 threshold after train-loss and validation
q50 gates passed. Full-candidate subplex gives the same checkpoint mean, 3.289, versus 3.231 for
e000. Together with the failed causal thresholds and missed PO-index target, this makes the kill a
correct rejection of the stated idea rather than a gate failure.

| benchmark | reference | e000 | e009 checkpoint | vs reference |
|---|---:|---:|---:|---|
| JOB-light | 1.077 | 1.160 | 1.100 | worse |
| JOB | 2.354 | 2.065 | 2.044 | better |
| JOB-complex | 6.931 | 6.469 | 6.723 | better |
| Access path | 1.507 | 1.728 | 1.134 | better |
| Access path + aggregate | 1.473 | 1.642 | 1.068 | better |
| Physical operator | 1.186 | 1.158 | 1.075 | better |
| Physical operator + index | 1.367 | 1.222 | 1.325 | better |

The nominal geometric-mean score is 1.593 versus 1.808 reference and 1.804 e000, but the run was
killed and the gain occurred without the predicted framework change, so it is inconclusive rather
than confirmed. Best-checkpoint IMDB `workload_200k_s1` q50 is 1.195 versus 1.251 reference, below
the 1.751 guard; the final in-flight evaluation was also below the guard.

## Framework value

The score alone would call this the strongest checkpoint so far. Subplex showed why that conclusion
is unsafe: the added input had essentially zero causal elasticity, the targeted curve stayed flat,
PO-index worsened against the like-for-like seed-9 proxy, and a new aggregate-root regret mode hid
behind fewer wrong picks. It also showed that the apparent score gain came mainly from AP/AP-aggregate
and not from the proposed PO-index mechanism. Subplex supplied every prespecified quantity; no new
framework output was needed for this verdict.
