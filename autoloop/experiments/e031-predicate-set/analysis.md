# e031-predicate-set: analysis

## Verdict

**Inconclusive.** The seed-9 proxy improved score 1.808 -> 1.700 (-6.0%) and won/lost 4/3
benchmarks against the reference, but the predicted wrong-card lookup mechanism did not improve:
JOB-complex loop-vs-Hash regret crossed the refutation line, both long-Index-Scan bias targets
missed, and lookup est-card elasticity moved away from truth. IMDB-200k q50 improved
1.251 -> 1.226 and passes the 1.751 guard.

| predicted quantity | before | after | prediction | result |
|---|---:|---:|---:|---|
| JOB / JOB-cx loop-vs-Hash lost s | 119.19 / 224.94 | 85.02 / 297.58 | <110 / <205; refuted >150 / >270 | JOB pass; JOB-cx refuted |
| JOB / JOB-cx long Index-Scan bias | 4.4x / 4.8x under | 5.3x / 4.9x under | both <4.0x; refuted if either >5.5x | both miss |
| exact-input model q50 | 2.256 | 2.161 | <2.10; refuted >3.0 | miss |
| lookup Index-Scan est-card elasticity | 0.054 | 0.035 | >0.08; refuted approximately 0 | miss, wrong direction |
| score / IMDB-200k q50 | 1.808 / 1.251 | 1.700 / 1.226 | <1.76 / <1.751 | both pass |

## Step 1 - where selection changed

Against the fixed Zero-Shot pg-opt reference:

| benchmark | reference ratio | e031 ratio | relative | verdict |
|---|---:|---:|---:|---|
| AP | 1.5067 | 1.0768 | -28.5% | better |
| AP-aggregate | 1.4728 | 1.0726 | -27.2% | better |
| PO | 1.1858 | 1.1558 | -2.5% | better |
| PO-index | 1.3668 | 1.4152 | +3.5% | worse |
| JOB-light | 1.0766 | 1.2067 | +12.1% | worse |
| JOB | 2.3526 | 1.9702 | -16.3% | better |
| JOB-complex | 6.9280 | 9.1541 | +32.1% | worse |

On JOB, wrong picks fell 82 -> 78 and loop-vs-Hash loss fell 119.19 -> 85.02 s, passing
the <110 s target. Index-Nested-Loop-vs-Hash contributed 69.67 -> 53.14 s and
Nested-Loop-vs-Hash 49.52 -> 31.88 s. There were 39 better and 30 worse statement flips,
for -59.55 s net selected runtime. The decisive-node >10x-card-error share stayed high at
75.6% -> 74.4%.

JOB-complex moved oppositely: wrong picks rose 21 -> 26 and loop-vs-Hash loss rose
224.94 -> 297.58 s, beyond the >270 s refutation line. Index-Nested-Loop-vs-Hash alone rose
123.75 -> 215.54 s. Three better flips saved 23.51 s, while eight worse flips added 143.93 s,
for +120.42 s net; the >10x-card-error share rose 90.5% -> 92.3%. Thus the desired JOB gain
did not generalize to the harder wrong-card cases.

The largest positive side effect was AP: wrong picks fell 95 -> 72 and Index-Scan-vs-Seq-Scan
loss fell 138.06 -> 19.37 s. Its 71 better versus 48 worse flips saved 122.15 s net. AP and
AP-aggregate together, rather than a consistent JOB/JOB-complex lookup correction, supplied most
of the score gain.

## Step 2 - how the model's behaviour changed

The hypothesis's same-seed e000 JOB curve underpredicted long Index Scans by 4.4x over
271--9,687 ms. E031 worsened this to 5.3x over 356--9,687 ms; the fitted long-range slope remained
compressed at 0.18. JOB-complex likewise moved from 4.8x under over 275--17,998 ms to 4.9x under
over 297--17,998 ms. Its Index-Scan curve remains a six-decade plateau: 0.024--34,368 ms is
predicted near 124 ms with slope 0.04. Both <4.0x targets therefore miss, although neither bias
exceeds the preregistered 5.5x line.

The unexpected AP gain came through a different shape change. The reference AP curve was flat near
756 ms, with 71% of predictions near 741 ms and slope approximately zero. E031 instead has slopes
1.20 below and 0.91 above 386 ms, only 4% near its 977-ms mass, and a single-line slope of 0.97.
Predicate pooling therefore restored dynamic range for AP while leaving the registered long lookup
tails flat or worse.

## Step 3 - whether the cause moved

The named cause did not move as predicted. Lookup Index-Scan est-card causal elasticity fell
0.0544 -> 0.0352 against 0.4318 truth, changing the verdict from `under-reaction` to `ignored`.
Lookup Index-Only Scan elasticity also fell 0.0211 -> 0.00325 against 0.3904 truth. Pooling atomic
predicates therefore did not make wrong-card lookup costs more responsive.

The input-gap result shows a small general model-use gain but misses its target: exact-input model
q50 improved 2.256 -> 2.161 while the leave-one-out oracle stayed 1.100; q90 worsened
3,624.5 -> 4,433.7. More directly, the response to filter-column `n_distinct` was unchanged at
0.054 dex/SD versus 0.445 in actual runtime, and null-fraction response was 0.151 -> 0.150 versus
0.379. The representation change did not extract the intended filter-selectivity signal.

The missing-input picture was also essentially unchanged: 601/1,713 feature-identical groups still
span at least 3x and carry 22.9% of runtime. JIT remained a regime marker with runtime-at-risk
0.1550 -> 0.1544; `rows_removed_by_filter` remained a derivable modelling gap at
0.0224 -> 0.0214. Counterfactual, missing-feature, and decoded-input outputs all completed without
a model-code failure.

## Explanation

Set pooling changed predictions substantially, but not through the proposed fallback-selectivity
path. It restored a near-proportional AP curve and removed costly AP tails, which is enough for a
6.0% aggregate score gain. On the registered wrong-card lookup problem, however, filter-statistic
response stayed unchanged, lookup-card elasticity weakened, long-scan bias did not improve, and the
harder JOB-complex loop-vs-Hash tail became much worse. The JOB improvement is therefore a
benchmark-specific margin change rather than confirmation of better selectivity extraction.

The architecture remains promising only as an AP structural lead. It should not be promoted or used
as evidence that predicate sets fix cardinality-error robustness; a second seed is not warranted
unless a follow-up directly constrains or supervises predicate-statistic response.

## Framework value

The score alone shows a >5% gain and four benchmark wins. Subplex showed why that is not a confirmed
result: the gain is an AP plateau correction, while the preregistered JOB/JOB-complex mechanism has
unchanged filter-statistic response, weaker causal lookup elasticity, worse long-scan bias, and a
refuted JOB-complex regret. The framework also localized the asymmetry to costly statement flips
rather than median Q-error, which improved slightly.

The framework fell short of directly attributing the AP shape change to set routing. Its decoded-input
signature records predicate values but not the predicate graph/routing topology, and there is no
counterfactual that holds atomic predicates fixed while switching tree versus set aggregation. A
proposal for topology-aware predicate interventions and decisive-node margin reporting is recorded
in `autoloop/SUBPLEX_FEEDBACK.md`.
