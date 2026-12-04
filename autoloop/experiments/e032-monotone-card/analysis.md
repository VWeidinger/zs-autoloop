# e032-monotone-card: analysis

## Verdict

**Inconclusive.** The seed-9 proxy improved score 1.808 -> 1.618 (-10.5%) and won/lost
5/2 benchmarks against the reference. The constraint enforced non-negative card response and
partly raised lookup-card elasticity, but the registered JOB-complex Index-Scan curve crossed both
refutation lines and JOB loop-vs-Hash loss missed its target. IMDB-200k q50 was 1.586 and passes
the 1.751 guard.

| predicted quantity | before | after | prediction | result |
|---|---:|---:|---:|---|
| JOB / JOB-cx loop-vs-Hash lost s | 119.19 / 224.94 | 122.11 / 173.87 | <100 / <190; refuted >150 / >270 | JOB miss; JOB-cx pass |
| JOB-cx Index-Scan slope / long bias | -0.0025 / 4.80x under | -0.0019 / 11.16x under | >0.20 / <3.5x; refuted <0.05 / >5.5x | both refuted |
| lookup Index / Index-Only card elasticity | 0.054 / 0.021 | 0.113 / 0.121 | 0.15--0.65 / 0.12--0.60; refuted either <0.05 or >0.9 | Index miss; Index-Only pass |
| score / IMDB-200k q50 | 1.808 / 1.251 | 1.618 / 1.586 | <1.72 / <1.751; refuted >2.0 / >1.751 | both pass |

## Step 1 - where selection changed

Against the fixed Zero-Shot pg-opt reference:

| benchmark | reference ratio | e032 ratio | relative | verdict |
|---|---:|---:|---:|---|
| AP | 1.5067 | 1.1181 | -25.8% | better |
| AP-aggregate | 1.4728 | 1.0616 | -27.9% | better |
| PO | 1.1858 | 1.0354 | -12.7% | better |
| PO-index | 1.3668 | 1.1656 | -14.7% | better |
| JOB-light | 1.0766 | 1.2157 | +12.9% | worse |
| JOB | 2.3526 | 2.5716 | +9.3% | worse |
| JOB-complex | 6.9280 | 6.4897 | -6.3% | better |

JOB wrong picks rose 82 -> 90. The registered loop-vs-Hash pairs changed from 33 to 31
picks and lost 119.19 -> 122.11 s, missing the <100 s target. There were 29 better flips
saving 68.23 s and 40 worse flips adding 102.12 s, for +33.89 s net. The decisive-node
>10x-card-error share fell 75.6% -> 70.0%, but the remaining wrong-card alternatives were not
ranked better.

JOB-complex wrong picks rose 21 -> 24, yet loop-vs-Hash loss fell 224.94 -> 173.87 s and
passed the <190 s target. Seven better flips saved 145.89 s while nine worse flips added
121.98 s, for -23.92 s net. Statement 1 alone saved 70.30 s and statement 28 added 39.14 s;
the >10x-card-error share rose 90.5% -> 91.7%. This is a favorable tail reshuffle, not a
uniform correction of wrong-card picks.

Most of the aggregate gain came outside the named target. AP/AP-aggregate wrong picks fell
95/86 -> 82/53 and saved 110.41/137.04 s versus the reference. AP's decisive error reversed:
the reference lost 138.06 s choosing Index over Seq Scan, whereas all 82 e032 mistakes chose
Seq over Index Scan and lost 33.54 s. PO/PO-index wrong picks fell 35/64 -> 30/45; PO-index
Merge-vs-Hash loss fell 47.40 -> 1.14 s, although a new Hash-vs-Index-Nested-Loop loss cost
30.29 s. JOB-light moved oppositely, adding 134.61 s over its flips, including 112.08 s on
Hash-Join-vs-Hash-Join decisive nodes.

## Step 2 - how the model's behaviour changed

The registered same-seed e000 JOB-complex Index-Scan curve was already flat: its fitted slope
was -0.0025 over 0.024--34,368 ms, predictions sat near 136 ms, and long scans were 4.80x
underpredicted. E032 did not restore the target slope. It remained -0.0019 over the same 6.2
decades, while the plateau fell to 51.5 ms and long-scan underprediction worsened to 11.16x.
Both the <0.05 slope and >5.5x bias refutation conditions hold.

The collapse became more concentrated: the Index-Scan mass point grew from 35.6% near 129 ms
to 65.8% near 51.3 ms. JOB showed the same side effect, moving from a 136-ms plateau and 4.36x
long bias to a 51.7-ms plateau and 6.69x long bias. The positive card path therefore did not
translate into runtime-aligned scan response at the failing benchmark nodes, consistent with
the missed JOB target and the tail-only JOB-complex improvement.

## Step 3 - whether the cause moved

The named card-response cause moved partially. Lookup Index-Scan est-card elasticity rose
0.0544 -> 0.1131 against 0.4318 truth, but missed the 0.15 lower target. Lookup Index-Only
Scan rose 0.0211 -> 0.1212 against 0.3904 truth and narrowly entered its 0.12--0.60 target.
Both remain classified as under-reaction.

The architectural constraint itself worked: for a 10x root-card intervention, violation share
fell from 1.51% -> 0 over all operators, 2.00% -> 0 for Index Scan, and 1.83% -> 0 for
Index-Only Scan. However, exact-input model q50 worsened 2.256 -> 3.776 while the leave-one-out
oracle stayed 1.100; q90 changed 3,624.5 -> 3,252.2. Broad `est_card` response rose
0.397 -> 0.466 dex/SD but remains ignored against 1.159 in runtime. Thus the model became
monotone without learning a sufficiently calibrated lookup response from the information it has.

The missing-input picture did not supply an alternative causal explanation. The same 601/1,713
feature-identical groups span at least 3x runtime. JIT remained a regime marker with
runtime-at-risk 0.1550 -> 0.1522 (`jit_total_ms` 0.1013 -> 0.0985), while the derivable
hash-spill gap increased 0.0470 -> 0.0671. Counterfactual, missing-feature, decoded-input,
shape, and watchlist outputs completed without a model-code failure.

## Explanation

Routing cards through a positive head did act on one part of the named cause: it eliminated
negative root-card responses and increased both lookup elasticities. The response remained too
small and heterogeneous to align predictions with true lookup runtime, however. With PostgreSQL
cardinality errors still present at 70--92% of decisive JOB nodes, monotonic response to the
wrong estimate cannot by itself recover the correct runtime ordering. The lower 51-ms mass made
the actual-runtime curve and long-scan bias worse.

The score gain therefore did not arise through the full cause predicted in Step 3. The summed
head also contains a learned per-operator bias, so it supplies an operator-count/readout path even
when card slopes are ineffective. The large AP/PO gains, where decisive card errors are rare,
and the reversed AP error direction are consistent with that structural side effect. Because the
registered scan behavior is refuted despite a >10% score gain, this is not a confirmed card fix.
It merits a second seed only as a broad AP/PO selection candidate; promotion as a cardinality
solution requires the scan slope and lookup elasticity targets to replicate.

## Framework value

The score alone would rank e032 alongside the strongest structural proxies. Subplex showed that
the hard monotonic guarantee really held and one elasticity entered its target, while also showing
that the benchmark curve became flatter, its long bias more than doubled, and the JOB-complex
gain came from a few favorable flips. It separated an architectural invariant from useful runtime
calibration and exposed an AP/PO side effect that dominates the score.

The framework cannot decompose the prediction or decisive rank margin into the base decoder,
per-operator head bias, and card-slope terms, so it cannot directly verify that the AP/PO gains
come from the operator intercept rather than another correlated change. A component-ablation and
decisive-margin proposal is recorded in `autoloop/SUBPLEX_FEEDBACK.md`.
