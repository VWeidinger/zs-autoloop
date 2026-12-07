# e021-operator-sum: analysis

## Verdict

Confirmed as a seed-9 proxy, pending replication: the score improved 1.808 -> 1.619 (-10.4%) with
6 better / 1 worse benchmarks, and the positive operator sum removed the floor and structural
inversions through the preregistered mechanism. The PO-index regret target narrowly missed (41.63 s
versus <40 s), and JOB-complex worsened, so this is not yet a promotion result.
IMDB-200k q50 improved 1.251 -> 1.242, below the 1.751 guard.

## Step 1 - where selection changed

Against the fixed Zero-Shot pg-opt reference:

| benchmark | reference ratio | e021 ratio | relative | verdict |
|---|---:|---:|---:|---|
| AP | 1.5067 | 1.0662 | -29.2% | better |
| AP-aggregate | 1.4728 | 1.1130 | -24.4% | better |
| PO | 1.1858 | 1.0924 | -7.9% | better |
| PO-index | 1.3668 | 1.3118 | -4.0% | better |
| JOB-light | 1.0766 | 1.0540 | -2.1% | better |
| JOB | 2.3526 | 2.2107 | -6.0% | better |
| JOB-complex | 6.9280 | 7.3714 | +6.4% | worse |

The preregistered AP Index-Scan-vs-Seq-Scan loss fell 138.06 -> 10.74 s, well below the
<100 s target; AP wrong picks fell 95 -> 53. There were 73 better and 31 worse statement flips,
for -125.15 s net selected runtime. The PO-index Merge-Join-vs-Hash-Join loss moved only
47.40 -> 41.63 s, missing the <40 s target but staying below the >55 s refutation line; wrong picks
fell 64 -> 53 and 21 better versus 13 worse flips saved 13.45 s.

The main side effect was JOB-complex: wrong picks rose 21 -> 24, nine worsened versus four improved
flips added 23.85 s, and loop-vs-Hash loss rose 224.94 -> 235.92 s. Five other benchmarks improved,
but the AP tail reduction supplied most of the total runtime gain.

## Step 2 - how the model's behaviour changed

AP's all-operator 741-ms mass fell 71.1% -> 4.7%, passing the <20% target. Its fitted slope changed
0.001 -> 0.937, replacing a 756-ms plateau over 86--24,644 ms with a near-proportional response;
the former 4.2x long-runtime underprediction is no longer an ACT finding. The cost was more local
scatter: curve L1 rose 0.002 -> 0.112 dex.

PO-index's dominant mass fell 25.0% at 741 ms -> 5.6% at 537 ms, passing the intended <15%
floor-mass target. The flat region formerly extended to 733 ms with slope approximately zero; after
the change it ends at 78.8 ms, with slope 0.30 below and 0.92 above that point. This large shape
correction produced only a modest Merge-vs-Hash regret gain, which explains the missed step-1 target.

On complex subplans the global 741-ms mass fell 31.8% -> 4.7% at 8.1 ms and the high-runtime slope
became 0.98, but curve L1 worsened 0.147 -> 0.303 dex. JOB-complex Index Scans gained slope
0.000 -> 0.188 while their curve L1 worsened 0.114 -> 0.458 dex: the readout restored dynamic range
without calibrating the cardinality-error tails that decide complex joins.

## Step 3 - whether the cause moved

The Seq-Scan table-size causal elasticity moved from 0.0002 (the hypothesis rounded the prior value
to 0.002) to 0.534, passing the >0.20 target and closely tracking the 0.587 truth. This is the direct
response expected when positive node contributions prevent the root decoder from cancelling scan
work.

The hypothesis used the reference's standard-200k global strong-edge-inversion rate of 4.1%, but the
per-run harness did not emit the same tree-coherence statistic. A CPU-only subplex coherence pass on
the available complex annotations gave the comparable reference/run change 4.6% -> 0.0%, passing
the <2% target. Negative implied self cost likewise fell from 49.4% on reference complex (45.9% on
standard 200k) to 0.25%. The counterfactual Merge-Join probe independently found zero strong
inversions after the change. Thus the score gain did act through the named structural cause.

The input-gap evidence also points to better use of unchanged inputs, not new information. Against
same-seed e000, exact-input model q50/q90 improved 2.256/3,624.5 -> 2.127/242.8 while the leave-one-out
oracle stayed 1.100/10.185. Considerable model-use headroom remains. The missing-feature headroom was
unchanged at 601/1,713 indistinguishable groups carrying 22.9% of runtime; JIT remained a regime
marker with runtime-at-risk 0.1550 -> 0.1545. All recorded gap and input-gap stages succeeded.

The structural constraint also over-reacted in lookup contexts: Index-Scan table-size elasticity
moved 0.046 -> 0.915 against 0.160 true, and Index-Only Scan lookup elasticity moved 0.007 -> 1.006
against 0.129. This is consistent with the remaining/worsened complex loop tails despite the desired
standalone Seq-Scan response.

## Explanation

The operator-sum readout did what was intended. Positive per-node contributions made subtree costs
almost coherent, restored scan-size response, removed the 741-ms plateau, and sharply reduced costly
AP mis-rankings without adding inputs or training data. The score improvement is therefore explained
by steps 1--3 rather than being an unexplained seed effect.

The constraint is not sufficient for complex join order. It spreads predictions much more widely,
but lookup table-size response overshoots and PostgreSQL cardinality errors still govern loop-vs-Hash
tails. This produces worse curve calibration and a JOB-complex loss even while six aggregate ratios
improve. Since the proxy beats e000 by more than 5%, it needs a seed-10 replication before anything
builds on it.

## Framework value

The score alone says 6/1 and would suggest an uncomplicated success. Subplex showed the actual chain:
structural incoherence and a flat AP curve -> positive operator contributions -> zero strong
inversions, 0.534 scan-size elasticity and disappearance of the floor -> 245.07 s less AP/AP-aggregate
selected runtime. It also exposed the limitation: global curve calibration worsened and lookup
elasticities overshot, matching the JOB-complex tail loss.

The framework fell short because the automatic per-run stages did not reproduce the global
tree-coherence quantities used in the hypothesis, and only complex-workload annotations were
available for a CPU recomputation rather than the exact standard-200k set. A proposal to emit
negative-self-cost and strong-inversion summaries for every external run is recorded in
`autoloop/SUBPLEX_FEEDBACK.md`.
