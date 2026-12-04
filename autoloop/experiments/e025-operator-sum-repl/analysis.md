# e025-operator-sum-repl: analysis

## Verdict

Confirmed for the main AP mechanism across seed 10: the score was 1.668 versus 1.619 on seed 9
and 1.808 for the baseline, with 4 better / 2 same / 1 worse benchmarks against the reference.
The preregistered AP loss, floor, slope and Seq-Scan elasticity targets all passed. However, lookup
Index-Scan elasticity reversed sign, so the readout's lookup response is not seed-stable.
IMDB-200k q50 was 1.213, below the 1.251 reference and 1.751 guard.

| preregistered quantity | reference | e021 seed 9 | e025 seed 10 | prediction | result |
|---|---:|---:|---:|---:|---|
| AP Index-vs-Seq lost seconds | 138.06 | 10.74 | 20.82 | <50 | pass |
| AP dominant mass | 71.1% at 741 ms | 4.7% at 741 ms | 4.3% at 282 ms; 741-ms mass absent | <15% | pass |
| AP slope | 0.001 | 0.937 | 0.87 | >0.50 | pass |
| Seq-Scan table-size elasticity | 0.0002 | 0.534 | 0.329 | 0.25--0.80 | pass |
| lookup Index-Scan table-size elasticity | 0.046 | 0.915 | -0.138 | <1.20 | numeric bound passes; sign fails to replicate |
| score / IMDB q50 | 1.808 / 1.251 | 1.619 / 1.242 | 1.668 / 1.213 | <1.72 / <1.751 | pass |

All recorded gap and input-gap stages succeeded.

## Step 1 - where selection changed

| benchmark | reference ratio | e025 ratio | relative | verdict |
|---|---:|---:|---:|---|
| AP | 1.5067 | 1.1349 | -24.7% | better |
| AP-aggregate | 1.4728 | 1.1435 | -22.4% | better |
| PO | 1.1858 | 1.1318 | -4.6% | better |
| PO-index | 1.3668 | 1.3686 | +0.1% | same |
| JOB-light | 1.0766 | 1.0314 | -4.2% | better |
| JOB | 2.3526 | 2.3509 | -0.1% | same |
| JOB-complex | 6.9280 | 7.3675 | +6.3% | worse |

AP Index-Scan-vs-Seq-Scan loss fell 138.06 -> 20.82 s, passing <50 s, and wrong picks fell
95 -> 88. Against the reference, 84 statements improved and 77 worsened; the improvements saved
141.25 s, the regressions cost 35.60 s, and net selected runtime fell 105.65 s. Seed 9 was stronger
on hit rate (53 wrong picks) and net runtime (-125.15 s), but both seeds remove the costly AP tail.

The JOB-complex ratio remained worse than reference, although selected loop-vs-Hash loss was
224.94 s reference / 235.92 s seed 9 / 219.14 s seed 10. Seed 10 instead lost 97.42 s on
Nested-Loop-vs-Index-Nested-Loop choices. PO-index Merge-vs-Hash loss also regressed to 52.56 s
from 47.40 s reference and 41.63 s seed 9. Thus AP/AP-aggregate supplied the reproducible gain,
while join/operator margins remained unstable.

## Step 2 - how the model's behaviour changed

The AP 741-ms mass disappeared: the largest remaining mass was 4.3% at 282 ms, versus 71.1% at
741 ms for the reference and 4.7% at 741 ms for seed 9. The fitted slope was 0.87 versus 0.001
reference and 0.94 seed 9, passing the >0.50 target. The reference's 756-ms plateau over
86--24,644 ms and 4.2x long-runtime underprediction are no longer ACT findings.

Dynamic range again cost calibration. AP curve L1 was 0.132 dex versus 0.002 reference and 0.112
seed 9. On complex subplans it was 0.320 dex versus 0.147 reference and 0.303 seed 9; the curve is
flat only to 25.1 ms and then has slope 1.01, rather than the reference floor to 669 ms. The
readout reproducibly removes global flattening, but the seed-10 curve is slightly noisier.

## Step 3 - whether the cause moved

Seq-Scan table-size causal elasticity moved 0.0002 reference -> 0.534 seed 9 -> 0.329 seed 10,
within the registered 0.25--0.80 range and toward the 0.587 truth. The Merge-Join probe retained
zero strong inversions. Together with the floor removal, this confirms that positive per-node costs
acted through the named structural use-of-inputs cause rather than an unrelated score fluctuation.

The lookup response did not replicate. Index-Scan table-size elasticity moved 0.046 reference ->
0.915 seed 9 -> -0.138 seed 10, versus 0.160 truth. The registered upper bound (<1.20) passes, but
seed 10 uses table size with the wrong sign. This helps explain why the architecture consistently
fixes standalone AP while its JOB/PO margins vary.

The unchanged-input diagnosis is reinforced by `input_gap`: exact-input model q50 improved from
2.256 on e000 and 2.127 on seed 9 to 1.812, while the oracle stayed 1.100. Q90 was 405.5, much
better than e000's 3,624.5 but worse than seed 9's 242.8. JIT remained a regime marker, with
`jit_present` runtime-at-risk 0.1550 e000 / 0.1545 seed 9 / 0.1490 seed 10. No new input explains
the gain; the positive readout changed how existing inputs are converted into plan costs.

## Explanation

The operator-sum change replicated its intended causal chain: positive node contributions restored
scan-size response, removed the AP floor, and reduced costly Index-vs-Seq mistakes. The score gain is
therefore confirmed through steps 1--3, and the two seeds both beat the baseline by more than 5%.

It is not a complete solution. Positive summation guarantees additive costs but does not calibrate
each operator's response. Seed 9 over-reacted positively to lookup table size; seed 10 learned the
wrong sign. Complex curve error, PO-index Merge-vs-Hash loss and JOB-complex selection therefore
remain worse than or equal to the reference even though standalone scan ranking improves.

## Framework value

The score alone would show a second improvement but not what replicated. Subplex showed that the
stable result is specifically the AP structural chain: 71.1% floor mass -> 4.3%, slope 0.001 ->
0.87, Seq elasticity 0.0002 -> 0.329, and Index-vs-Seq loss 138.06 -> 20.82 s. It also exposed a
seed-dependent lookup sign reversal and located the residual losses in different decisive pairs,
preventing the architecture from being treated as uniformly calibrated.

No preregistered artifact was missing. The remaining framework limitation is component attribution:
whole-model elasticities cannot show which learned operator contribution caused the seed-10 lookup
sign reversal. A per-node contribution and margin-ablation proposal is recorded in
`autoloop/SUBPLEX_FEEDBACK.md`.
