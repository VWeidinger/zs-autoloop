# e028-startup-per-loop: analysis

## Verdict

**Inconclusive.** The seed-9 proxy scored 1.704 versus 1.804 for e000 and 1.808 for the
fixed reference, with 4 better / 1 same / 2 worse benchmarks against the reference. The
JIT-decisive regret slice improved, but the predicted mechanism did not: the matched tiny-JIT
estimate reached only 143.78 ms, the INL-context response moved by only 0.008 dex, and
`jit_paid_here` risk/effect slightly worsened. IMDB-200k q50 was 1.278, below e000's 1.303 and
the 1.751 guard.

| predicted quantity | before (e000) | after | prediction | result |
|---|---:|---:|---:|---|
| JIT-paying decisive-subtree lost s, either side | 177.71 | 142.12 | >15% lower | passed (-20.0%) |
| matched complex tiny-JIT scan/Hash estimate / actual | 134.95 / 222.79 ms | 143.78 / 222.79 ms | estimate >180 ms; refuted <140 ms | missed; narrow refutation line not crossed |
| matched complex INL-context model coefficient | -0.031 dex | -0.023 dex | move >0.05 dex | missed (+0.008 dex) |
| `jit_paid_here` runtime-at-risk / error effect | 0.03968 / 1.768x | 0.04078 / 1.800x | <0.032 / <1.55x | both miss; slightly worse |
| score / IMDB-200k q50 | 1.804 / 1.303 | 1.704 / 1.278 | <1.78 / <1.751 | both pass |

The registered step-1 slice was not emitted by subplex. The uniform raw-plan join used here gives
177.71 s for e000, whereas the earlier e027 analysis recorded 185.65 s from its custom join. This
method sensitivity does not change the threshold verdict: 142.12 s is more than 15% below either
baseline. All automated counterfactual, gap, and input-gap stages succeeded.

## Step 1 - where selection changed

| benchmark | reference | e000 | e028 | versus reference |
|---|---:|---:|---:|---|
| JOB-light | 1.0766 | 1.1603 | 1.0758 | same |
| JOB | 2.3526 | 2.0648 | 2.0928 | better |
| JOB-complex | 6.9280 | 6.4691 | 9.0466 | worse |
| AP | 1.5067 | 1.7277 | 1.1488 | better |
| AP-aggregate | 1.4728 | 1.6423 | 1.0991 | better |
| PO | 1.1858 | 1.1583 | 1.0995 | better |
| PO-index | 1.3668 | 1.2221 | 1.4731 | worse |

The raw-plan slice marks a wrong pick when either decisive subtree contains the leaf satisfying
subplex's `jit_paid_here` rule. Lost time fell 177.71 -> 142.12 s, passing the registered 15%
target. The gain was not broad: JOB-complex stayed at 22.16 s, while PO/PO-index rose
12.94 -> 16.12 s and 9.78 -> 18.13 s. AP/AP-aggregate fell 34.38/35.01 -> 12.16/7.25 s and
JOB-light fell 38.35 -> 29.58 s.

Across all picks, wrong choices changed from 50/90/21 on JOB-light/JOB/JOB-complex to
50/82/27, and from 131/147/49/51 on AP/AP-aggregate/PO/PO-index to 93/86/27/58. AP
Index-Scan-vs-Seq-Scan loss collapsed 206.39 -> 32.03 s, but JOB-complex loop-vs-Hash loss
rose 182.19 -> 332.41 s and PO-index Merge-vs-Hash loss rose 9.69 -> 42.09 s. The auxiliary
target therefore changed selection margins strongly but inconsistently.

## Step 2 - how the model's behaviour changed

The exact registered 8,878-node standard-200k 138/442-ms slice has no per-run annotation. On the
same 361-node complex-workload proxy used for e027--JIT-present Scan/Hash nodes with `pg_cost <= 1`
and actual time at least 100 ms--the median estimate rose only 134.95 -> 143.78 ms against
222.79 ms actual. It missed the >180-ms prediction, although it narrowly cleared the <140-ms
refutation boundary.

A matched complex-workload regression controlling Index-Scan table, estimated card, cost, loops,
and width gave an INL-context coefficient of -0.031 -> -0.023 dex in the model, a +0.008-dex
movement rather than >0.05 dex. This is a proxy for the unavailable standard-200k +0.18-dex
actual context slice, not a claim that the two datasets have the same effect size.

The full curve shows a global shift rather than localisation. Its low-runtime plateau moved from
about 138 ms through 99.7 ms to 148 ms through 126 ms, and curve residual worsened 0.219 ->
0.232 dex. More importantly, e028 put Index Scans from 1,915 to 24,594 ms on a roughly 4,393-ms
plateau: this overpredicts many cheap scans and explains the AP gains, but compresses long scans
and is consistent with the JOB-complex and PO-index regressions.

## Step 3 - whether the cause moved

The named cause did not move in the predicted direction. In `feature_gap.csv`, `jit_paid_here`
runtime-at-risk changed 0.039676 -> 0.040782 and its residual effect 1.768x -> 1.800x, missing
the <0.032/<1.55x targets. The verdict remains `derivable`: the existing node/query features
identify where JIT is paid, but the total-time prediction still leaves the same local residual.

The wider JIT gap also stayed. `jit_present` risk/effect changed 0.15505/2.553x ->
0.15170/2.502x and `jit_total_ms` 0.10132/2.356x -> 0.09910/2.313x, small movements that do
not localise compilation. In `input_gap.txt`, `jit_total_ms` and `jit_functions` still vary in
0.817 and 0.800 of exact-input groups. Exact-input model q50 worsened 2.256 -> 2.290 while the
oracle stayed 1.100, locating the remaining failure in model use rather than input resolution.

## Explanation

Per-loop startup supervision through 100 loops did not act through the proposed
JIT-localisation cause. It changed enough margins to reduce the JIT-marked decisive regret and
the score, but the paying-node residual, tiny-JIT estimate, and matched INL-context response did
not move as predicted. The score gain is therefore inconclusive, not confirmed.

The most plausible observed route is a broad scan recalibration: e028 strongly raised many scan
predictions, cutting costly AP Index-vs-Seq mistakes and improving PO, while creating a flat
4.4-second Index-Scan band that worsened loop alternatives in JOB-complex and Merge-vs-Hash
choices in PO-index. Per-loop labels avoid e027's aggregate regression (1.848 -> 1.704), but they
do not establish useful startup localisation. Do not promote or combine this head without a
second seed and direct evidence that the auxiliary prediction itself learns the paying-node label.

## Framework value

The score alone suggests a just-over-noise 5.6% gain. Subplex showed that the gain came with a
specific AP/JOB-complex trade-off and did not follow the registered causal chain: local JIT risk
worsened, the tiny-scan response moved only 8.83 ms, and the new long-Index-Scan plateau exposed
a global side effect of the auxiliary task. It also showed the input oracle remained fixed while
model q50 worsened, ruling out improved input resolution.

The framework fell short in three related places: it does not emit JIT flags on decisive benchmark
subtrees, it lacks a per-run standard-200k JIT curve, and it does not export auxiliary-head
predictions or loss quality. The first two were already proposed after e027; the auxiliary-head
proposal is recorded in `autoloop/SUBPLEX_FEEDBACK.md`.
