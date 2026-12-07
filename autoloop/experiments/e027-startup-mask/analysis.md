# e027-startup-mask: analysis

## Verdict

**Refuted.** The seed-9 proxy scored 1.848 versus 1.804 for e000 and 1.808 for the fixed
reference, with 3 better / 1 same / 3 worse benchmarks against the reference. The registered
JIT-decisive regret increased, the matched tiny-JIT scan estimate stayed at the same floor, and
`jit_paid_here` risk/effect were unchanged. IMDB-200k q50 was 1.271, below e000's 1.303 and the
1.751 guard.

| predicted quantity | before (e000) | after | prediction | result |
|---|---:|---:|---:|---|
| JIT-paying decisive-subtree lost s, either side | 185.65 | 194.92 | >15% lower; refuted if no decrease | refuted (+5.0%) |
| selected-side JIT-paying decisive-subtree lost s | 80.58 | 89.37 | lower | worse (+10.9%) |
| matched complex tiny-JIT scan/Hash estimate / actual | 134.95 / 222.79 ms | 135.43 / 222.79 ms | estimate >180 ms; refuted <140 ms | refuted |
| `jit_paid_here` runtime-at-risk / error effect | 0.03968 / 1.768x | 0.03981 / 1.765x | <0.032 / <1.55x | both miss; effectively unchanged |
| score / IMDB-200k q50 | 1.804 / 1.303 | 1.848 / 1.271 | <1.78 / <1.751 | score miss; guard pass |

The exact preregistered standard-200k step-2 before-slice was approximately 138/442 ms. Per-run
subplex annotates only complex 200k at node level, so no exact standard-200k after-value exists;
the matched complex slice above uses JIT-present Scan/Hash nodes with `pg_cost <= 1` and actual
time at least 100 ms (n=361), which isolates the same approximately 135-ms floor. All automated
gap and input-gap stages succeeded.

## Step 1 - where selection changed

| benchmark | reference | e000 | e027 | versus reference |
|---|---:|---:|---:|---|
| AP | 1.5067 | 1.7277 | 1.6840 | worse |
| AP-aggregate | 1.4728 | 1.6423 | 1.6114 | worse |
| PO | 1.1858 | 1.1583 | 1.1334 | better |
| PO-index | 1.3668 | 1.2221 | 1.3899 | same |
| JOB-light | 1.0766 | 1.1603 | 1.0522 | better |
| JOB | 2.3526 | 2.0648 | 2.2042 | better |
| JOB-complex | 6.9280 | 6.4691 | 7.4310 | worse |

For the preregistered slice, raw benchmark plans were joined by SQL/hint and closest root time.
A decisive subtree was marked when its table set contained the leaf satisfying subplex's
`jit_paid_here` rule (leaf startup time at least the query's JIT total). Counting either selected
or optimal decisive subtree, lost time rose 185.65 -> 194.92 s instead of falling by 15%.
Selected-side-only regret likewise rose 80.58 -> 89.37 s. Either-side regret changed by benchmark:
JOB-light 38.35 -> 30.83, JOB 33.02 -> 25.84, JOB-complex 22.16 -> 46.86, AP 34.38 ->
29.89, AP-aggregate 35.02 -> 33.49, PO 12.94 -> 14.84, and PO-index 9.78 -> 13.19 s.
The JOB-complex and operator regressions outweighed the local gains.

More generally, wrong picks versus the reference changed from 50/82/21 on
JOB-light/JOB/JOB-complex to 45/84/24, and from 95/86/35/64 on
AP/AP-aggregate/PO/PO-index to 109/128/37/69. AP Index-Scan-vs-Seq-Scan loss was still
194.15 s versus 138.06 s reference (206.39 s in e000), while PO-index Merge-vs-Hash loss was
40.24 s versus 47.40 s reference. The auxiliary target changed margins, but not consistently in
JIT-paying decisions.

## Step 2 - how the model's behaviour changed

The matched complex tiny-JIT slice did not move: median estimate was 134.95 -> 135.43 ms for the
same 361 JIT-present Scan/Hash nodes, whose median actual time was 222.79 ms. It remains below the
registered 140-ms refutation threshold rather than rising above 180 ms. A broader `pg_cost <= 50`
JIT slice (n=2,096) moved only 369.03 -> 395.88 ms against 459.06 ms actual; that slice was already
above 180 ms before the change and therefore does not establish localisation.

The whole complex curve agrees with the direct slice. E000 was flat near 138 ms through 99.7 ms;
e027 is flat near 128--143 ms through 181 ms, with the dominant approximately 135-ms mass growing
from 3.9% to 10.3%. Seq Scans remain near 135 ms and their mass grows 11.6% -> 32.6%; Index Scans
remain near 128--155 ms through 376 ms. The startup head therefore did not lift the compressed
scan region and instead extended its plateau.

## Step 3 - whether the cause moved

The named cause did not move. In `feature_gap.csv`, `jit_paid_here` runtime-at-risk changed only
0.039676 -> 0.039806 and its residual effect 1.768x -> 1.765x. Both miss the predicted
<0.032/<1.55x values and are numerically the same as e000. The verdict remains `derivable`: the
node/query features predict where JIT is paid, but the total-time model still does not use that
information to remove the residual.

The wider JIT picture is also unchanged. `jit_present` risk/effect is 0.15505/2.553x before and
0.15454/2.545x after; `jit_total_ms` is 0.10132/2.356x and 0.10207/2.372x. In `input_gap`, exact
decoded-input groups vary with `jit_total_ms` and `jit_functions` in exactly 0.8171 and 0.7997 of
groups both before and after. The auxiliary target added no inference input, as intended, but it
also did not change the shared encoder enough to localise the runtime effect.

## Explanation

Single-loop cumulative-startup supervision did not act through the proposed JIT-localisation
cause. The approximately 135-ms tiny-scan floor stayed fixed, the local JIT risk/effect stayed
fixed, and JIT-paying decisive regret increased. The q50 improvement from 1.303 to 1.271 and the
JOB-light/JOB/PO gains are therefore unrelated margin changes, not confirmation of startup-cost
localisation. JOB-complex and PO-index regressions leave the aggregate score 2.4% worse than e000,
within the known seed-noise band but consistent with the failed causal targets.

Do not promote or combine the one-loop startup mask on this evidence. If startup supervision is
revisited, first measure whether the auxiliary prediction itself learns the paying-node label and
give the runtime curve a same-dataset standard-200k JIT slice; the present outputs show no useful
transfer from the auxiliary head to total-time selection.

## Framework value

The score alone would describe a small noisy regression with a better median q-error. Subplex
showed a stronger negative result: the exact intended causal chain failed at all three levels--JIT
decisive regret rose, the tiny-scan floor did not move, and `jit_paid_here` residual risk stayed
0.0398 with a 1.77x effect. It also localized the selection trade-off: modest JOB/AP reductions in
JIT-paying regret were cancelled by a doubled JOB-complex slice and worse PO/PO-index slices.

The framework fell short in two places. It does not automatically attach raw JIT-paying flags to
decisive benchmark subtrees, so that slice required a CPU join to raw plans, and it annotates only
complex 200k per run, so the exact standard-200k 138/442-ms after-value could not be measured.
A proposal to emit both artifacts is recorded in `autoloop/SUBPLEX_FEEDBACK.md`.
