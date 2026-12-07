# e005-loop-feature: analysis

## Verdict

**Refuted.** The killed checkpoint was better on 5 benchmarks and worse on 2 versus the pp3
reference, but it made both targeted JOB benchmarks and every predicted framework quantity worse;
the epoch-20 JOB-mean gate correctly rejected the idea.

## Step 1 - where selection changed

The predicted loop-vs-Hash regret moved opposite to both thresholds:

| quantity | reference | e005 | prediction | result |
|---|---:|---:|---:|---|
| JOB INL/NL-vs-Hash lost time | 119.19 s | 185.31 s | < 90 s; refuted > 110 s | refuted |
| JOB-complex INL/NL-vs-Hash lost time | 224.94 s | 290.69 s | < 170 s; refuted > 210 s | refuted |

On JOB, wrong picks increased 82 -> 86 and diagnoses involving selected-plan underestimation
increased 40 -> 60. Median selected-subtree error moved from +0.019 to -0.494 dex. Relative to
the reference, 32 statements improved, 42 worsened and 34 were unchanged, adding 161.21 s.

On JOB-complex, wrong picks increased 21 -> 29, selected-underestimation diagnoses increased
21 -> 27, median selected-subtree error worsened -0.941 -> -1.205 dex, and decisive-node >10x
cardinality error rose 90.5% -> 93.1%. Only 3 statements improved while 11 worsened and 16 were
unchanged, adding 88.52 s. The largest new regression was step 15 (+59.80 s), where e005 chose
rank 11/11 instead of the reference's optimal plan.

## Step 2 - how the model's behaviour changed

The material JOB-complex Nested Loop band worsened from 8.4x underprediction over
2,242--72,652 ms to 11.8x over 1,083--72,652 ms (prediction < 4x; refuted > 7x). The Index Scan
plateau retained exactly the predicted-to-disappear 0.024--34,368 ms span (prediction upper end
< 5,000 ms; refuted > 20,000 ms); only its mass-point level changed, from about 776 ms to 122 ms.
Its material underprediction also rose 4.4x -> 5.2x. Thus the added feature neither removed the
plateau nor corrected loop-subtree cost.

## Step 3 - whether the cause moved

The reference has no separate loop input, so its direct loop elasticity is absent/0. With the new
input, `comparison.csv` reports the joint `est_loops (+est_card)` lookup elasticity as **-0.508**
for Index Scan versus truth +0.569, and **-0.744** for Index Only Scan versus truth +0.615.
Across all Index Scans it is -0.004 versus truth +0.433. These values miss the predicted > 0.15
and cross the < 0.05 refutation threshold with the wrong sign. The independent `loops_only_x10`
probe agrees: multiplying loops by ten changes median log prediction by -0.284 dex for Index Scan
and -0.359 dex for Index Only Scan.

The change therefore acted on the named loop-count cause, but learned the reverse relationship:
more loops made lookup scans look cheaper. It did not restore the missing positive elasticity.

## Explanation

The negative learned response explains the full chain. Increasing loop multiplicity reduced
predicted lookup cost, the JOB-complex Index Scan plateau survived, material Nested Loops became
more underpredicted, and INL/NL-vs-Hash regret rose 55% on JOB and 29% on JOB-complex. Merely
exposing `est_loops` under root-only QLoss did not teach its physical meaning; separate supervision
or a constrained/log-scaled representation would be needed before retrying it.

The epoch-20 gate observed `job_ratio_mean=3.541` against 2.656 after the train-loss and validation
Q-error gates had passed. Full-candidate subplex evaluation corroborates it: JOB worsened
2.354 -> 3.391 and JOB-complex 6.931 -> 8.565. This is an idea failure, not a bad gate.

| benchmark | reference | e005 checkpoint | change | verdict |
|---|---:|---:|---:|---|
| JOB-light | 1.077 | 1.043 | -3.1% | better |
| JOB | 2.354 | 3.391 | +44.1% | worse |
| JOB-complex | 6.931 | 8.565 | +23.6% | worse |
| Access path | 1.507 | 1.086 | -27.9% | better |
| Access path + aggregate | 1.473 | 1.066 | -27.7% | better |
| Physical operator | 1.186 | 1.049 | -11.5% | better |
| Physical operator + index | 1.367 | 1.228 | -10.2% | better |

The checkpoint's nominal geometric-mean score is 1.724 versus 1.808 (-4.7%, within the stated
noise band), driven by unrelated AP/PO gains and not an official result because the run was killed.
IMDB `workload_200k_s1` q50 is 1.281 versus 1.251 reference (1.02x), below the 1.751 guard.
The selection prediction nevertheless failed: JOB/JOB-complex were expected below 2.15/6.40 and
instead reached 3.391/8.565.

## Framework value

The aggregate score alone would have suggested a small gain. Subplex showed that this came from
AP/PO while the intended loop mechanism regressed: it connected negative loop elasticity to a
surviving scan plateau, deeper Nested Loop underprediction, and larger loop-vs-Hash regret. That
evidence also establishes that the gate stopped a causally failed change.

The counterfactual report falls short of isolating the added feature cleanly: its elasticity changes
`est_loops` together with folded `est_card`, while its pure `loops_only_x10` row is labelled
`not-an-input` despite this checkpoint using `PostgresEstWithNumLoops`. A direct pure-loop
elasticity with detected feature-schema metadata is needed to separate use of the new input from
the coupled cardinality effect; this is proposed in `SUBPLEX_FEEDBACK.md`.
