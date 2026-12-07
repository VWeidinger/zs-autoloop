# e014-subplan-w05: analysis

## Verdict

**Refuted as a dose improvement.** Half-weight supervision moved the named table-size elasticities in
the predicted direction and retained the JOB-complex loop-vs-Hash gain, but AP regret and the
JOB-complex Index-Scan spread crossed their refutation thresholds. The run won 3, lost 3, and tied 1
benchmark against the pp3 reference; its 1.826 score missed the <1.75 prediction.

| benchmark | reference | e010 weight 1 | e014 weight 0.5 | verdict vs reference |
|---|---:|---:|---:|---|
| JOB-light | 1.077 | 1.042 | 1.053 | better |
| JOB | 2.353 | 2.126 | 2.365 | same |
| JOB-complex | 6.928 | 6.077 | 7.303 | worse |
| AP | 1.507 | 1.267 | 1.685 | worse |
| AP-aggregate | 1.473 | 1.338 | 1.667 | worse |
| PO | 1.186 | 1.070 | 1.056 | better |
| PO-index | 1.367 | 1.268 | 1.255 | better |

The score changed from 1.808 reference / 1.633 e010 to **1.826**. IMDB 200k q50 improved from
1.251 reference / 1.247 e010 to **1.214**, passing the <1.751 prediction and guard.

## Step 1 - where selection changed

The AP `Index Scan vs Seq Scan` loss was 138.06 s in the reference and 74.65 s at weight 1, but
rose to **193.16 s** at weight 0.5. This misses the <100 s prediction and crosses the >135 s
refutation threshold. AP wrong picks were 95 -> 116 -> 119 for reference, e010, and e014; the
decisive-pair count was 45 -> 111 -> 113. E014 had 71 selected-plan underestimates, 47 too-close
picks, and 1 optimal-plan overestimate. Against the reference, 49 statements improved by 8.27 s,
73 worsened by 58.80 s, and 100 were unchanged, for 50.53 s net added. Thus the half dose retained
many inexpensive pair errors but lost weight 1's correction of the costly AP tail.

On JOB-complex, combined `Index Nested Loop vs Hash Join` and `Nested Loop vs Hash Join` loss moved
224.94 s reference -> 165.06 s e010 -> **164.41 s e014**, meeting the <210 s prediction. The pair
count changed 12 -> 9 -> 11, while all wrong picks changed 21 -> 20 -> 24. E014 had 8 pure
selected-plan underestimates, 15 both-sided errors, and 1 optimal-plan overestimate. Against the
reference, 5 statements saved 138.84 s but 13 added 158.97 s (12 unchanged), for 20.14 s net added.
The retained loop-vs-Hash gain was offset by `Index Scan vs Seq Scan` at 56.98 s and a new
`Simple Aggregate vs Simple Aggregate` loss of 27.29 s, so the benchmark ratio still worsened.

## Step 2 - how the model's behaviour changed

The JOB-complex dominant mass moved from 29.5% near 741 ms in the reference to 2.7% near 2,818 ms
in e010 and **3.3% near 129 ms** in e014. This meets the <8% prediction and stays below the >15%
refutation threshold: half weight retained removal of the reference floor.

It did not retain e010's separation within Index Scans. Their residual spread widened from **3.3x
to 4.4x**, crossing the >4x refutation threshold rather than staying below 3.3x. E014's Index-Scan
curve had slope 0.20 across 0.024--34,368 ms and underpredicted the 206--17,998 ms band by 10.1x.
The AP curve likewise under-reacted on long Index Scans with slope 0.30 over 3,253--24,644 ms;
e010 emitted no corresponding qualifying AP Index-Scan compression finding. The lower loss weight
therefore preserved floor removal but increased heterogeneous and tail errors.

## Step 3 - whether the cause moved

The change did act on the named table-size calibration cause. On the matched complex-workload causal
ICE report:

| table-size elasticity | e010 | e014 | truth | prediction | result |
|---|---:|---:|---:|---:|---|
| Seq Scan | 0.588 | **0.538** | 0.587 | >0.40 | met |
| lookup Index Scan | 0.873 | **0.589** | 0.160 | 0.25--0.70 | met |

Seq-Scan sensitivity remained close to truth and above the <0.25 refutation boundary. Lookup
Index-Scan sensitivity moved into the predicted band and below the >0.90 refutation boundary,
although it still over-reacts by 3.7x relative to truth. The unregistered supporting lookup
Index-Only result also moved 0.902 -> 0.516 (truth 0.129). Thus reducing the auxiliary weight
causally softened scan-size response as intended; the failed score and AP target are not evidence
that this causal quantity stayed fixed.

## Explanation

Half weight produced the proposed causal interpolation: it kept Seq-Scan table-size sensitivity and
reduced lookup-scan over-reaction. It also kept the dominant floor small and preserved e010's
JOB-complex loop-vs-Hash regret reduction. However, those aggregate causal improvements did not
preserve the expensive AP choices. Long Index Scans became less separable, AP Index-vs-Seq regret
rose above both e010 and the reference, and JOB-complex acquired large scan and aggregate losses.

The change therefore acted through the Step-3 cause named in the hypothesis, but movement of that
cause was insufficient for the predicted Step-1 outcome. A lower subtree-loss dose trades lower
lookup table-size elasticity for larger residual dispersion and costly tail mistakes; it is not a
better calibrated replacement for weight 1. The q-error guard passing while plan selection worsened
again confirms that root prediction accuracy does not select this dose.

## Framework value

The 1.826 score alone would describe a near-baseline failed run. Subplex showed the more useful
result: the dose controlled the intended causal elasticity and retained both floor removal and the
JOB-complex loop-vs-Hash gain, but AP tails and within-Index-Scan dispersion dominated the score.
This separates a real framework-only calibration finding from a rejected plan-selection change and
identifies why a scalar auxiliary-loss sweep is not monotone in selection quality.

All prespecified aggregate quantities were available. Subplex could not emit direct flip and
decisive-pair deltas against e010 because reports compare only with the fixed reference, nor can it
attribute each changed rank margin to the table-size intervention. Existing feedback entries from
e006 and e001 already propose comparator reports and decisive-pair interventions, so no duplicate
proposal was added.
