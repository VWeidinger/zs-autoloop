# e016-skip-aggregate: analysis

## Verdict

**Refuted as a standalone intervention, although the AP/root-support mechanism was confirmed:**
the score improved from 1.808 to 1.715 (-5.1%) and the predicted AP floor, regret, and causal
elasticity targets passed, but the JOB-complex plateau crossed its refutation threshold and
loop-vs-Hash regret worsened. Against the reference, 2 benchmarks improved, 2 worsened, and 3 were
the same.

| benchmark | reference | e016 | change | verdict (2%) |
|---|---:|---:|---:|---|
| JOB-light | 1.077 | 1.093 | +1.6% | same |
| JOB | 2.353 | 2.344 | -0.4% | same |
| JOB-complex | 6.928 | 8.008 | +15.6% | worse |
| AP | 1.507 | 1.121 | -25.6% | better |
| AP-aggregate | 1.473 | 1.106 | -24.9% | better |
| PO | 1.186 | 1.194 | +0.7% | same |
| PO-index | 1.367 | 1.436 | +5.0% | worse |

IMDB 200k q50 was 1.400 versus 1.251 reference (1.12x), below the 1.751 guard.

## Step 1 - where selection changed

On AP, wrong picks fell from 95/222 to 69/222. The predicted `Index Scan vs Seq Scan` regret fell
from **138.06 to 16.81 s**, beating the <100 s target; its decisive count was 45 -> 46. Pure
selected-plan-underestimation diagnoses fell 33 -> 6, while optimal-plan-overestimation diagnoses
were 46 -> 49. The flip report contains 85 better statements saving 141.94 s, 59 worse statements
adding 32.27 s, and 78 unchanged, for **109.67 s net saved**. Thus fewer costly tails, rather than
elimination of every pair error, drove AP 1.507 -> 1.121.

The predicted JOB-complex result did not follow. Combined `Index Nested Loop vs Hash Join` and
`Nested Loop vs Hash Join` regret changed from **224.94 to 251.66 s**, missing <210 s but staying
below the >260 s Step-1 refutation boundary. The pair count fell 12 -> 11, yet all wrong picks stayed
at 21; diagnoses moved only from 14 selected-under / 7 both-sided to 13 / 8. Five statements saved
75.83 s, but seven added 134.14 s, for **58.32 s net added**. In particular, steps 28 and 26 added
39.14 and 34.74 s and fell to ranks 76/77 and 82/82.

The other material side effect was PO-index: its ratio worsened 1.367 -> 1.436 even though wrong
picks fell 64 -> 61. `Merge Join vs Hash Join` regret stayed flat at 47.40 -> 47.90 s, while the
three loop/merge/hash pair losses rose from 31.85 to 58.25 s. This again made fewer choices more
expensive.

## Step 2 - how the model's behaviour changed

The AP constant response was removed. The reference was flat near 756 ms over 86--24,644 ms with
71.1% of estimates at the 741-ms mass. E016 instead had piecewise slopes **1.15 below 384 ms and
0.75 above**, and the 741-ms mass disappeared; the largest remaining mass was only **4.8% at
1,023 ms**, beating the <20% prediction. The reference's 4.2x long-runtime underprediction also
disappeared, although e016 now overpredicted the 156--662 ms band by 2.2x.

JOB-complex did not receive the same repair. Its Index-Scan estimate moved down from about 776 to
156 ms and slope rose only from 0.00 to **0.05**, while the plateau still covered
**0.024--34,368 ms**. Its endpoint therefore missed <1,000 ms and crossed the >10,000 ms
refutation threshold. Long Index Scans remained 4.4x underpredicted, and the all-operator long band
remained 6.1x underpredicted. Lowering the plateau without restoring separation is consistent with
the larger loop-vs-Hash tail loss in Step 1.

## Step 3 - whether the cause moved

The change acted on the named root-token/support cause. On the matched complex-workload causal ICE
report, Seq-Scan table-size elasticity rose from **0.0002 to 0.439**, versus 0.587 truth. This is
inside the predicted 0.35--0.75 band and changes the verdict from `ignored` to `tracks`. It also
replicates the earlier skip-aggregate registry model's 0.465 response rather than relying on score
movement alone.

The tree-structure probe confirms that the top aggregate was actually removed from the readout:
wrapping a scan in a Simple Aggregate changed e016 predictions by exactly 0.000 dex, and
`Agg(Seq Scan)` equalled `Seq Scan` in every table-size bin. In the reference, the >=10M-row bin
moved +0.659 dex (759 -> 3,486 ms). Together with the restored elasticity and AP curve, this shows
that aggregate-root dependence caused the standalone-scan failure. It does not show that the same
cause was sufficient for nested lookup scans; their JOB-complex curve remained compressed.

## Explanation

Skipping the top aggregate exposed the scan response that root-only aggregate training had hidden.
The model began reacting to table size, the AP mass point vanished, and expensive AP
Index-vs-Seq mistakes collapsed. Those linked Step-3, Step-2, and Step-1 movements confirm the
named mechanism for standalone access paths.

The change did not provide context-safe supervision for scans inside loop plans. JOB-complex Index
Scans still map six decades of runtime to an almost flat output, now around 156 ms rather than
776 ms. Consequently, a few loop plans became much more costly, raising JOB-complex by 15.6%.
PO-index shows the same tail pattern. The geometric-mean score passes its target because the two
roughly 25% AP gains outweigh those losses, but the prespecified complex-plateau prediction is
refuted. Do not promote skip-top-aggregation alone; the useful root-support effect needs a mechanism
that preserves nested operator/loop context.

## Framework value

The 1.715 score and passing q-error guard alone would suggest promotion. Subplex showed that the
gain has a real causal basis—elasticity 0.0002 -> 0.439, removal of aggregate dependence, and AP
regret 138.06 -> 16.81 s—but also that this is a local repair. It exposed the unchanged
0.024--34,368 ms JOB-complex plateau and the concentration of losses in a few loop decisions, which
the aggregate score and wrong-pick counts hide.

All prespecified quantities were available, so no new `SUBPLEX_FEEDBACK.md` proposal was needed.
Subplex still cannot directly attribute each changed rank margin to the table-size intervention or
compare nested and root uses of the same scan representation in one report; existing feedback
already requests decisive-pair interventions and comparator reports.
