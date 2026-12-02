# e006-hint-context: analysis

## Verdict

Inconclusive: the score improved 1.804->1.703 and the run won 6/7 benchmarks against the historical reference, but it missed every positive causal target, refuted the est-card mechanism, and worsened JOB/JOB-complex against the same-seed e000 comparator.

## Step 1 - where selection changed

On JOB, the two named loop-vs-Hash pairs lost 119.19 s in the historical reference, 108.46 s in e000, and 104.49 s after the change (`report/summary.json`). The 3.7% e000->e006 reduction missed the predicted <85 s but stayed below the >115 s refutation threshold. Their decisive-node count fell 38->25, while all wrong picks fell 90->78 (reference: 82). Diagnoses changed from selected-under / optimal-over / both / too-close = 32/41/11/6 to 35/24/18/1, and median selected-side error worsened from -0.157 to -0.368 dex.

The lower wrong-pick count did not improve total JOB runtime. Comparing `is_selected` in the two subplex candidate tables, 62/108 statements changed plan: 32 saved 41.28 s, 30 lost 75.93 s, and 46 were unchanged, a net +34.65 s. Other decisive losses grew: Index-Scan-vs-Seq-Scan 5.85->26.38 s, Simple-Aggregate-vs-Simple-Aggregate 0->19.35 s, and INL-vs-NL 22.12->28.22 s. Thus JOB ratio worsened 2.065->2.288, missing <1.95, although it remained better than the 2.353 reference.

JOB-complex exposed the larger side effect: wrong picks rose 21->27, ratio 6.469->8.560, and INL/NL-vs-Hash regret rose 182.19->245.81 s. Of 30 statements, four saved 78.00 s, 11 lost 191.25 s, and 15 were unchanged, net +113.25 s.

## Step 2 - how the model's behaviour changed

In JOB `curve.txt`, the Index-Scan plateau changed from about 136 ms with slope -0.00 across 0.003--9,749 ms to about 345 ms with slope 0.10 over the same range. Long-scan underprediction improved only 4.4x->3.9x (214->116 nodes; 54.6%->48.2% runtime share), missing the predicted <3.0x while avoiding the >4.5x refutation threshold. Mean curve residual worsened 0.234->0.293 dex, and the higher plateau overpredicted 0.006--251 ms Index Scans by 66.1x.

The benefit was elsewhere: AP's overall runtime slope moved 0.95->1.19, AP wrong picks fell 131->70, and Index-vs-Seq loss fell 206.39->76.90 s. Full hinted roots therefore changed scan/operator ranking broadly, but did not resolve the long lookup-scan shape targeted for JOB.

## Step 3 - whether the cause moved

The lookup Index-Scan est-card elasticity in complex-workload `comparison.csv` fell from 0.0544 to 0.0069, versus 0.4318 true. It missed >0.15 and crossed the <0.08 refutation threshold. Lookup Index-Only Scan stayed ignored at 0.0211->0.0255 versus 0.3904 true.

The change did not act through the named cardinality-response cause. It instead shifted other responses: all-Index-Scan table-size elasticity moved 0.460->0.332 versus 0.355 true and Index-Only Scan moved 0.340->0.272 versus 0.282 true. Those better-scaled size responses are consistent with AP gains, but they do not repair lookup cardinality or loop context.

## Explanation

Adding complete hinted plans reduced the number and aggregate regret of the two named JOB decisive pairs slightly, but it did so by changing prediction scale and operator margins rather than teaching the required lookup-cardinality response. The remaining costly flips outweighed the extra correct picks on JOB, and unseen complex combinations regressed more strongly.

Against the historical reference, ratios were JOB-light 1.048 vs 1.077, JOB 2.288 vs 2.353, JOB-complex 8.560 vs 6.928, AP 1.316 vs 1.507, AP-agg 1.262 vs 1.473, PO 1.051 vs 1.186, and PO-idx 1.158 vs 1.367: 6 better / 1 worse. Against e000, however, JOB and JOB-complex worsened by 10.8% and 32.3%; the 5.6% score gain came from JOB-light, AP and PO. IMDB 200k q50 improved 1.303->1.277 and passes the 1.751 guard (reference 1.251).

Do not promote hinted roots alone. Their broad AP/PO benefit is real at this checkpoint, but the hypothesised context-safe loop mechanism is refuted and the single-seed score improvement needs replication only as part of a change with measurable lookup/loop supervision.

## Framework value

The score alone suggests a strong 6/1 result. Subplex showed that fewer JOB errors concealed worse costly flips, the preregistered loop regret barely moved, the long-scan plateau persisted, the causal elasticity moved in the wrong direction, and JOB-complex paid a 113.25 s parent-relative penalty. It also separated a plausible AP size-response improvement from the failed lookup-cardinality mechanism.

Subplex fell short in two places: the automatic flip reports compare only with the fixed historical reference rather than the experiment's e000 comparator, and step 7 supplies no after-value for labelled support from the added workload. Parent flips had to be reconstructed from candidate tables; the existing e002 proposal in `SUBPLEX_FEEDBACK.md` requests a per-run workload-support report.
