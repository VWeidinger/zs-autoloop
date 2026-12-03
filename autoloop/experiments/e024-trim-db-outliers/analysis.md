# e024-trim-db-outliers: analysis

## Verdict

**Refuted as a plan-selection improvement, with the local data mechanism supported.** Removing the two
offset outliers reduced the preregistered database conflict and improved both long-Index-Scan bias bands,
but AP+PO-index decisive regret crossed the refutation threshold and the score worsened 1.804 -> 1.831
(+1.5%, within seed noise) versus e000. Against the fixed reference, e024 won 2 and lost 5 benchmarks.

| benchmark | reference | e000 | e024 | vs reference |
|---|---:|---:|---:|---|
| JOB-light | 1.077 | 1.160 | 1.142 | worse |
| JOB | 2.353 | 2.065 | 1.917 | better |
| JOB-complex | 6.928 | 6.469 | 6.382 | better |
| AP | 1.507 | 1.728 | 1.666 | worse |
| AP-aggregate | 1.473 | 1.642 | 1.541 | worse |
| PO | 1.186 | 1.158 | 1.337 | worse |
| PO-index | 1.367 | 1.222 | 1.437 | worse |

IMDB 200k q50 improved slightly from 1.303 e000 to 1.291 and passed the 1.751 guard. The run finished;
report, all curves, counterfactuals, `feature_gap.txt`, and `input_gap.txt` are present. Both stages listed
in `stages_status.json` (missing-feature and decoded-input gaps) succeeded.

## Step 1 - where selection changed

The preregistered AP Index-Scan-vs-Seq-Scan plus PO-index Merge-Join-vs-Hash-Join regret was
138.06 + 47.40 = **185.46 s** in the reference. It became 166.79 + 51.17 = **217.97 s**, missing the
<155 s target and crossing the >200 s refutation threshold. The like-for-like e000 value was already
206.39 + 9.69 = 216.08 s, so trimming changed this combined tail by only +1.89 s.

AP wrong picks were 95 reference / 131 e000 / 108 e024. Against the reference, 57 statements improved,
70 worsened and 95 stayed the same, for +45.28 s; selected-plan underestimation dominated 103/108 errors
after trimming. PO-index wrong picks were 64/51/63; only 12 statements improved and 16 worsened versus the
reference (+17.30 s), and selected underestimation appeared in 35/63 errors. Thus fewer AP errors than e000
did not remove the costly underpredicted tails.

The benchmark split moved in the opposite direction on joins. JOB loop-vs-Hash regret fell
119.19 -> **92.62 s**, and JOB-complex fell 224.94 -> **195.83 s** versus the reference. JOB had 77 wrong
picks versus 82 reference and 90 e000. JOB-complex remained at 21 wrong picks; its loop regret was worse
than e000's 182.19 s despite the slightly better overall ratio.

## Step 2 - how the model's behaviour changed

Both preregistered long-Index-Scan bands met their targets. JOB moved from **4.4x under** over
271--9,687 ms in e000 to **3.9x under** over 349--9,687 ms. JOB-complex moved from **4.8x under** over
275--17,998 ms to **4.0x under** over the same band. Both after-values are below the predicted 4.2x.

This was a local bias correction, not a robust scan response. E024 still inverted the wrong-card
Index-Scan slice at the long end: JOB had slope -0.91 over 1,870--9,749 ms (7.5x effect), and JOB-complex
had slope -0.57 over 1,455--34,368 ms (14.5x effect). The general curves remained compressed, with
post-break slopes 0.43 for JOB and 0.35 for JOB-complex.

## Step 3 - whether the cause moved

The named training-data cause moved as predicted. In the reference Step-7 index, seznam at -0.303 dex
and airline at +0.286 dex formed a **3.88x** T2-d3 offset span. Recomputing offsets after excluding those
databases gave geneea at -0.1459 dex and tpc_h at +0.1536 dex, a **1.993x** span, meeting the <=2.12x
target. On the same first 100 complex-workload Index Scans, T2-d4 support stayed **8/100 -> 8/100**,
above the >=7 target; labelled support necessarily remained 0 because filtering cannot add labelled twins.

The model nevertheless used its remaining inputs less effectively. Lookup Index-Scan causal est-card
elasticity collapsed from 0.054 e000 to **0.00006** (truth 0.432). At exact decoded input, model q50/q90
worsened 2.256/3,624.5 -> **2.824/4,285.8**, while the input oracle was unchanged at 1.100/10.185.
The input representation did not become less informative; the learned mapping degraded.

The missing-feature scan was stable on its leading limitation: JIT remained a regime marker with about
15.5% runtime at risk. Hash-spill risk, a derivable modelling gap, rose from 4.7% to 6.4%. Neither is the
changed factor here, but both remain unresolved after trimming.

## Explanation

The change acted through the named training-data cause locally: it removed the opposing database-scale
extremes without reducing sampled T2-d4 coverage, and both predicted long-scan bias bands improved. That
did not translate into the predicted decisive rankings. Removing 13.2% of labelled roots also weakened
cardinality and table-statistic response and shifted AP/PO toward broad selected-plan underestimation.
The score therefore did not move for another beneficial reason; it failed while the local mechanism moved.

Database-level label conflict is real, but symmetric whole-database deletion is too coarse. The remaining
conflict span is smaller, yet rare AP/PO tails and wrong-card loop inversions are not controlled by that
aggregate statistic. Do not promote or replicate e024; retain database offsets as a stratification or
reweighting signal, with explicit preservation of decisive-slice support and input elasticity.

## Framework value

The score alone would classify the 1.5% regression as noise. Subplex showed the useful distinction:
the data intervention succeeded, sampled support was preserved, and the targeted scan bias improved, while
the costly decisive tails and learned input response worsened. It therefore refutes database deletion as a
selection fix without refuting cross-database conflict as a measured training-data problem.

Step 7 does not emit a run-bound report for a custom training-file subset, so the after offsets and support
had to be recomputed by filtering its reference training index. This answers the preregistered coverage
question but cannot attribute the prediction change to individual removed roots or changed gradient mass.
The existing per-run workload-support proposal in `SUBPLEX_FEEDBACK.md` (e002) covers this shortfall.
