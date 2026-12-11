# e049-rows-per-loop-only: analysis

## Verdict

**Confirmed on the registered true-card mechanism:** rows per loop alone preserves the loop-tail correction in both seeds, the JOB-complex Index-Scan response and exact-input q50 move as predicted, and both seeds beat the fixed reference on all 7 benchmarks. The predicted ordering behind e048 is refuted, however: e049 is not consistently worse than loop-count-only, and its much worse PostgreSQL-card track shows that this single-field result is not a deployable replacement for e044.

## Step 1 - where selection changed

The targeted true-card `(Index) Nested Loop vs Hash Join` loss is 92.12/238.24 s in the aligned e020/e036 controls and 13.39/7.37 s in e044. E049 reaches **4.76/10.51 s**, better than the predicted 15--70 s range rather than worse. E048 is 16.75/3.32 s, so neither single field dominates across seeds; the preregistered “e049 worse than e048” ordering does not hold.

Total true-card model loss falls from 312.1/442.0 s in the controls and 217.5/173.2 s in e044 to **139.3/171.9 s**, passing the `<330 s` target in both seeds. JOB wrong picks move from 46/49 in the controls to 41/47, and JOB-complex from 6/6 to 3/3. The seed comparison finds robust gains of 15.18 s over 8 JOB queries and 21.51 s over 2 JOB-complex queries, against robust losses of only 3.24 and 0.06 s.

The remaining decisive losses have shifted away from loop-vs-Hash: across all benchmarks, Index Scan vs Seq Scan now loses 50.80/70.83 s and Merge Join vs Hash Join 19.00/41.98 s. Thus the loop fix is real, while access-path and PO-index margins remain the main true-card model errors.

Against the fixed Zero-Shot reference, both seeds are 7 better / 0 worse:

| benchmark | reference | seed 9 | seed 10 | versus aligned true-card seeds |
|---|---:|---:|---:|---|
| JOB-light | 1.077 | 1.017 | 1.015 | within seed spread |
| JOB | 2.353 | 1.171 | 1.182 | better |
| JOB-complex | 6.928 | 1.336 | 1.061 | better |
| AP | 1.507 | 1.095 | 1.157 | within seed spread |
| AP-aggregate | 1.473 | 1.072 | 1.076 | worse |
| PO | 1.186 | 1.014 | 1.034 | better |
| PO-index | 1.367 | 1.094 | 1.186 | better |

The true-card scores are 1.110/1.100. IMDB 200k q50 is 1.153/1.131, below the `1.4 x 1.251 = 1.751` guard in both seeds.

## Step 2 - how the model's behaviour changed

The registered JOB-complex Index-Scan slope rises from 0.049/0.026 in e020/e036 to **0.096/0.110**. Both pass the `>0.05` target and show that rows per loop restores a runtime response instead of leaving the control's flat curve, although the response is weaker than e044's 0.245/0.177 and e048's 0.277/0.219. Seed 9 has a post-break slope of 0.285 above 41.5 ms; seed 10 remains a compressed single slope of 0.110. The low loop-vs-Hash losses therefore survive partial, not globally calibrated, Index-Scan response.

## Step 3 - whether the cause moved

At exact decoded-input resolution, model/oracle q50 improves from 3.194/1.088 in e020 and 2.450/1.087 in e044 to **2.291/1.087**, passing the `<3.1` prediction. E048 instead worsens to 3.770/1.087. This supports rows per loop as the single field responsible for e044's broader input-use/calibration gain, while direct loop count is sufficient only for the selected loop margins.

The residual Actual-Loops separator does not improve: its effect is 2.247x in e044 and **2.254x** in e049 (2.310x in e048). Thus the exact-input gain is not evidence that the model explicitly reconstructed multiplicity. The raw-feature scan still ranks JIT as a regime marker (runtime at risk 0.148) and hash batches/spills as derivable (0.094); neither explains the loop-margin change. All first-seed Step-3 stages completed.

The deployable-card control exposes the limitation. PostgreSQL-card scores are **1.575/1.597** (mean 1.586, passing the `<=1.60` prediction) and repaired-card scores are **1.323/1.344**; these are much worse than e044's 1.301/1.347 and 1.220/1.315, respectively. Injected-card loss is 536.8/526.8 s, even though true-card model loss is only 139.3/171.9 s. Rows per loop alone therefore calibrates the true-card input well but does not provide e044's robustness when total cardinality and the implied loop decomposition change together.

## Explanation

Rows per loop, combined with the existing total cardinality and lookup-rich training data, is sufficient to separate the repeated-lookup alternatives that caused the original loop-vs-Hash failure. That acts through the named cause: the decisive loop loss collapses in both seeds, the hard Index-Scan slice gains positive slope, and exact-input q50 improves rather than merely accompanying a score gain.

The factorial result is subtler than predicted. E048 and e049 each retain the local loop margin, so the two coordinates are redundant proxies for that decision on true cards. Only rows per loop retains e044's broad exact-input calibration, whereas the representations with explicit loop count (e048 and e044) retain the strong PostgreSQL/repaired-card scores. Keep both fields in the candidate recipe until schema-aware interventions can separate these benefits; e049 is an attribution result, not a replacement.

## Framework value

The 1.105 mean score alone makes e049 look strictly better than e044. Subplex shows instead that its gain is specifically a lower true-card model loss, while injected PostgreSQL estimates add more than 526 s and erase e044's deployable advantage. The decisive-pair and curve evidence also shows that rows per loop really fixes the registered loop failure rather than winning through unrelated benchmarks.

The framework still cannot map or intervene on `log_card_per_loop` directly, so it cannot distinguish algebraic recovery of loop count from correlated recalibration inside the network; the unchanged Actual-Loops separator is the warning. The existing e048 feedback proposal already requests the needed schema-aware paired e044/e048/e049 interventions and margin recomputation.
