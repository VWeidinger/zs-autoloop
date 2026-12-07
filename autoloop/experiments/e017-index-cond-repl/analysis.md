# e017-index-cond-repl: analysis

## Verdict

Inconclusive: seed 10 reproduced the score and AP decisive-regret gains, but not the predicted JOB
long-Index-Scan bias removal; the run was 5 better / 0 worse / 2 same against the reference and passed
the IMDB q-error guard.

## Step 1 - where selection changed

The preregistered AP quantity replicated. Reference Index-Scan-vs-Seq-Scan loss was 138.06 s over 45
decisive picks; e011 had 39.53 s over 79 and e017 had 39.25 s over 72, passing the <90 s prediction.
Total AP wrong picks were 95 reference, 98 e011 and 86 e017. Against the fixed reference, e017 changed
78 statements for the better, 69 for the worse and left 75 the same, for -96.35 s; e011's corresponding
counts were 69/72/81 and -96.19 s. The same net gain therefore survived despite different individual
flips. The error diagnosis did not replicate: e011 assigned 92/98 wrong picks to optimal-plan
overestimation, while e017 assigned 58/86 to selected-plan underestimation and only 6 to optimal-plan
overestimation.

Per-benchmark ratios (lower is better):

| benchmark | reference | e011 | e017 | e017 vs reference |
|---|---:|---:|---:|---|
| JOB-light | 1.077 | 1.044 | 1.033 | better |
| JOB | 2.353 | 1.890 | 1.876 | better |
| JOB-complex | 6.928 | 5.440 | 6.332 | better |
| AP | 1.507 | 1.168 | 1.168 | better |
| AP-aggregate | 1.473 | 1.133 | 1.154 | better |
| PO | 1.186 | 1.109 | 1.185 | same |
| PO-index | 1.367 | 1.339 | 1.366 | same |

The e017 score was 1.599, 11.5% below the 1.808 reference but 3.5% above e011's 1.546. Relative to
e011, JOB-complex worsened 16.4% and PO 6.9%; the other ratios moved by at most 2%. IMDB 200k q50 was
1.224 versus 1.251 reference and 1.268 e011, below the 1.751 guard.

## Step 2 - how the model's behaviour changed

The predicted long-scan behaviour did not replicate. The same-seed e000 comparator had a JOB Index-Scan
band underpredicted 4.4x from 271--9,687 ms; e011 emitted no general long-Index-Scan underprediction band,
but e017 again underpredicted it 4.5x from 264--9,687 ms. This missed the <3.5x prediction and landed on
the preregistered 4.5x refutation boundary (the threshold was strictly >4.5x). For context, the fixed
historical reference's >10x-cardinality-error Index-Scan slice was 3.9x low, whereas e017's corresponding
slice was 4.8x low.

The underlying plateau remained in both seeds: e011 and e017 each had fitted Index-Scan slope 0.02 over
6.5 decades; e017's curve was flat near 103--140 ms through 43.4 ms and the plateau effect was 12.6x.
Thus the AP selection gain can coexist with an unchanged compressed scan response and a returned costly
JOB bias.

## Step 3 - whether the cause moved

The preregistered non-cause replicated. Lookup est-card elasticity for Index Scan / Index Only Scan was
0.054/0.021 in e000, 0.085/0.012 in e011 and 0.007/approximately 0 in e017, passing the prediction that
both remain below 0.15. The true elasticities are 0.432/0.390. The change therefore did not help through
cardinality response; it made that response weaker while AP regret stayed low.

The new gap stages completed. Against the decoded input, exact-input model q50 was 2.009 versus a 1.100
leave-one-out oracle, so model use remains a larger limit than exact input ambiguity. The shape report
found that predictions use 31% of the truth's dynamic range and retain a 95.29 ms floor. The missing-feature
scan's largest signal was `jit_present` (0.151 error-mass dex), classified as a regime marker; `Parent
Relationship` was a smaller derivable modelling gap (0.069 dex). None explains the index-condition change.

Subplex still does not intervene on `is_index_cond`: `input_gap.txt` says the information-loss signature
drops that flag. Therefore it cannot show whether the stable AP rank-margin change was caused by direct use
of the newly supplied role rather than another seed-stable correlated effect.

## Explanation

The replication establishes a stable AP tail-selection effect: both seeds reduce Index-vs-Seq loss from
138.06 s to about 39 s and score more than 11% below the reference. It does not establish the named
mechanism. The cardinality proxy stayed inert as predicted, the JOB long-scan bias returned, and subplex
lacks a direct intervention on the only changed feature. Moreover, e017 lost e011's PO benefit and much of
its JOB-complex benefit. The most defensible interpretation is that index-condition role information shifts
some AP ranking margins reproducibly, but how it does so and why its cross-benchmark effects vary remains
unresolved.

## Framework value

The score alone would call this a successful two-seed replication. Subplex showed the narrower result:
AP decisive regret replicated almost exactly, but the Step-2 long-scan correction did not, the wrong-pick
diagnosis reversed between seeds, and lookup cardinality elasticity collapsed toward zero. That prevents a
causal confirmation despite the score gain. The framework fell short at the decisive point: it cannot toggle
`is_index_cond` or report its selected-vs-optimal margin effect, and its decoded-input signature drops the
flag. A concrete feature-schema-aware intervention proposal is recorded in `SUBPLEX_FEEDBACK.md`.
