# e010-subplan-w1: analysis

## Verdict

**Confirmed at proxy scale:** weight-1 subtree supervision met the score and all prespecified
framework targets and won 7 / lost 0 benchmarks against the pp3 reference. The one-seed result
still needs replication before promotion.

| benchmark | reference | e000 seed-9 | e010 weight 1 | vs reference |
|---|---:|---:|---:|---|
| JOB-light | 1.077 | 1.160 | 1.042 | -3.2%, better |
| JOB | 2.353 | 2.065 | 2.126 | -9.6%, better |
| JOB-complex | 6.928 | 6.469 | 6.077 | -12.3%, better |
| AP | 1.507 | 1.728 | 1.267 | -15.9%, better |
| AP-aggregate | 1.473 | 1.642 | 1.338 | -9.1%, better |
| PO | 1.186 | 1.158 | 1.070 | -9.8%, better |
| PO-index | 1.367 | 1.222 | 1.268 | -7.2%, better |

The geometric-mean score fell from 1.808 reference / 1.804 e000 to **1.633** (-9.7%/-9.5%),
meeting the <1.78 prediction. IMDB 200k q50 was 1.247 versus 1.251 reference and 1.303 e000,
below the 1.751 guard.

## Step 1 - where selection changed

The predicted AP `Index Scan vs Seq Scan` regret fell from 138.06 to **74.65 s**, meeting the
<120 s target; it was also below e000's 206.39 s and weight 10's 98.60 s. Historical-reference
wrong picks nevertheless rose 95 -> 116 (e000 had 131): the decisive pair count rose 45 -> 111,
but its average cost fell sharply. Diagnoses changed from 46 optimal-overestimated / 33
selected-underestimated / 2 both / 14 too-close to 0 / 63 / 0 / 53. The flip report has 63 better
statements saving 118.01 s, 84 worse adding 49.99 s, and 75 unchanged, for 68.01 s net saved.
The four largest improvements (steps 1--4) saved 69.29 s, while the largest regression (step 21)
added 4.86 s. Thus the AP gain came from fixing expensive mistakes, not from making fewer mistakes.

On JOB-complex, combined `Index Nested Loop vs Hash Join` and `Nested Loop vs Hash Join` regret
fell from 224.94 to **165.06 s**, meeting the <270 s target; e000 was 182.19 s and weight 10 was
334.36 s. The pair count fell 12 -> 9 and all wrong picks fell 21 -> 20. Pure selected
underestimation fell 14 -> 7, both-sided error rose 7 -> 13, median selected-side error improved
-0.941 -> -0.663 dex, and the >10x decisive-cardinality-error share fell 90.5% -> 85.0%.
Six statements improved by 111.75 s, six worsened by 65.47 s, and 18 were unchanged: step 1 alone
saved 70.30 s, while step 26 added 34.74 s. The net 46.28 s saving explains the JOB-complex ratio
gain despite a remaining tail failure.

## Step 2 - how the model's behaviour changed

On the targeted JOB-complex subplan curve, e000's dominant mass contained 11.8% of predictions near
129 ms. E010 reduced it to **2.7%** near 2,818 ms, meeting the <8% prediction. For context, the
historical reference had 29.5% near 741 ms and weight 10 had 3.3% near 19.5 ms.

This was floor removal, not uniform calibration improvement. E000 was flat around 131--159 ms up
to 96.5 ms actual runtime and then had slope 0.40; e010 instead had slope 0.44 to 70.5 ms and 0.68
afterward. But curve mean absolute residual worsened 0.258 -> 0.518 dex and spread widened
1.7x -> 3.4x. Weight 1 therefore removed the dominant collapse while leaving a smaller high-valued
mass and more heterogeneous errors.

## Step 3 - whether the cause moved

The change acted through the named missing-supervision cause. On the matched complex-workload
counterfactual, Seq-Scan table-size elasticity moved from **0.381 e000 to 0.588**, exceeding the
>0.45 prediction and matching the 0.587 truth. The historical reference was 0.000 on this dataset;
weight 10 reached 0.557. E010 also reduced elasticity IQR from 0.502 to 0.258 and wrong-sign
interventions from 24.7% to 0%. Because the model inputs were unchanged, direct interior-node
runtime labels are the causal lever for the restored scan-size response.

The response was not calibrated for every scan operator. Index Scan elasticity moved 0.460 ->
0.720 against 0.355 true, and Index Only Scan moved 0.340 -> 0.681 against 0.282 true. Lowering the
loss weight from 10 to 1 therefore did not proportionally reduce scan over-reaction, even though it
avoided weight 10's benchmark-level loop regression.

## Explanation

Weight-1 subtree labels changed the named cause: they restored Seq-Scan table-size sensitivity and
removed the dominant JOB-complex floor mass. Those behavioural changes reduced the expensive AP
Index-vs-Seq and JOB-complex loop-vs-Hash decisive errors, producing a >5% score gain rather than
an unexplained seed-scale fluctuation. The smaller auxiliary weight preserved the useful
supervision mechanism without weight 10's JOB-complex failure; all seven ratios beat the historical
reference.

The improvement is not uniform. Relative to the like-for-like e000 seed-9 proxy, JOB worsened 3.0%
and PO-index 3.8%, both within the stated noise band, while the other five benchmarks improved.
AP makes more low-cost mistakes, the JOB-complex curve residual is worse, scan-size elasticities
over-react outside Seq Scan, and step 26 remains a 34.74 s tail regression. A second seed/full
replication should test whether the 9.5% score gain and these decisive-pair improvements persist
before this loss is combined with another idea.

## Framework value

The score alone says only that e010 won all benchmarks. Subplex showed the mechanism: interior
supervision restored the intended elasticity, removed the floor, and shifted regret away from a few
expensive AP and JOB-complex picks. It also exposed what the score hides: AP wrong-pick count rose,
curve calibration worsened, scan operators other than Seq Scan over-react, and one JOB-complex
statement still regressed by 34.74 s. This distinguishes a confirmed causal improvement from an
unqualified model win.

All prespecified aggregate quantities were available. The remaining framework limitation is that
it cannot intervene on each selected/optimal decisive pair to prove which elasticity caused each
flip, so the Step 3 -> Step 1 link remains aggregate; the existing e001 proposal in
`SUBPLEX_FEEDBACK.md` already requests that report.
