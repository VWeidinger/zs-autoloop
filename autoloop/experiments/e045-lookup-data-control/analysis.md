# e045-lookup-data-control: analysis

## Verdict

**Refuted.** Contrary to the data-only control hypothesis, adding complex and hint-index roots robustly
changes the named mechanism without an explicit loop decomposition: true-card (Index) Nested-Loop-vs-Hash
loss falls from 92.12/238.24 s to 20.20/29.98 s, and total model loss falls from 312.1/442.0 s to
234.1/188.0 s. The diagnostic true-card mean score improves 8.5%, from 1.271 to 1.162. This does not
transfer cleanly to deployable cardinalities: PostgreSQL-card score worsens from 1.603/1.606 to
1.714/1.700, and repaired-card score worsens from 1.443/1.413 to 1.477/1.479.

Against the fixed Zero-Shot reference, both true-card seeds win all seven benchmarks:

| benchmark | reference | e045 s9 / s10 | verdict |
|---|---:|---:|---|
| JOB-light | 1.077 | 1.012 / 1.007 | better / better |
| JOB | 2.353 | 1.277 / 1.333 | better / better |
| JOB-complex | 6.928 | 1.522 / 1.397 | better / better |
| AP | 1.507 | 1.264 / 1.258 | better / better |
| AP-aggregate | 1.473 | 1.184 / 1.065 | better / better |
| PO | 1.186 | 1.018 / 1.010 | better / better |
| PO-index | 1.367 | 1.039 / 1.040 | better / better |

The aligned comparison with the true-card controls is more discriminating: JOB-complex, PO, PO-index
and JOB-light improve or stay within spread, while AP and AP-aggregate worsen. IMDB 200k q50 is
**1.143/1.114**, below the guard `1.4 * 1.251 = 1.751` in both seeds.

## Step 1 - where selection changed

Every preregistered Step-1 no-change prediction is refuted:

| quantity, aligned seed | before | e045 | prediction | result |
|---|---:|---:|---:|---|
| (I)NL-vs-Hash loss, s9 | 92.12 s | **20.20 s** (-78.1%) | change <20% | refuted |
| (I)NL-vs-Hash loss, s10 | 238.24 s | **29.98 s** (-87.4%) | change <20% | refuted |
| total model loss, s9 | 312.1 s | **234.1 s** (-25.0%) | not >15% lower | refuted |
| total model loss, s10 | 442.0 s | **188.0 s** (-57.5%) | not >15% lower | refuted |

The pair totals are `Index Nested Loop vs Hash Join` plus `Nested Loop vs Hash Join`: they change from
62.13+29.99 to 16.85+3.34 s in seed 9, and from 215.29+22.95 to 29.38+0.60 s in seed 10. JOB wrong-pick
counts nevertheless rise from 46/49 to 50/53, while JOB-complex moves only from 6/6 to 6/5. The gain is
therefore better severity and margins on the targeted loop decisions, not uniformly fewer wrong picks.

`seed_compare.txt` shows the redistribution. PO and PO-index have 22/15 robust query gains saving
50.64/41.47 s, with only 3/2 robust losses costing 0.49/0.53 s. AP has 27 robust gains saving 14.83 s
but 15 robust losses costing 50.40 s; AP-aggregate similarly loses 10.43 s on three robust regressions.
Accordingly, `Index Scan vs Seq Scan` loss rises from 31.70/59.63 s to **134.24/79.10 s** even while
the loop-vs-Hash and total-model losses fall.

The card tracks explain why the true-card gain is not deployable. PostgreSQL-card score is
**1.714/1.700** (mean 1.707), missing the predicted <=1.68 mean but not crossing the >1.75 hard
refutation line; its JOB score is 4.951/4.819 versus 3.926/3.572 before. Total card-induced loss grows
from 399.4/370.9 s to **686.1/820.7 s**. Repaired cards recover 386.5/367.0 s, but leave scores of
**1.477/1.479**, above both controls.

## Step 2 - how the model's behaviour changed

The registered JOB-complex Index-Scan global slope changes from **0.049/0.026** to **0.053/0.122**.
Seed 9 retains the predicted `<0.08` flat response, but seed 10 crosses the `>0.12` refutation line;
the prediction that both seeds would remain below 0.08 therefore fails without a replicated slope
increase. Curve L1 improves from 0.268/0.256 to **0.160/0.231 dex**, and the dominant prediction mass
changes from 9.5/14.0% to **10.7/8.8%**.

The shape evidence is consistent with a strong ranking improvement whose local scan response remains
seed-sensitive. In seed 9 the post-break Index-Scan slope is 0.147 above 33 ms; in seed 10 it is 0.285
above 44 ms. The decisive loop loss falls in both seeds even though only seed 10 develops the registered
global slope, so this curve is not by itself the complete pathway from added data to the changed margins.

## Step 3 - whether the cause moved

The workload expansion is present exactly as planned: default roots contribute zero labelled point
lookups into tables >=1 GB, while complex plus hint-index roots contribute **313+122=435**. With no
representation or loss change in e045, the factorial isolates this added training support.

The exact-input model/oracle q50 changes from **3.194/1.088** in e020 seed 9 to **2.370/1.088**. This
crosses the `<2.7` refutation threshold rather than staying above the predicted 2.8; the unchanged
oracle shows that the model became better at using the same decoded inputs, rather than receiving more
runtime-identifying information. Actual Loops remains absent from the representation, but its residual
separator falls from 2.017x to **1.898x** on the same-seed reports. Hash spills and JIT remain derivable
modelling gaps and regime markers, respectively, rather than new evidence for the lookup result.

Thus the change did act through the named training-support cause: support expands, exact-input model
error falls while the input oracle is fixed, and the targeted decisive loss falls in both seeds. The
unexpected result is that explicit loop decomposition is not necessary for the data to improve these
true-card margins. The mixed Index-Scan slopes and remaining Actual-Loops separator show that the folded
representation still limits a clean per-loop response.

All scheduled seed-9 Step-3 stages and both seeds' card stages succeeded. As expected for a proxy,
counterfactual, feature-gap and input-gap artifacts exist only for seed 9.

## Explanation

Lookup-heavy training data alone teaches useful cost scale for repeated index work through signals already
available in the folded representation, including total cardinality, table statistics, plan context and
PostgreSQL cost. It cuts both aligned loop-vs-Hash tails and improves PO choices enough to lower total
true-card model loss in both seeds. This refutes the assumption that the 435 examples would be unusable
without a separate loop count.

The learned margins are brittle to cardinality substitution. Under PostgreSQL estimates, e045 incurs
roughly 0.7--0.8 ks of card loss, especially on JOB, overwhelming its 124--254 s reduction in true-card
model loss. The data-only cell is therefore a real framework finding but not a deployment candidate by
itself. The factorial implication is to inspect e044 for an interaction: explicit loops are useful only
if the combined cell preserves e045's lower total/loop loss while avoiding this card sensitivity and the
AP scan regression.

## Framework value

The 1.162 true-card score and 7/0 reference count hide two facts that only subplex exposes. First, the
control mechanism moved far more than predicted: training support alone removes 78--87% of the named
loop-vs-Hash loss and 25--57% of total model loss. Second, that improvement is not robust to deployable
cards: card attribution shows 686--821 s of added loss, while seed comparison localizes stable gains to
PO and stable regressions to AP. The curve and exact-input reports further show a genuine improvement in
using existing inputs without a consistently repaired Index-Scan response.

The framework still cannot attribute the result to particular added lookup examples or separate the
complex and hint-index workloads: the 435 count is coverage, not training-example influence on each
decisive margin. A workload-aware before/after support and influence report is needed to connect added
twins and their labels to changed selected-vs-optimal margins; this e045-specific proposal is recorded
in `autoloop/SUBPLEX_FEEDBACK.md`.
