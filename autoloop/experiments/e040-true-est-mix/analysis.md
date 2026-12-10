# e040-true-est-mix: analysis

## Verdict

**Refuted.** The regenerated subplex artifacts confirm that coherent 50/50 true/estimated-card
training does not improve deployment: the PostgreSQL-card score is 1.619/1.758 (mean 1.689), worse
than the fixed true-card controls' 1.603/1.606 and above the preregistered 1.68 refutation line. The
true-card evaluation wins 5/2 benchmarks against the historical Zero-Shot reference, but its mean
score also worsens from 1.271 for e020/e036 to 1.343.

| true-card benchmark | reference | e020/e036 mean | mix s9 / s10 | mix mean vs reference |
|---|---:|---:|---:|---:|
| JOB-light | 1.077 | 1.017 | 1.051 / 1.024 | 1.037, better |
| JOB | 2.353 | 1.337 | 1.552 / 1.606 | 1.579, better |
| JOB-complex | 6.928 | 1.739 | 1.516 / 1.778 | 1.647, better |
| AP | 1.507 | 1.140 | 1.067 / 1.101 | 1.084, better |
| AP-aggregate | 1.473 | 1.063 | 1.216 / 1.481 | 1.349, better |
| PO | 1.186 | 1.369 | 1.293 / 1.507 | 1.400, worse |
| PO-index | 1.367 | 1.381 | 1.349 / 1.519 | 1.434, worse |

The IMDB 200k q50 guard passes at 1.177/1.188, below `1.4 * 1.251 = 1.751`.

## Step 1 - where selection changed

Every preregistered deployment quantity misses its prediction. PostgreSQL-card score moves from
1.603/1.606 to **1.619/1.758** (mean 1.689, predicted <1.56), and JOB score moves from
3.926/3.572 to **3.651/4.481** (mean 4.066, predicted <3.5). JOB-complex changes from
7.257/6.947 to **5.932/7.692**: its mean improves from 7.102 to 6.812, but misses <6.5 and the
gain does not hold for seed 10. The other PostgreSQL-card ratios for s9/s10 are JOB-light
1.193/1.019, JOB 2.248/2.611, AP 1.069/1.101, AP-aggregate 1.216/1.481, PO 1.103/1.166 and
PO-index 1.279/1.336.

The repaired-card score is **1.474/1.585** (mean 1.530), worse than 1.443/1.413 (mean 1.428) and
above the <=1.50 retention target. The second seed also crosses the >1.58 per-run line.

On the regenerated true-card Step-1 reports, JOB wrong picks change from 46/49 to **53/63** and
loop-vs-Hash lost seconds from 20.49/36.27 to **67.77/31.64**; this is not a seed-stable gain.
JOB-complex wrong picks change from 6/6 to **5/7**, while loop-vs-Hash loss improves in both seeds
from 21.51/22.95 s to **11.27/14.31 s**. `seed_compare.txt` nevertheless places JOB-complex's
aggregate ratio within the control seed spread. It finds only two robust JOB gains worth 1.20 s
against eight robust losses worth 7.45 s, versus two robust JOB-complex gains worth 9.28 s and one
loss worth 1.99 s. AP-aggregate has 50.46 s of robust losses against 7.07 s of gains.

The new cardinality attribution separates the failure: total true-card **model loss** rises in both
aligned seeds, from 312.1/442.0 s to **430.3/632.8 s**. Switching to PostgreSQL cards adds
399.4/370.9 s before and **409.3/320.7 s** after, a mixed change. Thus endpoint mixing worsens the
model itself and does not robustly reduce the loss caused by estimated cardinalities.

## Step 2 - how the model's behaviour changed

The preregistered true-card JOB-complex Index-Scan slope/mass is 0.049/9.5% for e020 and
0.026/14.0% for e036. The regenerated mix curves give **0.026/23.8%** and **0.015/25.1%**.
Both seeds miss the predicted >0.05 slope and <15% mass: endpoint exposure enlarges the dominant
prediction mass rather than restoring cardinality response. The literal refutation conjunction
(`slope <= 0` and mass >20%) does not fire because the slopes remain slightly positive, but the
predicted movement is absent.

Index-Scan curve L1 improves from 0.268/0.256 dex to **0.208/0.083 dex**. This is calibration, not
the targeted response: seed 9 is flat below 102 ms before a 0.258 post-break slope, and seed 10 is
globally flat. It therefore does not explain a deployment improvement.

## Step 3 - whether the cause moved

For seed 9, exact-input model/oracle q50 changes from **2.234/1.088** in the named e036 control to
**2.281/1.088**. It satisfies the loose model <2.6 and unchanged-oracle prediction, but model use
does not improve; the result is also inside the wider control range set by e020's 3.194/1.088.

The decoded response to `est_card` moves only from 0.285 to **0.309 dex/SD**, versus 1.159 in the
runtime; subplex still labels the input ignored (response ratio 0.266), and e020 was already at
0.381. The missing-feature picture is likewise unchanged: JIT remains the leading regime marker
at 0.1530 runtime-at-risk versus 0.1511 in e036, while derivable hash-spill risk is 0.0805 versus
0.0550 (and 0.0828 in e020). All seed-9 stages succeeded; by policy seed 10 has Step 1, Step 2 and
card tracks but no causal-input artifacts.

The change therefore did **not** act through the named cause. Exposure to both card endpoints did
not sharpen the Index-Scan response or close the decoded model-use gap, and its limited seed-9
PostgreSQL-card JOB-complex gain did not replicate.

## Explanation

A per-plan 50/50 choice presents two coherent input distributions, but it does not constrain the
ranking margins between them. The true-card curve becomes more concentrated and remains nearly
flat, while the decoded cardinality response stays far below the runtime response. Consistent with
that mechanism failure, total model loss grows in both seeds; estimated-card loss moves in opposite
directions. The largest estimate break also remains `keyword + movie_keyword`, costing
249.9/274.9 s before repair.

Do not promote or combine binary endpoint mixing. Keep fixed-order true-card training as the base;
the next intervention should target the measured loop-lookup model loss and expose loop count and
big-table lookup support, rather than adding more cardinality endpoint sampling.

## Framework value

The 1.343 true-card score and 5/2 result against the historical reference alone look favorable.
Subplex shows that the deployable score is 1.689, the registered response moves the wrong way, and
the all-seed attribution assigns the failure to increased model loss rather than a robust reduction
in cardinality loss. `seed_compare.txt` also prevents the seed-9 JOB-complex improvement from being
mistaken for a replicated result.

The framework still lacks deployment-card Step-2 curves and decoded-input reports, and Step 3 is
available for only the first seed. `card_injection` and attribution locate the score and seconds but
cannot show the PostgreSQL-card curve mechanism directly. The existing e036 and e038/e039 proposals
in `SUBPLEX_FEEDBACK.md` already request intervention-specific Step-1 output and all-seed causal
reports, so no duplicate proposal is added.
