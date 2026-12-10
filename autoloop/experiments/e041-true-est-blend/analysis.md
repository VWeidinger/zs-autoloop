# e041-true-est-blend: analysis

## Verdict

**Refuted.** Continuous true-to-PostgreSQL card blending worsens every registered deployable track:
the PostgreSQL-card score is 1.872/1.826 (mean 1.849), above the 1.68 refutation line, and the
repaired-card score is 1.701/1.671 (mean 1.686), above 1.58 in both seeds. The diagnostic true-card
evaluation still wins 4/3 benchmarks against the historical PostgreSQL-card Zero-Shot reference,
but its mean score worsens from 1.271 for e020/e036 to 1.461.

| true-card benchmark | reference | e020/e036 mean | blend s9 / s10 | blend mean vs reference |
|---|---:|---:|---:|---:|
| JOB-light | 1.077 | 1.017 | 1.053 / 1.037 | 1.045, better |
| JOB | 2.353 | 1.337 | 1.485 / 1.646 | 1.566, better |
| JOB-complex | 6.928 | 1.739 | 1.757 / 1.744 | 1.751, better |
| AP | 1.507 | 1.140 | 1.622 / 1.738 | 1.680, worse |
| AP-aggregate | 1.473 | 1.063 | 1.593 / 1.666 | 1.629, worse |
| PO | 1.186 | 1.369 | 1.221 / 1.613 | 1.417, worse |
| PO-index | 1.367 | 1.381 | 1.245 / 1.335 | 1.290, better |

The IMDB 200k q50 guard passes at 1.146/1.156, below `1.4 * 1.251 = 1.751`.

## Step 1 - where selection changed

Every preregistered deployment quantity misses its prediction. PostgreSQL-card score moves from
1.603/1.606 to **1.872/1.826** (mean 1.849, predicted <1.56), and PostgreSQL-card JOB score moves
from 3.926/3.572 to **4.188/3.782** (mean 3.985, predicted <3.5). PostgreSQL-card JOB-complex
moves from 7.257/6.947 to **8.254/7.042** (mean 7.648, predicted <6.4), crossing the >7.5 mean
refutation line. The repaired/MCV score moves from 1.443/1.413 to **1.701/1.671**, missing <=1.50
and crossing >1.58 in both seeds.

The other PostgreSQL-card ratios for s9/s10 are JOB-light 1.212/1.038, JOB 2.125/2.030,
AP 1.622/1.738, AP-aggregate 1.593/1.666, PO 1.132/1.166 and PO-index 1.293/1.351.
Thus continuous exposure does not trade a local JOB-complex gain for another benchmark; it loses
on the aggregate deployment score and especially on both AP benchmarks.

On the ordinary true-card Step-1 reports, JOB wrong picks rise from 46/49 in the aligned controls
to **51/52**, and JOB-complex changes from 6/6 to **5/7**. The all-benchmark decisive-pair report
shows Index-Scan-vs-Seq-Scan loss exploding from 31.70/59.63 s to **375.52/460.68 s**. In
`seed_compare.txt`, AP has 16 robust gains worth 11.48 s but 39 robust losses worth 148.86 s;
AP-aggregate has 9 gains worth 4.22 s but 62 losses worth 180.51 s. JOB-complex has no robust gain
and one robust loss worth 1.99 s.

Cardinality attribution separates the regression. Total true-card **model loss** rises in both
aligned seeds from 312.1/442.0 s to **671.2/880.1 s**. Switching to PostgreSQL cards adds
399.4/370.9 s before and **588.7/213.0 s** after, an opposing seed effect rather than a robust
reduction. The mean regression is therefore overwhelmingly model loss, not cardinality loss.

## Step 2 - how the model's behaviour changed

The registered true-card JOB-complex Index-Scan slope/mass is 0.049/9.5% for e020 and
0.026/14.0% for e036. Continuous blending gives **0.020/24.5%** and **0.000/17.1%**. Both seeds
miss the predicted slope >0.08 and mass <15%; seed 10 also fires the literal slope <=0 refutation
condition. Instead of filling the path between card endpoints, the model makes Index Scans flatter
and concentrates more predictions at one value.

The seed-9 curve is flat around 105--116 ms up to 467 ms of actual runtime before a 0.83 slope;
seed 10 is globally flat around 119 ms. Seed-9 `shape.txt` also reports that the model uses only
41% of the runtime dynamic range. These behaviors agree with the worsened AP margins and reject
the proposed smooth interpolation mechanism.

## Step 3 - whether the cause moved

The preregistered exact-input model/oracle q50 was 2.234/1.088 in e036. It becomes
**3.158/1.088** for e041 seed 9: the oracle is unchanged, but the model crosses the >3.0
refutation line rather than improving below 2.5. The same-seed e020 control is 3.194/1.088, so the
after-value is inside the large control seed spread; it is not evidence of a robust improvement.

The decoded global `est_card` response does rise from 0.381 in same-seed e020 and 0.285 in e036 to
**0.455 dex/SD**, but the runtime response is 1.159 and subplex still labels the input ignored.
More importantly, this global movement does not reach the registered JOB-complex Index-Scan curve
or the deployable rank margins. The seed-9 watchlist finds a new failure absent from both controls:
111 Hash Joins and 95 Merge Joins collapse to approximately zero prediction while carrying 2.17%
and 1.48% of runtime. The gap scan still identifies JIT as a regime marker and hash spills as
derivable, not a new missing input caused by this change.

All seed-9 causal stages and both seeds' card stages succeeded. By proxy policy, seed 10 has no
counterfactual, missing-feature or decoded-input report.

The change therefore did **not** act through the named cause. It increases average card sensitivity,
but does not improve exact-input use, the local scan response, or estimated-card selection.

## Explanation

Continuous interpolation supplies card values between the true and PostgreSQL endpoints, but a
root-runtime loss does not require useful behavior along that path or preserve margins between
alternative plans. The model reacts somewhat more to cardinality globally while its hard
JOB-complex Index Scans become flatter and its true-card model loss nearly doubles. The dominant
side effect is a large Index-Scan-vs-Seq-Scan regression on AP/AP-aggregate, plus a seed-9 join
prediction collapse. Restoring PostgreSQL cards then adds a mixed, seed-dependent loss and makes
the preregistered JOB-complex ratio worse on average.

Do not promote or combine continuous card blending. Retain fixed true-card training as the base;
the next change should target the measured loop-lookup model loss with explicit per-loop inputs and
training support for big-table lookups, as directed by the supervisor review.

## Framework value

The true-card score of 1.461 and 4/3 benchmark count alone obscure the deployment failure. Subplex
shows that every deployable threshold is refuted, the targeted Index-Scan slope/mass moves backward,
and the added seconds come mostly from model loss rather than from PostgreSQL's estimates.
`seed_compare.txt` further shows that no JOB-complex gain survives both seeds, while the AP losses do.
The watchlist exposes the otherwise hidden near-zero join predictions.

The framework still lacks deployment-card Step-2 curves and Step-1 flips/decisive nodes, and causal
input artifacts exist for only the first seed. It can therefore show that interpolation failed, but
not directly trace the PostgreSQL-card margins along alpha between the two endpoints. The existing
e036 and e038/e042 proposals in `SUBPLEX_FEEDBACK.md` already request card-intervention Step-1 output
and all-seed causal reports, so no duplicate proposal is added.
