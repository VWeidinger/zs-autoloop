# e047-loop-aware-full: analysis

## Verdict

**Refuted as a longer-training confirmation, despite retaining strong selection in both seeds.** All
registered Step-1, Step-3 and deployable-score thresholds pass, but the registered JOB-complex
Index-Scan slope changes from 0.177 in parent seed 10 to **-0.650**, crossing the explicit `<=0.05`
refutation line. The score therefore cannot confirm preservation of the named curve mechanism in every
seed. The nominal 100-epoch promotion also early-stops at epochs 39/38, only one epoch after e044's
38/37, so it does not provide a substantive long-training test. Against the fixed Zero-Shot reference,
both true-card seeds still win all seven benchmarks.

| benchmark | reference | e047 s9 / s10 | verdict |
|---|---:|---:|---|
| JOB-light | 1.077 | 1.043 / 1.020 | better / better |
| JOB | 2.353 | 1.253 / 1.175 | better / better |
| JOB-complex | 6.928 | 1.174 / 1.201 | better / better |
| AP | 1.507 | 1.082 / 1.166 | better / better |
| AP-aggregate | 1.473 | 1.114 / 1.104 | better / better |
| PO | 1.186 | 1.019 / 1.037 | better / better |
| PO-index | 1.367 | 1.106 / 1.212 | better / better |

The diagnostic true-card mean score is **1.120**, versus 1.125 for e044; the 0.5% change is noise.
The fair PostgreSQL-card scores improve from e044's 1.301/1.347 to **1.261/1.339**, and repaired-card
scores from 1.220/1.315 to **1.167/1.287**. Both pass the registered `<=1.40` threshold per seed and
beat the 1.476 SUMO reference. IMDB 200k q50 is **1.123/1.114**, below the
`1.4 * 1.251 = 1.751` guard.

## Step 1 - where selection changed

The selection-level quantities are retained relative to e044 and remain far better than the aligned
e020/e036 controls:

| quantity, seed | aligned control | e044 parent | e047 | prediction | result |
|---|---:|---:|---:|---:|---|
| (I)NL-vs-Hash loss, s9 | 92.12 s | 13.39 s | **11.01 s** | <25 s | pass |
| (I)NL-vs-Hash loss, s10 | 238.24 s | 7.32 s | **4.59 s** | <25 s | pass |
| total model loss, s9 | 312.1 s | 217.5 s | **183.3 s** | <260 s | pass |
| total model loss, s10 | 442.0 s | 173.2 s | **203.0 s** | <260 s | pass |

JOB wrong picks change from 41/36 in e044 to **37/43** in e047, while JOB-complex stays at **4/4**.
The low lost seconds therefore come from margins and which errors remain, not a uniformly lower miss
count. Selected Index-Scan-vs-Seq-Scan loss improves from 43.56/52.42 s to **15.54/48.12 s**, so the
retained loop result is not cancelled by the large AP failure of the loop-input-only control.

Against the aligned e020/e036 controls, `seed_compare.txt` finds robust gains in JOB (13 queries,
19.17 s won versus 8 queries, 4.01 s lost), JOB-complex (3, 28.87 s versus 1, 4.78 s), PO (28,
51.42 s versus 5, 3.74 s), and PO-index (19, 15.90 s versus 7, 3.15 s). AP-aggregate remains the
stable benchmark-level side effect: its 1.109 mean is worse than the 1.063 control mean even though it
is much better than the fixed Zero-Shot reference.

## Step 2 - how the model's behaviour changed

The registered JOB-complex Index-Scan global slope does not survive both seeds:

| aligned seed | control | e044 parent | e047 | predicted | result |
|---|---:|---:|---:|---:|---|
| seed 9 | 0.049 | 0.245 | **0.230** | >0.10 | pass |
| seed 10 | 0.026 | 0.177 | **-0.650** | >0.10; refuted if <=0.05 | **refuted** |

Seed 9 broadly retains the parent shape: its curve is flat only to 54 ms and then rises with slope
0.63; Index-Scan L1 is 0.192 dex and the dominant mass falls from 15.4% to 7.2%. Seed 10 instead has
a fitted **-1.99** slope from 21.8 to 34,368 ms on a slice carrying 41.5% of runtime. Its Index-Scan
L1 worsens from 0.261 to **1.066 dex**, spread grows to 5.3x, and 12.8% of estimates form one mass.

This is not a harmless calibration miss: it is the exact preregistered repeated-lookup response. Yet
the seed-10 selected loop-vs-Hash loss remains only 4.59 s and JOB-complex ratio 1.201. Thus the good
selection result did not require the predicted global Index-Scan slope in this seed, and the promotion
cannot be called a causal confirmation.

## Step 3 - whether the cause moved

On seed 9, exact-input model/oracle q50 changes from **2.450/1.087** in e044 to
**1.852/1.087**, passing model `<2.8` and oracle `<=1.15`. The fixed oracle with lower model error
shows improved use of the decoded information, rather than improved input resolution. The missing-input
scan does not supply a competing explanation: JIT remains a regime marker at 0.1477 runtime-at-risk
(0.1470 in e044), while peak memory changes from a derivable gap to no effect.

The loop-specific residual does not improve: the Actual-Loops separator rises from **2.247x to
2.353x**. As in e044/e046, subplex does not semantically map or ablate `log_num_loops` and
`log_card_per_loop`; its `loops_only_x10` intervention still labels loops a non-input and perturbs the
wrong field. Step 3 is run only for seed 9 by policy, so there is no exact-input or field-response evidence
for the seed whose curve inverted. All scheduled seed-9 Step-3 stages and both seeds' card stages succeeded.

## Explanation

The 100-epoch cap retains the useful selection-level interaction found in e044: both seeds keep very low
(Index) Nested-Loop-vs-Hash loss, total model loss below 260 s, and PostgreSQL/repaired-card scores below
1.40. The fair deployable scores improve slightly, and exact-input error improves strongly in seed 9.

It does not establish that longer training preserves the named mechanism. Validation early stopping fires
after 20 non-improving epochs at 39/38, versus 38/37 in the parent, so the nominal full run barely extends
training. More importantly, seed 10 develops a severe long-Index-Scan slope inversion while its decisive
loop loss stays low. The selected plans are therefore robust to a broad subplan-shape regression, but the
registered causal chain from loop-aware response to the score does not hold across seeds.

Keep e044/e047's recipe as the leading candidate on outcome evidence, but do not treat the longer cap as a
confirmed promotion or use e047's 0.5% score change as evidence. The single-field e048/e049 controls are
needed to assign the benefit; any later full test must address early stopping if it is meant to test a
genuinely later checkpoint.

## Framework value

The 1.120 score and 7/0 benchmark row alone make e047 look like an unqualified promotion. Subplex shows
the more useful result: decisive loop loss, total model loss and both deployable-card tracks remain strong,
but the exact registered curve mechanism fails dramatically in seed 10. It also shows that this failure
does not currently decide the loop-vs-Hash picks, separating selection-margin robustness from global
subplan calibration. The training log adds that the nominal full run barely trained longer at all.

The framework still falls short at the decisive causal point. Step 3 exists only for seed 9, and neither
the decoded-input signature nor counterfactuals recognize the two custom loop fields. It therefore cannot
say which field preserves the good seed-10 margins while the global curve inverts. An all-seed,
schema-aware curve/feature-ablation proposal is appended to `autoloop/SUBPLEX_FEEDBACK.md`.
