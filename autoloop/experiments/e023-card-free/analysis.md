# e023-card-free: analysis

## Verdict

**Refuted as a plan-selection improvement.** Cardinality invariance and part of the predicted wrong-card
scan-bias correction were confirmed, but JOB/JOB-complex loop-vs-Hash regret did not improve; the score
worsened 1.808 -> 2.470 (+36.6%), with 1 better / 6 worse benchmarks against the reference.

| benchmark | reference | true-card e020 | card-free e023 | e023 verdict |
|---|---:|---:|---:|---|
| JOB-light | 1.077 | 1.021 | 1.537 | worse |
| JOB | 2.353 | 1.329 | 3.859 | worse |
| JOB-complex | 6.928 | 1.869 | 10.086 | worse |
| AP | 1.507 | 1.101 | 1.218 | better |
| AP-aggregate | 1.473 | 1.062 | 1.667 | worse |
| PO | 1.186 | 1.206 | 2.594 | worse |
| PO-index | 1.367 | 1.329 | 1.782 | worse |

IMDB 200k q50 was 1.482 versus 1.251 reference (1.18x), below the 1.751 guard. The run finished;
report, curve and counterfactual outputs are present, and both stages recorded in `stages_status.json` passed.

## Step 1 - where selection changed

The preregistered JOB loop-vs-Hash loss was 69.67 + 49.52 = 119.19 s. It became
167.41 + 87.88 = **255.29 s** (+114%); wrong picks changed 82 -> 80. Against the reference, 31
statements improved, 46 worsened and 31 stayed the same (+235.68 s net). The largest regressions were
steps 19/20/2 at +24.13/+23.61/+21.34 s.

JOB-complex loop-vs-Hash loss was 123.75 + 101.19 = 224.94 s and became
138.44 + 106.23 = **244.67 s** (+8.8%); wrong picks rose 21 -> 27. Only 3 statements improved, 11
worsened and 16 stayed the same (+170.89 s); steps 15 and 28 alone added 59.80 and 39.14 s. Thus neither
benchmark met the predicted >15% improvement. The >10x decisive-card-error shares fell only from
75.6/90.5% to 72.5/85.2%.

The control trade-off was broad, not a JOB-only cost: AP improved 1.507 -> 1.218 even though wrong picks
rose 95 -> 114 and Index-Scan-vs-Seq-Scan loss was still 36.43 s. PO wrong picks rose 35 -> 77 and
Index-Nested-Loop-vs-Hash loss reached 405.20 s; PO-index stayed at 64 wrong picks but its ratio worsened
1.367 -> 1.782.

## Step 2 - how the model's behaviour changed

On the E000 wrong-card long Index-Scan slice, JOB's 4.39x (0.643 dex) underprediction band disappeared:
the after curve no longer found a >2x long-runtime underprediction band and instead acquired slope 0.30
above 46 ms. On a fixed copy of the preregistered runtime band, the geometric-median bias was
4.39x -> 2.17x, 0.307 dex closer. This met the 0.2-dex prediction.

JOB-complex improved less. Its curve finding moved 4.80x -> 3.17x under (0.681 -> 0.502 dex), only
0.180 dex closer and just short of the target; the wrong-card Index-Scan slice remained a ~227 ms
plateau over 0.048--34,368 ms with slope 0.07. A fixed-band comparison gives 4.90x -> 2.59x
(0.276 dex), so the direction is robust but the preregistered curve statistic narrowly missed.

The wider complex-workload diagnosis remained poor: predictions used only 23% of the true dynamic range,
never went below 132.66 ms, and the overall Index-Scan slope was 0.02. Removing cards corrected one
long-scan bias without supplying a generally discriminative runtime response.

## Step 3 - whether the cause moved

The changed input acted exactly as designed. E000 lookup Index-Scan/Index-Only-Scan causal est-card
elasticity was 0.054/0.021 (x100 response 0.330/0.340); e023 was **0/0** for both the +-1 dex and x100
interventions. Propagated leaf-card and loops-plus-card interventions were also exactly zero. This
confirms the preregistered invariance target.

`input_gap.txt` shows why invariance did not improve ranking. Decoded exact-input groups' median actual-runtime
spread rose 2.51x -> 8.11x, and the runtime share in groups spread by >=3x rose 5.4% -> 9.9%.
The exact-input leave-one-out oracle worsened from q50/q90 1.100/10.185 to 1.178/38.502, while model q50
worsened 2.256 -> 3.009. Within identical card-free inputs, omitted PostgreSQL `est_card` still varied on
33.4% of runtime and separated runtime by 6.80x (partial R2 0.380). Statistics plus the literal sketch did
not replace the useful discrimination carried by PostgreSQL estimates.

The missing-feature scan still ranked JIT as a regime marker and hash batches/spills as derivable
modelling gaps; neither explains the card-free intervention. The named causal change was therefore real,
but it removed information faster than direct selectivity learning recovered it.

## Explanation

The change did act through the named cause: predictions became exactly invariant to cardinality and the
wrong-card long-scan bias improved. That local correction did not propagate to better decisive rankings.
The decoded card-free representation collapsed plans with materially different runtimes onto identical inputs,
especially at joins and loop alternatives. Consequently JOB loop-vs-Hash regret rose, and PO developed
large Index-Nested-Loop-vs-Hash failures even where decisive cardinality error was small. AP's tail gain
was the exception, not evidence that the model learned general selectivity.

The cardinality ladder is therefore asymmetric: true cards give 1.249, PostgreSQL cards 1.808, and no
cards 2.470. PostgreSQL cardinalities are often wrong at JOB decisive nodes, but they remain valuable
signals; deleting them is worse than learning a robust correction or augmenting them with independently
supervised selectivity features. Do not replicate or promote pure card-free e023.

## Framework value

The score alone says card-free failed. Subplex showed the sharper result: the intended invariance and a
local wrong-card scan correction succeeded, while exact-input ambiguity and decisive loop/operator losses
grew. That separates "PostgreSQL cards are brittle" from the false conclusion that they can simply be
removed.

Subplex could not directly decode or intervene on the new 16-bin literal sketch: `input_gap.txt` still
describes filter literals as dropped. It therefore cannot say whether the sketch was unused, collided, or
was structurally overwhelmed. A schema-aware literal-sketch signature and literal-only intervention is
proposed in `SUBPLEX_FEEDBACK.md`.
