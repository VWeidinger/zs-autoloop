# e036-true-card-repl: analysis

## Verdict

**Inconclusive:** the true-card loop regrets and both deployable `card_injection` scores replicated, but the preregistered JOB-complex Index-Scan slope refuted the named mechanism; on the diagnostic true-card track e036 is 5 better / 2 worse than the Zero-Shot reference.

## Step 1 - where selection changed

The registered selection quantities all passed their thresholds, but this did not extend to every benchmark:

| quantity | reference | e020 seed 9 | e036 seed 10 | prediction |
|---|---:|---:|---:|---|
| true-card JOB loop-vs-Hash lost s | 119.19 | 20.49 | **36.27** | <60: pass |
| true-card JOB-complex loop-vs-Hash lost s | 224.94 | 21.51 | **22.95** | <80: pass |
| true-card JOB / JOB-complex wrong picks | 82 / 21 | 46 / 6 | **49 / 6** | replication |
| PostgreSQL-card score | 1.804 for e000 | 1.603 | **1.606** | <1.72: pass |
| MCV-corrected score | 1.667 for e000 | 1.443 | **1.413** | <1.55: pass |

Against the reference, e036's true-card ratios are JOB-light 1.013, JOB 1.341, JOB-complex 1.609, AP 1.179, AP-aggregate 1.063, PO 1.532 and PO-index 1.433: five wins and two losses. E020 was 1.021/1.329/1.869/1.101/1.063/1.206/1.329, so seed 10 improved JOB-complex but lost substantial PO and PO-index ground.

The fair PostgreSQL-card track scores 1.606 with ratios 1.186/1.836/6.947/1.179/1.063/1.090/1.330 in the same benchmark order: five better, one same and one worse than the Zero-Shot reference. It is essentially tied with PostgreSQL's 1.616 but remains 8.8% above the 1.476 SUMO reference. The separate MCV track scores 1.413; it changes JOB/JOB-complex to 1.537/3.393 while the other five ratios stay fixed.

The true-card JOB flips remain tail-effective: versus the reference, e036 improves/worsens 62/15 statements for -156.60 s, close to e020's 58/15 and -159.22 s. JOB-complex is 18/3 for both seeds, with net changes -288.33 s and -274.25 s. The major side effect is PO: wrong picks rise 33 to 54 from e020, and Index-Nested-Loop-vs-Hash loss rises 41.22 to 139.87 s.

## Step 2 - how the model's behaviour changed

The registered JOB-complex Index-Scan response did not replicate. E020 has a breakpoint at 57.0 ms followed by slope **0.247** and a fitted long-segment bias of 1.22x under. E036 instead fits one nearly flat segment across 0.024--34,368 ms, predicted around 345 ms, with slope **0.026**. This crosses the `<0.08` refutation line. Because there is no longer a fitted long segment, the comparable long-runtime detector is the 759--17,998 ms band: it is **6.0x under**, also crossing the `>3.5x` refutation line.

This flattening is consistent with the Step-1 trade-off. JOB-complex loop regret remains small because six tail choices happen to rank well, but PO systematically selects underestimated Index Nested Loops. Thus the score-level replication does not establish a stable subplan response.

## Step 3 - whether the cause moved

The negative control passed in structure: e020 and e036 use the same decoded fields, have the same 601/1,713 feature-identical groups with >=3x runtime spread, and JIT remains the top raw-plan gap (`jit_present` runtime-at-risk 0.1501 to 0.1511). No new input explains the gain. The exact-input oracle q50 is unchanged at 1.088, while model q50 changes 3.194 to 2.234; `jit_paid_here` risk worsens 0.0436 to 0.0702. These are learned-response changes between seeds, not added information.

More directly, the named card-response mechanism weakens. Lookup Index-Scan est-card elasticity falls **0.086 to 0.008** against 0.432 truth; lookup Index-Only-Scan moves -0.045 to 0.020 against 0.390 truth. True-card supervision therefore replicates the deployable selection scores, but seed 10 does not act through the parent's improved JOB-complex scan curve. The causal claim is inconclusive.

The true-card IMDB 200k q50 is 1.135 versus e020's 1.132 and the 1.751 guard, so the guard passes comfortably.

## Explanation

Removing PostgreSQL cardinality noise during training is a reproducible score-level lead: with PostgreSQL cards restored at test time, two seeds score 1.603 and 1.606, and MCV correction improves them to 1.443 and 1.413. True-card test-time loop-vs-Hash regret also remains far below the reference.

Subplex nevertheless rejects the stronger explanation that this works by reliably restoring the long Index-Scan response. Seed 10 is flatter than seed 9 and nearly ignores lookup cardinality, while favorable JOB tail margins coexist with a 98.65-s increase in PO Index-Nested-Loop-vs-Hash regret. The next round should retain true-card training as the base, judge it on PostgreSQL/MCV cards, and add robustness to estimated-card noise or otherwise stabilize operator/card response; the oracle true-card score is not the deployment target.

## Framework value

The score and `card_injection` alone would label this a clean replication. Subplex showed the important qualification: the same deployable score can coexist with a refuted scan slope, collapsed lookup elasticity, and a large PO tail regression. It also ruled out a new decoded input as the explanation and separated model-use error from the fixed exact-input oracle.

The framework falls short on the deployable interventions: `card_injection.csv` reports benchmark ratios and q-errors but does not emit selected/optimal plans, flips or decisive-node diagnoses for PostgreSQL and MCV cards. Consequently it cannot localize which margins produce 1.606 versus 1.413; a concrete extension is recorded in `autoloop/SUBPLEX_FEEDBACK.md`.
