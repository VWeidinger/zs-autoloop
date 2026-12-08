# e041-true-est-blend

## Step 1 - where selection fails (subplex step 1)

The endpoint mismatch is e036 true-card score 1.292 versus PostgreSQL-card 1.606; JOB-complex moves
1.609 -> 6.947 (`summary.json`, `card_injection.csv`). E000's wrong-card loop-vs-Hash pairs lose
108.46/182.19 s on JOB/JOB-complex.

## Step 2 - what the model does there (subplex step 2 = step4 code)

E036 compresses JOB-complex Index Scans to slope 0.026 and a 14.0% mass despite true inputs. Bernoulli
endpoint exposure (e040) may leave the path between true and PostgreSQL cards unconstrained; this run
tests a continuous log-card path as the single changed factor.

## Step 3 - why: which input or training cause (subplex step 3)

Card-free training proves cardinality cannot be removed (score 2.470), while true-only training proves
clean supervision transfers incompletely (PG-card 1.603/1.606). A single plan-wide interpolation
coefficient preserves a coherent tree and directly fills this unsupported input interval. Input-gap
q50/oracle 2.234/1.088 leaves model-use headroom.

## Change

Branch `agent/e041-true-est-blend` samples alpha uniformly per training plan and replaces every true-card
input by `expm1((1-alpha) log1p(true) + alpha log1p(PG))`. Validation/test inputs are unchanged and the
flag defaults off. This differs from e040 only in continuous rather than endpoint exposure.

## Predicted framework change

| step | quantity (file) | now | predicted | refuted if |
|---|---|---:|---:|---:|
| 1 | PostgreSQL-card score / JOB score (`card_injection_score.csv`) | 1.603--1.606 / 3.57--3.93 | <1.56 / <3.5 mean | score >1.68 mean |
| 1 | PG-card JOB-cx ratio (`card_injection.csv`) | 6.95--7.26 | <6.4 mean | >7.5 mean |
| 2 | true-card JOB-cx Index-Scan slope / mass (`curve.csv`) | 0.026; 14.0% e036 | >0.08; <15% | slope <=0 |
| 3 | exact-input model/oracle q50 (`input_gap.txt`) | 2.234 / 1.088 | model <2.5, oracle unchanged | model >3.0 |
| - | MCV score; true-card q50 guard | 1.413--1.443; 1.135 | <=1.50; <=1.751 | MCV >1.58 or guard fails |

## Smoke test

Endpoint and midpoint blend tests pass. A CPU one-epoch non-IMDB run exercised the continuous blend
through forward/backward and validation metrics; the shared tiny-slice plotting step was not modified.
