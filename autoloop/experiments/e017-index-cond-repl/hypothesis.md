# e017-index-cond-repl

## Step 1 - where selection fails (subplex step 1)

The reference AP loses 138.06 s on Index-vs-Seq with 0% >10x cardinality error. E011 reduced this
to 39.53 s and scored 1.546 (7/0), but it has only seed 9 and therefore is not yet a result.

## Step 2 - what the model does there (subplex step 2 = step4 code)

E000's JOB Index Scans are flat near 136 ms over 0.003--9,749 ms and long scans are 4.4x low. E011
removed that long-scan bias band, although its plateau stayed near 134 ms.

## Step 3 - why: which input or training cause (subplex step 3)

E011 lookup Index/IOS est-card elasticity was only 0.085/0.012 versus 0.432/0.390 true, so the score
gain did not follow the preregistered cardinality-response cause. Replication distinguishes a stable
index-condition discrimination effect from seed noise; the framework still lacks a direct flag toggle.

## Change

Exact seed-10 replication of e011's `PostgresEstWithIsIndexCond` recipe and committed lowercase
boolean encoding fix, on branch `agent/e017-index-cond-repl`. No model or data factor changes.

## Predicted framework change

| step | quantity (file) | now | predicted | refuted if |
|---|---|---:|---:|---:|
| 1 | AP Index-vs-Seq lost s (`summary.json`) | 138.06 ref; 39.53 e011 | <90 | >140 |
| 2 | JOB long Index-Scan bias (`curve.txt`) | 4.4x ref; absent e011 | <3.5x | >4.5x |
| 3 | lookup Index/IOS est-card elasticity | 0.085/0.012 e011 | both <0.15 (non-cause replicates) | either >0.30 |
| - | score / q50 guard | 1.546 / 1.268 e011 | <1.72 / <1.751 | >1.804 / >1.751 |

## Smoke test

The exact e011 branch previously passed 8 focused encoding/JIT tests and a one-epoch CPU train,
checkpoint, and prediction smoke test. This replication changes only the harness seed.
