# e004-log-card

## Step 1 - where selection fails (subplex step 1)

The pp3 reference makes 82/108 wrong JOB picks; decisive `Index Nested Loop vs Hash Join` and
`Nested Loop vs Hash Join` choices lose 69.67 s and 49.52 s, and 75.6% of decisive nodes have >10x
cardinality error. JOB-complex has 21 wrong picks, loses 123.75 s and 101.19 s on the same two loop
pairs, and has 90.5% >10x card error (`_reference/ref-zs-pg_opt/report/summary.json`).

## Step 2 - what the model does there (subplex step 2 = step4 code)

On JOB, Index Scans from 0.003–11,330 ms are predicted near 771 ms with slope approximately zero;
41.4% sit at the 741 ms mass point. On JOB-complex, Index Scans from 0.024–34,368 ms are predicted
near 776 ms with slope zero, and the material 1,590–17,998 ms band is underpredicted 4.4x
(`subplex_job*_w_optimal_w_idxs/curve.txt`).

## Step 3 - why: which input or training cause (subplex step 3)

Linear RobustScaler statistics map Index-Scan `est_card` 1–100,000 into only about -0.05–0.05.
Step 6 finds est-card elasticity 0.000 at Index/Index-Only scan roots versus 0.03/0.71 true, and calls
this resolution loss. The model receives the cardinality but cannot resolve the range that separates
lookup and full scans.

## Change

On `agent/e004-log-card`, enable `use_log_input_card`. The flag remains default-off. Its scaler is
fixed so logged cardinalities are centered at the training median and represented in base-10 decades;
it no longer logs values and then applies the incompatible raw-cardinality scaler. No feature or data
is added.

## Predicted framework change

| step | quantity (file) | now | predicted | refuted if |
|---|---|---:|---:|---:|
| 1 | JOB INL/NL-vs-Hash lost s (`summary.json`) | 119.19 s | < 85 s | > 110 s |
| 1 | JOB-complex INL/NL-vs-Hash lost s | 224.94 s | < 165 s | > 210 s |
| 2 | JOB Index Scan mass at 741 ms (`curve.txt`) | 41.4% | < 25% | > 35% |
| 2 | JOB-complex long Index Scan bias | 4.4x under | < 2.8x under | > 4.0x under |
| 3 | Index/IOS est-card elasticity (`comparison.csv`) | 0.000 (truth 0.03/0.71) | positive; IOS > 0.15 | IOS < 0.05 |
| - | JOB / JOB-complex ratios; q50 guard | 2.353 / 6.928; 1.251 | < 2.10 / < 6.30; <= 1.75 | neither improves or guard fails |

## Smoke test

`uv run --frozen pytest -q tests/test_zeroshot_log_card_scaling.py` passed. A one-epoch CPU run with
`use_log_input_card`, 8/2 non-IMDB train/val plans, and a 10-plan non-IMDB test set completed training,
validation, checkpointing and prediction (exit 0).
