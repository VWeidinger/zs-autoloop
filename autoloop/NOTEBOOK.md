# Lab notebook (append-only; newest at the bottom)

Format per entry: `## <date> <round/experiment>` then ≤ 8 lines: what, numbers, verdict, next.

## 2026-11-26 setup (human)
- Baselines pulled from wandb into autoloop/baselines/. Selection peaks early (ep 4-41), val q-error late (ep 80-131).
- e000 (proxy) and e001 (full) baseline specs written by hand: they produce the like-for-like references incl. AP/PO.

## 2026-11-26 Round 1 diagnosis
- AP: PPV50-JIT loses 74.17 s on 81 Index Scan vs Seq Scan picks (95/222 wrong), selected error -0.212 dex, 0% >10x card error; pp3 is flat ~756 ms (slope 0.001, 71% at 741 ms).
- JOB: PPV50-JIT loses 58.78+41.45 s on (Index) NL vs Hash; 71/108 wrong and 83.1% decisive-node >10x card error. INL slope is 0.147, Index Scan 0.001.
- JOB-complex: PPV50-JIT loses 175.42+51.94+47.37 s on loop alternatives; selected error -1.383 dex and 90.0% >10x card error (ratio 6.82).
- PO/PO-idx: PPV50-JIT loses 21.14 s on INL vs Merge/Hash and 52.41 s on Merge vs Hash; selected errors -0.169/-0.062 dex but only 0/3.9% >10x card error, hence model bias.
- Cause: scan-root table elasticity is 0.002 vs 0.519 true; <1 ms subplans are 7.1% but 69.8% of SSE (+4.31 dex). At T2-d4, 37.7% have only unlabelled twins carrying 73.7% SSE; labelled roots are 1.7%.

## Harness problem
- CPU smoke test failed before collection: `uv run --frozen pytest -q src/ldb_models/tests/test_zeroshot_subplan_loss.py` in `worktrees/e003-subplan-loss`.
- Error: DGL could not read `/home/vweidinger/.dgl/config.json` (`PermissionError: [Errno 13] Permission denied`). Per policy, no environment workaround was attempted; no experiment specs were marked ready.

## Harness problem
- e000 run was marked `finished` with exit 0, but produced no evaluation or run-specific subplex output.
- Command: `bash /mnt/labstore/vweidinger/agent_zs-autoloop/runs/e000-baseline-pgopt-proxy-s9/inner.sh`.
- Error: `inner.sh: line 17: uv: command not found`; no analysis was attempted.

## 2026-12-02 Round 1 / e001 baseline full
- Unchanged baseline scored 1.767 vs 1.808 (-2.3%, noise): JOB 2.353->2.163, AP 1.507->1.616; 4 better / 1 worse / 2 same; IMDB q50 1.252 (guard ok).
- AP wrong picks fell 95->77 but `Index Scan vs Seq Scan` loss rose 138.06->170.73 s; JOB wrong picks fell 82->71 and INL-vs-Hash loss 69.67->44.19 s.
- The ~759 ms floor largely vanished (741 ms mass 31.8%->4.1%); complex curve L1 nevertheless worsened 0.147->0.480 dex.
- Seq Scan table-size elasticity moved 0.000->0.757 (truth 0.587); Index Scan card elasticity -0.000->0.287 (truth 0.245), but lookup scans stayed blind.
- Output-column n_distinct x10 violations worsened 34.8%->72.5%; table-size monotonic violations 12.7%->22.4%.
- Verdict: inconclusive seed/checkpoint variation; next experiments need predicted causal changes and must beat this >5% noise/trade-off pattern.

## Harness problem
- `python -m autoloop.harness leaderboard` failed writing `autoloop/LEADERBOARD.md` with `PermissionError: [Errno 13] Permission denied`; no workaround was attempted.

## 2026-12-02 Round 1 plan
- Keep the existing diagnosis; e000/e001 plus four seed-9 proxies use all 6 round slots (0 new full runs).
- e002 adds stratified scan-only labels: target AP Index-vs-Seq loss 138.06 -> <90 s and scan elasticity 0.002 -> >0.20.
- e003 adds x10 subtree QLoss: target complex 741-ms mass 31.8% -> <15% and AP/PO operator bias.
- e004 log-scales cardinalities in decades: target JOB/JOB-cx loop-vs-hash loss 119.19/224.94 -> <85/<165 s.
- e005 adds `est_loops`: target JOB-cx Nested Loop underprediction 8.4x -> <4x and loop elasticity >0.15.
- All are proxy-only, one-factor tests; promote none without >5% score evidence plus the predicted subplex movement.

## 2026-12-02 Round 1 / e002 scan hints
- AP target confirmed: Index-vs-Seq regret 138.06->64.49 s; AP/AP-agg 1.507/1.473->1.238/1.209.
- AP long-runtime error 4.17x under->1.43x over; 741-ms mass 71.1%->3.3%; scan-size elasticity 0.0002->0.601 (truth 0.587).
- Nominal score 1.708 (-5.5%, 6/1), q50 1.296 passes 1.751 guard, but JOB-cx 6.931->8.421 (+21.5%).
- Complex Index Scan plateau fell ~776->82 ms; INL-vs-Hash regret rose 123.75->176.75 s and selected error -0.941->-1.265 dex.
- Gate JOB-mean 3.238>2.869 was right: scan-only labels fix standalone AP but worsen loop underestimation in complex contexts.
- Next: do not promote scan hints alone; retain the supervision finding but require context-safe operator/subplan supervision.

## 2026-12-02 Round 1 / e000 baseline proxy
- Score matched the reference, 1.808->1.804 (-0.2%), but cancelled 4 better / 3 worse benchmarks; q50 1.303 passes the 1.751 guard.
- AP/AP-agg worsened 1.507/1.473->1.728/1.642; Index-vs-Seq regret rose 138.06/108.23->206.39/209.59 s.
- JOB/JOB-cx improved 2.354/6.931->2.065/6.469; loop-vs-Hash regret fell 119.19/224.94->108.46/182.19 s.
- The complex prediction floor moved ~759->138 ms and its mass 31.8%->3.9%, but curve L1 worsened 0.147->0.219 dex.
- Seq Scan table-size elasticity moved 0.0002->0.381 (truth 0.587), while n_distinct-x10 violations rose 34.8%->63.9%.
- Verdict: inconclusive replication; use as the seed-9 proxy comparator, not a behaviourally faithful historical reference.

## 2026-12-02 Round 1 / e003 subplan loss
- Target mechanism confirmed: AP Index-vs-Seq loss 138.06->98.60 s; PO INL-vs-Merge/Hash 46.24->2.01 s.
- Complex 741-ms mass fell 31.8%->1.52%; flat endpoint 669->24.1 ms; Seq Scan size elasticity 0.0002->0.557 (truth 0.587).
- Index/Index Only Scan size elasticity overshot 0.726/0.624 vs 0.355/0.282 true; curve L1 worsened 0.147->0.315 dex.
- AP/PO/PO-idx improved, but AP-agg/JOB/JOB-cx worsened; score 1.808->1.843, q50 1.338 passes 1.751 guard.
- JOB/JOB-cx loop-vs-Hash loss rose 119.19->156.37 s / 224.94->334.36 s; direct subtree targets do not fix loop context.
- Do not promote x10 subtree QLoss alone; calibrate operator/context weighting before combining it with other changes.

## 2026-12-02 Round 1 / e004 log card
- Est-card elasticity moved Index/IOS -0.0004/0.000->0.130/0.133, but the scan plateau remained and fell ~776->115 ms.
- JOB/JOB-cx loop-vs-Hash loss changed 119.19->136.22 s / 224.94->217.34 s; ratios worsened 2.353->2.444 / 6.928->7.351.
- JOB-cx long-Index-Scan bias worsened 4.4x->5.2x under; input resolution alone did not teach correct magnitude/context.
- PO/PO-idx gains yielded score 1.808->1.755 (-2.9%, below noise); q50 1.189 passes the 1.751 guard.
- Refuted: do not promote log cards alone; add context-aware supervision before combining cardinality/loop features.
