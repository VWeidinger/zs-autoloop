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

## 2026-12-02 Round 1 / e005 loop feature
- Killed at ep20: JOB-mean 3.541 > 2.656; full-candidate JOB/JOB-cx worsened 2.354->3.391 / 6.931->8.565, so the gate was right.
- Lookup loop elasticity became wrong-sign: Index Scan -0.508 vs +0.569 true; Index Only Scan -0.744 vs +0.615 true.
- JOB/JOB-cx loop-vs-Hash loss rose 119.19->185.31 s / 224.94->290.69 s; Nested Loop underprediction rose 8.4x->11.8x.
- Index Scan plateau stayed 0.024--34,368 ms; exposing raw `est_loops` did not teach loop cost under root-only QLoss.
- AP/PO gains gave a nominal 1.724 score, but target failure refutes the idea; q50 1.281 passes the 1.751 guard.
- Next: do not promote raw loops alone; pair loop structure only after supervision/scaling establishes positive elasticity.

## Harness problem
- `python -m autoloop.harness leaderboard` failed writing `autoloop/LEADERBOARD.md`: `PermissionError: [Errno 13] Permission denied`; no workaround was attempted.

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

## 2026-12-02 Round 2 diagnosis
- JOB: 82/108 wrong; INL/NL-vs-Hash loses 69.67+49.52 s, 75.6% decisive nodes have >10x card error; e000 Index Scans stay flat ~136 ms across 0.003--9,749 ms and underpredict long scans 4.4x.
- JOB-cx: 21 wrong; loop-vs-Hash loses 123.75+101.19 s, selected error -0.941 dex and 90.5% >10x card error; e000 long subplans are 5.4x under and Index Scans flat ~136 ms across 0.024--34,368 ms.
- AP: 95 wrong and Index-vs-Seq loses 138.06 s with 0% >10x card error; scan hints cut this to 64.49 s, but raised JOB-cx loop-vs-Hash to 283.50 s, isolating missing context-safe supervision.
- PO-idx: 64 wrong and Merge-vs-Hash loses 47.40 s with only 4.7% >10x card error; this is model bias, not cardinality error.
- Causes: lookup est-card elasticity is 0.054/0.021 vs 0.432/0.390 true; pg-cost elasticity is 0 vs 0.497 (Index Scan) / 0.759 (INL); at T2-d4 only 1.7% have labelled twins while 37.7% have unlabelled-only twins carrying 73.8% SSE.
- Output statistics are unstable (Index-Scan n_distinct elasticity -0.076 to +0.720 vs -0.044 true); raw loops and log cards failed to teach the right response, so round 2 tests supervision, ranking, and existing optimizer/index signals separately.

## 2026-12-02 Round 2 plan
- Six seed-9 proxies, zero full runs: no round-1 result earned promotion above the 5% noise/trade-off bar.
- e006 adds full hinted roots for JOB loop context; target loop-vs-Hash regret 108.46 -> <85 s.
- e007 adds complex-QO candidate roots for JOB-cx; target loop-vs-Hash regret 182.19 -> <140 s.
- e008 adds within-SQL Lambda ranking to e006 data; target JOB wrong picks 90 -> <75 and regret <80 s.
- e009 adds pg_cost only; target PO-idx top-two regret 28.17 -> <20 s and pg-cost elasticity >0.30/0.40.
- e010 lowers confirmed subtree supervision from x10 to x1; target AP regret <120 s without JOB-cx regret >270 s.
- e011 adds index-condition role only; target AP Index-vs-Seq regret 206.39 -> <140 s and lookup elasticity >0.15.

## 2026-12-02 Round 2 / e009 pg cost
- Killed at ep20: JOB-mean 3.288 > 2.975; full-candidate checkpoint mean 3.289 vs e000 3.231, so the gate was right.
- Pg-cost elasticity stayed 0.000006/0.016 for Index Scan/INL vs truth 0.495/0.759; the model ignored the added input.
- PO-idx slope fell 0.05->0.01; its 0.1--192 ms plateau remained and ratio worsened 1.222->1.325 vs e000.
- Named Hash-INL + Merge-Hash loss fell 28.17->17.10 s, but new aggregate-root loss was 61.62 s; wrong picks fell 51->37.
- Nominal score 1.593 (6/1 vs reference), q50 1.195 passes 1.751, but gains lacked the predicted cause and are inconclusive.
- Do not promote pg_cost alone; require supervision or an auxiliary constraint that measurably makes the model use optimizer cost.

## 2026-12-02 Round 2 / e010 subplan weight 1
- Confirmed proxy: score 1.808->1.633 (-9.7%), 7/0 vs reference; q50 1.247 passes the 1.751 guard.
- AP Index-vs-Seq regret fell 138.06->74.65 s; JOB-cx loop-vs-Hash fell 224.94->165.06 s.
- JOB-cx floor mass fell 11.8% e000->2.7%; Seq-Scan size elasticity rose 0.381->0.588 (truth 0.587).
- AP wrong picks rose 95->116 and JOB-cx curve residual worsened 0.258->0.518 dex: gains target costly tails, not global calibration.
- Index/IOS size elasticity still over-reacts at 0.720/0.681 vs 0.355/0.282 true.
- Next: replicate weight 1 before promotion or combination; require the decisive-regret gain to survive another seed.

## 2026-12-02 Round 2 / e011 index condition
- Nominal score improved 1.808->1.546 (-14.5%), 7/0; q50 1.268 passes the 1.751 guard.
- AP Index-vs-Seq regret fell 206.39 e000 / 138.06 ref ->39.53 s; AP ratio 1.728->1.168.
- The 4.4x long Index-Scan bias band disappeared, but its 0.003--9,749 ms plateau stayed ~136->134 ms and effect worsened 13.2x->16.8x.
- Lookup Index/IOS est-card elasticity moved 0.054/0.021->0.085/0.012 vs 0.432/0.390 true, missing both causal targets.
- Verdict: inconclusive; costly tails moved, but not through the named cardinality-response cause.
- Step 3 needs a direct `is_index_cond` toggle; replicate before promotion or combination.

## 2026-12-02 Round 2 / e007 complex hints
- Nominal score improved 1.808->1.570 (-13.2%), 6/1; q50 1.196 passes the 1.751 guard.
- Target JOB-cx loop-vs-Hash regret worsened 182.19->188.18 s and ratio 6.469->6.645 vs e000.
- Long-subplan underprediction worsened 5.4x->5.8x, crossing the preset >5.5x refutation threshold.
- Lookup Index/IOS est-card elasticity moved 0.054/0.021->0.130/0.001 vs 0.432/0.390 truth; both targets missed.
- AP Index-vs-Seq regret collapsed 206.39->4.21 s; the score gain came from AP/PO, not the named JOB-cx cause.
- Inconclusive: do not promote complex roots alone; root labels changed margins without teaching loop-tail response.

## 2026-12-02 Round 2 / e006 hint context
- Score improved 1.804->1.703 (-5.6%), 6/1 vs reference; q50 1.277 passes the 1.751 guard.
- JOB loop-vs-Hash regret moved only 108.46->104.49 s (target <85); ratio worsened 2.065->2.288 vs e000.
- Long Index-Scan underprediction moved 4.4x->3.9x (target <3x); the plateau rose ~136->345 ms.
- Lookup Index-Scan est-card elasticity regressed 0.054->0.0069 vs 0.432 true, crossing the refutation threshold.
- JOB-cx ratio/regret worsened 6.469->8.560 / 182.19->245.81 s; AP/PO gains caused the nominal score gain.
- Inconclusive: complete hinted roots change margins but do not teach context-safe lookup/loop response; do not promote alone.

## 2026-12-03 Round 2 / e008 rank hints
- Refuted: score 1.808->1.818, 4/3 vs reference; same-data e006 scored 1.703.
- JOB wrong picks improved 90->67, but total regret rose 165.42->369.98 s and ratio 2.065->3.382.
- Versus e000, 43 JOB choices improved and 46 worsened for +204.56 s; picks ranked >10th rose 14->34.
- IMDB q50 rose 1.303->2.276, violating the 1.751 guard.
- Subplex steps 1-3 were unavailable for `pm-zs_rank`, so scan shape and Hash/loop cause are unassessable.
- Do not promote; put future ranking loss behind a supported plain-Zero-Shot flag.

## 2026-12-03 Round 3 diagnosis
- JOB/JOB-cx: ref loop-vs-Hash loses 119.19/224.94 s with 75.6/90.5% >10x card error; e010 still loses 90.76/165.06 s, and cx Index Scans compress slope to 0.44 over 113--34,368 ms.
- AP: ref Index-vs-Seq loses 138.06 s with 0% >10x card error; the curve is flat at ~756 ms over 86--24,644 ms and 4.2x under on long scans, hence model/readout bias.
- PO-idx: ref Merge-vs-Hash loses 47.40 s with 4.7% >10x card error; e010 still loses 37.10 s. Model relabel effect is 0.034/-0.002 dex vs -0.336 true.
- Root support: e010 cuts score 9.7% and loop regret while moving Seq-Scan table elasticity 0.0002->0.588 (truth 0.587), but lookup table elasticity overshoots 0.873/0.902 vs 0.160/0.129.
- Output stats: output-column n_distinct x10 moves 34.8% of ref predictions and 48.3% of e010 although truth is ~0; e010 Index Scans move 97.0%, exposing a distinct spurious-input failure.
- Cause: labelled roots are only 1.7% of T2-d4 twins; unlabelled-only twins cover 37.7% and 73.8% SSE. Subplan supervision and aggregate-root removal address support; pruning addresses spurious output columns.

## 2026-12-03 Round 3 plan
- Six runs: e012 full seeds 10/11 plus four seed-9 proxies; 2 full runs, within the 6/3 caps.
- e012 replicates explained e010 weight-1 supervision; require AP/JOB-cx regret <110/<220 s, Seq elasticity 0.40--0.80, and score <1.72 per seed.
- e013 prunes unrealistic output columns; target n_distinct-x10 violations 34.8%-><25% and AP/PO-idx regret <110/<40 s.
- e014 halves subtree weight; target lookup table elasticity 0.873->0.25--0.70 while keeping floor mass <8%.
- e015 doubles subtree weight; target long-INL bias 5.9x-><4.8x and lookup loops+card elasticity >0.12/0.25.
- e016 removes top aggregates; target AP floor mass 71.1%-><20% and Seq table elasticity 0.0002->0.35--0.75.
- All changes are one-factor, plain-Zero-Shot/subplex-supported, CPU-smoked, validated, and gated at epoch 20.

## 2026-12-03 Round 3 / e014 subplan weight 0.5
- Refuted dose improvement: score 1.808->1.826, 3/3 vs reference; q50 1.214 passes the 1.751 guard.
- Named cause moved: Seq/lookup-Index table elasticity changed 0.588/0.873 e010->0.538/0.589 (truth 0.587/0.160).
- AP Index-vs-Seq regret regressed 74.65 e010 / 138.06 ref->193.16 s, crossing the >135 s refutation threshold.
- JOB-cx loop-vs-Hash stayed improved at 164.41 s vs 224.94 ref, but scan+aggregate losses made its ratio 7.303.
- Floor mass stayed low at 3.3%, while Index-Scan spread widened 3.3x->4.4x and crossed refutation.
- Half weight calibrates aggregate elasticity but loses costly-tail separation; retain weight 1 pending seed replication.

## 2026-12-03 Round 3 / e015 subplan weight 2
- Refuted dose improvement: score 1.633 e010->1.743 (+6.8%), 4/3 vs ref; q50 1.246 passes 1.751.
- JOB/JOB-cx loop-vs-Hash regret moved 90.76/165.06->117.20/90.55 s; only the cx target passed.
- Long-INL bias improved 5.90x->4.67x under, but Index-Scan slope collapsed 0.444->0.105 (refuted).
- Lookup Index/IOS loops+card elasticity moved 0.060/0.207->0.080/0.203 vs 0.569/0.615 true; cause missed.
- AP Index-vs-Seq regret rose 74.65->205.76 s; one JOB-light tail lost 167.54 s.
- Weight 2 trades two JOB-cx tail fixes for scan collapse; retain weight 1 pending seed replication.

## 2026-12-03 Round 3 / e013 output-column pruning
- Score improved 1.808->1.617 (-10.6%), 4/2/1; q50 1.226 passes 1.751, but JOB/JOB-light worsened 16.3/5.3%.
- AP Index-vs-Seq regret fell 138.06->54.76 s while AP wrong picks rose 95->106; costly tails, not hit rate, drove AP 1.507->1.197.
- AP changed from a flat 756-ms curve and 4.2x long-scan underprediction to slopes 0.73/1.47 and 2.2x overprediction.
- PO-index steps 1-2 and all step 3 are missing: pruning asserted on an extracted Hash Join root with no required output column.
- Inconclusive: the 34.8/55.2% n_distinct-violation cause has no after-value, so the score gain is not causally confirmed.
- Next: add a flag-local empty-output fallback plus interior-join test, then rerun subplex before promotion or combination.

## 2026-12-03 Round 3 / e016 skip top aggregate
- Refuted standalone despite score 1.808->1.715 (-5.1%), 2/2/3; q50 1.400 passes 1.751.
- Named cause moved: Seq-Scan table elasticity rose 0.0002->0.439 (truth 0.587); aggregate-wrap effect became exactly zero.
- AP 741-ms mass disappeared (largest mass 4.8% at 1,023 ms); Index-vs-Seq regret fell 138.06->16.81 s.
- JOB-cx Index Scans stayed flat over 0.024--34,368 ms at ~156 ms; loop-vs-Hash regret rose 224.94->251.66 s.
- Root-token removal fixes standalone scan response but not nested loop context; JOB-cx/PO-index worsened 15.6/5.0%.
- Do not promote alone; combine only after a context-preserving supervision mechanism is confirmed.

## 2026-12-03 Round 3 / e012 weight-1 full replication
- Refuted promotion: scores 1.831/1.891 vs 1.808 ref and 1.633 e010; mean 2/3, q50 1.220/1.217 passes 1.751.
- AP Index-vs-Seq regret regressed 74.65 e010 / 138.06 ref->173.66/174.49 s; AP and AP-agg lost both seeds.
- JOB-cx loop-vs-Hash regret was 200.85/321.97 s vs 224.94 ref; seed 11 crossed the >260 s refutation line.
- Named mechanism replicated: dominant mass 4.1/2.7%, long-INL bias 5.6x/5.9x, Seq elasticity 0.448/0.525 (truth 0.587).
- Aggregate curve/elasticity gains do not constrain rare AP and cardinality-miss loop tails across seeds.
- Do not promote weight 1 alone; require cross-seed decisive-regret robustness from a context/cardinality fix.

## 2026-12-03 Round 4 diagnosis
- JOB/JOB-cx lose 119.19/224.94 s on loop-vs-Hash pairs; 75.6/90.5% of decisive nodes have >10x card error, splitting input error from AP/PO model bias.
- E000 JOB/JOB-cx Index Scans stay ~136 ms over 0.003--9,749 / 0.024--34,368 ms and long scans are 4.4x/4.8x low; lookup est-card elasticity is 0.054 vs 0.432 true.
- AP loses 138.06 s on Index-vs-Seq with 0% >10x card error; the reference is flat ~756 ms over 86--24,644 ms with 71.1% at 741 ms and 4.2x long-scan underprediction.
- PO-idx loses 47.40 s on Merge-vs-Hash with 4.7% >10x card error; its curve is flat ~762 ms through 733 ms, so operator/message structure rather than cards is implicated.
- Step 7: only 1.7% of complex T2-d4 twins are labelled while unlabelled-only twins carry 73.8% SSE; T2-d3 DB offsets span -0.303 to +0.286 dex (seznam/airline), a 3.88x label-scale conflict.

## 2026-12-03 Round 4 plan
- Eight proxy runs, no full runs: seed-10 replications e017/e018/e019 of e011/e007/e013; e020 true-card upper bound; four bold runs e021--e024.
- E020 measures the cardinality-error share: target JOB/JOB-cx loop regret <90/<180 s while AP/PO-idx stay within 10%.
- E021 positive per-operator sum readout targets the AP floor: mass <20%, Seq table elasticity >0.20, strong inversions <2%.
- E022 parent-conditioned child attention targets PO-idx: low-runtime slope >0.10, plateau end <500 ms, Merge-vs-Hash regret <35 s.
- E023 removes all cardinality-derived inputs and adds stable literal sketches: require one JOB benchmark's decisive regret to improve >15% and exact est-card invariance.
- E024 drops opposite T2-d3 offset outliers seznam/airline: 165,025/1,489,029 subplans and 20,100 roots removed; sampled support remains 8/100 T2 and 93/100 T3 twins.
- Structural/card-free CPU one-epoch smokes completed; e019 fallback test passed; all eight specs validate.

## 2026-12-03 Round 4 / e019 output-column pruning replication
- Score replicated at 1.545 vs 1.617 e013 / 1.808 ref; 6/0, q50 1.230 passes 1.751.
- AP Index-vs-Seq regret was 138.06 ref / 54.76 e013 / 8.61 s e019; wrong picks 95/106/61.
- AP changed from flat and 4.2x under to 2.2x over e013 / 3.1x over e019, narrowly missing within 3x.
- N-distinct violations remain 34.8/55.2% ref with no after-value: pruning asserted on isolated counterfactual subplans.
- Inconclusive: two-seed score/plateau benefit is real, but the named output-statistics cause is unverified.
- Keep the idea; first make the flag handle extracted scan/join roots, then require complete counterfactual and gap stages.

## 2026-12-03 Round 4 / e020 true-card upper bound
- Diagnostic score 1.249 vs 1.808 (-30.9%), 6/0; q50 1.132 passes the 1.751 guard.
- JOB/JOB-cx loop-vs-Hash regret fell 119.19/224.94 -> 20.49/21.51 s; wrong picks 82/21 -> 46/6.
- Reference loop-vs-Hash failures supplied 95.26/210.39 s, 60/77% of the JOB/JOB-cx runtime gain.
- Long Index-Scan bias fell 4.4/4.8x -> 1.55/1.22x under, but cx slope remains compressed at 0.247.
- AP unexpectedly improved 26.9% with 0% >10x decisive card error, refuting the clean bias control.
- Exact-input ambiguity fell 5.39% -> 1.60%, but complex-subplan model Q50 worsened 2.256 -> 3.194.
- True cards confirm the JOB input-error ceiling; next target robust/card-free selectivity, not this oracle score.

## Harness problem
- `python -m autoloop.harness leaderboard` failed refreshing `autoloop/LEADERBOARD.md`.
- Error: `PermissionError: [Errno 13] Permission denied`; no workaround was attempted.

## 2026-12-03 Round 4 / e017 index-condition replication
- Inconclusive: score replicated at 1.599 vs 1.546 e011 / 1.808 ref; 5/0, q50 1.224 passes 1.751.
- AP Index-vs-Seq regret replicated at 39.25 s vs 39.53 e011 / 138.06 ref; AP ratio was 1.168 both seeds.
- Predicted JOB long-Index-Scan correction failed: e011's absent bias returned at 4.5x under over 264--9,687 ms.
- Lookup Index/IOS est-card elasticity fell 0.085/0.012 e011 -> 0.007/~0 vs 0.432/0.390 true; not the cause.
- JOB-cx and PO regressed 16.4/6.9% vs e011, so only the AP tail effect is seed-stable.
- Subplex cannot toggle `is_index_cond`; keep the candidate but require a direct margin intervention before combining it.

## 2026-12-03 Round 4 / e018 complex-hints replication
- Refuted replication: score 1.570->1.680 (+7.0%) but remains 6.9% below e000; 5/1, q50 1.245 passes 1.751.
- AP regret rebounded 8.42->131.14 s (ref 143.95), crossing >100 s; 128 parent flips added 122.72 s.
- JOB-cx loop-vs-Hash regret stayed bad at 188.18->201.19 s; ratio worsened 6.645->8.037.
- Long-subplan bias worsened 5.8x->6.3x; the Index-Scan plateau stayed flat over 0.024--34,368 ms.
- Lookup Index/IOS est-card elasticity collapsed 0.130/0.001->~0/~0 vs 0.432/0.390 truth.
- Exact-input model/oracle q50 3.193/1.100 shows model use, not input resolution, is limiting; do not promote complex roots alone.

## 2026-12-03 Round 4 / e021 operator sum
- Confirmed seed-9 proxy: score 1.808->1.619 (-10.4%), 6/1; q50 1.242 passes 1.751, but replicate before promotion.
- AP Index-vs-Seq regret fell 138.06->10.74 s and wrong picks 95->53; PO-idx Merge-vs-Hash moved only 47.40->41.63 s.
- AP/PO-idx dominant mass fell 71.1/25.0%->4.7/5.6%; AP slope rose 0.001->0.937 and PO plateau ended at 78.8 vs 733 ms.
- Seq table-size elasticity rose 0.0002->0.534 (truth 0.587); complex strong inversions fell 4.6%->0 and negative implied self 49.4%->0.25%.
- Exact-input q50/q90 improved 2.256/3,624.5->2.127/242.8 with unchanged oracle 1.100/10.185: the readout used existing inputs better.
- Lookup table elasticity overshot Index/IOS 0.915/1.006 vs 0.160/0.129 truth; complex curve L1 worsened 0.147->0.303 dex.
- JOB-cx ratio worsened 6.928->7.371 and loop-vs-Hash regret 224.94->235.92 s; replicate, then constrain lookup response.

## 2026-12-03 Round 4 / e023 card-free
- Refuted: score 1.808->2.470, 1/6; q50 1.482 passes 1.751.
- Est-card and propagated-card causal elasticities became exactly 0; JOB/JOB-cx wrong-card long-scan bias improved by 0.31/0.18 dex.
- JOB/JOB-cx loop-vs-Hash regret rose 119.19/224.94->255.29/244.67 s; ratios rose 2.353/6.928->3.859/10.086.
- Exact-input runtime spread rose 2.51x->8.11x; oracle q50/q90 worsened 1.100/10.185->1.178/38.502.
- Omitted est_card still separated identical card-free inputs by 6.80x (partial R2 0.380); literal/statistics features did not replace it.
- Keep PostgreSQL cards and target robust correction/direct selectivity supervision; do not replicate pure card-free.

## 2026-12-03 Round 4 / e024 trim DB outliers
- Refuted for selection: score 1.804 e000->1.831, 2/5 vs ref; q50 1.291 passes 1.751.
- T2-d3 offset span fell 3.88x->1.993x; sampled Index-Scan T2-d4 support stayed 8/100 (0 labelled).
- JOB/JOB-cx long-Index-Scan bias improved 4.4/4.8x->3.9/4.0x under, meeting both slice targets.
- AP+PO-idx named regret rose 185.46->217.97 s (>200 refutation); it was 216.08 s in e000.
- Exact-input model q50 worsened 2.256->2.824 with oracle fixed at 1.100; lookup card elasticity fell 0.054->0.00006.
- DB conflict is real but whole-DB deletion is too coarse; next use stratification/reweighting with tail-support checks.

## 2026-12-04 Round 4 / e022 child attention
- Inconclusive proxy: score 1.808->1.615 (-10.7%), 4/1; q50 1.267 passes 1.751, but replicate before promotion.
- PO-idx Merge-vs-Hash regret fell 47.40->27.00 s and ratio 1.367->1.284; wrong pair count rose 19->24.
- PO-idx slope rose ~0->0.40, but the first segment extended 733->3,640 ms and residual 0.125->0.392 dex.
- The 741-ms mass fell 25.0%->4.1%, replaced by a 4,467-ms mass; Seq Scans overpredict 9.4x.
- Named table-count response lacks an after-value; child-card elasticity overshot 0.199->0.465 vs 0.160 truth.
- JOB/AP/AP-agg improved, JOB-cx worsened 6.928->7.157; run seed 10 and instrument structure response.

## 2026-12-04 Round 5 diagnosis
- JOB/JOB-cx loop-vs-Hash loses 119.19/224.94 s and 75.6/90.5% of decisive nodes have >10x card error; true cards cut regret to 20.49/21.51 s, while card-free raises it to 255.29/244.67 s.
- Card-free exact-input runtime spread is 8.11x and omitted est_card still explains partial R2 0.380: PostgreSQL cards are necessary but brittle, so test robustness/representation rather than removal.
- AP's 138.06-s Index-vs-Seq loss is structural: operator-sum cut it to 10.74 s, floor mass 71.1%->4.7%, and Seq elasticity 0.0002->0.534, but lookup elasticity overshot 0.915/1.006 vs 0.160/0.129 and JOB-cx regret rose to 235.92 s.
- PO-idx Merge-vs-Hash loses 47.40 s with 4.7% >10x card error; child attention cut it to 27.00 s and raised slope ~0->0.40, but created a 4,467-ms mass, 9.4x Seq overprediction, and 0.465 child-card elasticity vs 0.160 truth.
- E000 gap scans rank JIT first (runtime-at-risk 0.155/0.101 for presence/total); local `jit_paid_here` remains derivable at 0.0397, while 8,878 tiny-cost scan/Hash nodes take median 442 ms. A startup target can test localisation without adding execution inputs.

## 2026-12-04 Round 5 plan
- Eight seed proxies, zero full: mandatory seed-10 replications e025 operator-sum and e026 child-attention, plus six bold seed-9 runs.
- E027 predicts loop-total startup only at one-loop nodes; e028 predicts per-loop startup through 100 loops. Both use a shared auxiliary head, augmented non-IMDB labels, and total time alone for selection.
- E029 adds zero-initialised per-operator residual experts; target PO-idx Merge-vs-Hash regret <35 s and relabel magnitude >0.10 dex.
- E030 drops card features on 20% of training rows only; target JOB/JOB-cx loop regret <110/<210 s without card-free collapse.
- E031 pools atomic predicates with column statistics as a set; target long lookup bias <4x and exact-input q50 <2.10.
- E032 routes cards through a positive per-operator node head; target lookup elasticity 0.15--0.65 and JOB-cx regret <190 s.
- All flags default off; focused tests and CPU train/validation smokes passed, and all eight ready specs validate.

## 2026-12-04 Round 5 / e031 predicate set
- Inconclusive: score 1.808->1.700 (-6.0%), 4/3; q50 1.226 passes 1.751, but the named cause missed.
- JOB/JOB-cx loop-vs-Hash regret moved 119.19/224.94->85.02/297.58 s; cx crossed the >270 s refutation line.
- Long Index-Scan bias worsened 4.4/4.8x->5.3/4.9x under; cx remains flat near 124 ms across six decades.
- Lookup Index/IOS card elasticity fell 0.054/0.021->0.035/0.003; filter n-distinct response stayed 0.054 vs 0.445 truth.
- AP Index-vs-Seq regret fell 138.06->19.37 s as its 756-ms plateau became slope ~0.97; this side effect drove the gain.
- Do not promote as a selectivity fix; retain set routing only as an AP lead with direct predicate-response supervision.

## 2026-12-04 Round 5 / e030 card dropout
- Refuted: score 1.808->1.869, 3/4; q50 1.304 passes the 1.751 guard.
- JOB/JOB-cx loop-vs-Hash loss moved 119.19/224.94->168.21/203.71 s; JOB crossed the >150 s refutation line.
- Long Index-Scan bias improved 4.4/4.8x under->1.30x over/2.60x under; fitted slopes rose ~0->0.633/0.509.
- Lookup card elasticity stayed 0.054->0.052 vs 0.432 truth; the named node-level cause did not improve.
- Exact-input model q50 worsened 2.256->5.644 with oracle fixed at 1.100, locating failure in model use.
- Do not replicate/combine dropout; future card robustness needs explicit wrong-card calibration or ranking supervision.

## 2026-12-04 Round 5 / e032 monotone card
- Inconclusive: score 1.808->1.618, 5/2; q50 1.586 passes 1.751, but the registered curve refuted the mechanism.
- Lookup Index/IOS card elasticity rose 0.054/0.021->0.113/0.121; x10 root-card violations fell to 0 for both.
- JOB/JOB-cx loop-vs-Hash loss moved 119.19/224.94->122.11/173.87 s: JOB missed, cx passed through tail flips.
- JOB-cx Index Scans stayed flat (~136->51.5 ms); long bias worsened 4.80x->11.16x and mass rose 35.6%->65.8%.
- Exact-input model q50 worsened 2.256->3.776 with oracle fixed at 1.100: monotonicity did not calibrate card use.
- AP/AP-agg/PO/PO-idx improved 25.8/27.9/12.7/14.7%; replicate only as an operator-bias/AP/PO candidate, not a card fix.

## 2026-12-04 Round 5 / e025 operator-sum replication
- Confirmed AP mechanism: score 1.619 seed 9 / 1.668 seed 10 vs 1.808 ref; seed 10 is 4/2/1, q50 1.213 passes 1.751.
- AP Index-vs-Seq loss was 138.06 ref / 10.74 s9 / 20.82 s10; floor mass 71.1%->4.3% and slope 0.001->0.87.
- Seq table elasticity replicated at 0.329 vs 0.0002 ref and 0.534 s9 (truth 0.587), confirming existing-input use.
- Lookup Index elasticity was unstable: 0.046 ref -> 0.915 s9 -> -0.138 s10 (truth 0.160).
- JOB-cx stayed worse at 7.368 and PO-idx Merge-vs-Hash loss rose to 52.56 s; positive sums need operator calibration.
- Retain operator sum as a structural base, but constrain/decompose lookup contributions before combining it.

## 2026-12-04 Round 5 / e027 startup mask
- Refuted: score 1.804 e000->1.848 (+2.4%), 3/3 vs ref; q50 1.271 passes 1.751.
- JIT-paying decisive-subtree loss rose 185.65->194.92 s (+5.0%), versus the predicted >15% decrease.
- Matched tiny-JIT scan estimate stayed 134.95->135.43 ms (222.79 actual), below the 140-ms refutation line.
- `jit_paid_here` risk/effect stayed 0.03968/1.768x -> 0.03981/1.765x, missing <0.032/<1.55x.
- The complex ~135-ms mass grew 3.9%->10.3%; JOB-cx JIT-decisive loss doubled 22.16->46.86 s.
- Do not promote one-loop startup masking; require direct auxiliary-head quality plus standard-200k JIT slices.

## 2026-12-04 Round 5 / e028 startup per loop
- Inconclusive: score 1.804->1.704 (-5.6%), 4/2 vs ref; q50 1.278 passes 1.751.
- Uniform raw-join JIT-decisive loss fell 177.71->142.12 s (-20.0%), but local cause missed.
- Tiny-JIT estimate rose only 134.95->143.78 ms (222.79 actual); INL-context response moved +0.008 dex.
- `jit_paid_here` risk/effect worsened 0.03968/1.768x -> 0.04078/1.800x.
- AP pair loss fell 206.39->32.03 s, while JOB-cx loop loss rose 182.19->332.41 s.
- Per-loop labels globally recalibrate scans rather than localise startup; do not promote without seed/mechanism replication.

## 2026-12-04 Round 5 / e029 operator experts
- Refuted: score 1.808->1.818, 2/4; q50 1.243 passes 1.751.
- PO-idx floor moved as predicted: slope ~0->0.26 and dominant mass 25.0%->4.5%.
- Merge-vs-Hash loss worsened 47.40->54.60 s; PO-idx ratio stayed same at 1.367->1.351.
- Relabel effects grew 0.034/-0.002->0.063/-0.064 dex but missed >0.10; exact-input q50 refuted at 2.256->3.054.
- PO INL-vs-Merge/Hash loss fell 46.24->3.10 s, showing useful but uncalibrated expert separation.
- Do not replicate standalone experts; constrain relative operator scale/context before reuse.

## 2026-12-07 Round 5 / e026 child-attention replication
- Refuted PO-index replication: score 1.615 s9 / 1.802 s10 vs 1.808 ref; s10 is 2/3, q50 1.285 passes 1.751.
- Merge-vs-Hash loss was 47.40 ref / 27.00 s9 / 45.63 s10; the two costly seed-9 corrections vanished.
- PO-index low-runtime slope was ~0 ref / 0.40 s9 / -0.01 s10, while dominant mass stayed reduced at 4.5% vs 25.0% ref.
- Propagated-card causal elasticity replicated at 0.446 vs 0.465 s9 and 0.199 ref, but over-reacts to 0.160 truth.
- AP Index-vs-Seq loss stayed improved at 55.47 s vs 62.84 s9 / 138.06 ref; JOB-light gained a 171.21-s loop-vs-Hash tail.
- Do not promote attention for PO-index; retain AP as the only seed-stable lead and require calibrated child contributions.

## 2026-12-07 Round 6 diagnosis
- JOB/JOB-cx loop-vs-Hash loses 119.19/224.94 s and 75.6/90.5% of decisive nodes have >10x card error; e020 true cards cut the loss to 20.49/21.51 s and wrong picks to 46/6.
- E020 tested with deployable PostgreSQL cards scores 1.603 (JOB 2.12/7.26), while MCV-corrected cards score 1.443 (1.57/4.70); this train-true/test-estimated result needs a seed-10 replication.
- AP is a separate 0%-wrong-card model-bias failure: Index-vs-Seq loss is 138.06 s ref / 206.39 s e000 but 39.53/39.25 s in e011/e017, so index-condition role is seed-stable despite flat JOB Index-Scan curves.
- Step 2 remains compressed on hard joins: e020 JOB-cx Index Scans rise with slope 0.25, while e017 is flat near 113--139 ms; combine true-card supervision with index-condition role and require both mechanisms.
- Step 3 exposes two distribution risks: training has no 9+-table queries versus 89/95% >10x-error JOB/JOB-cx joins, and linearly scaled n_distinct reaches 4,200 units and moves predictions 3.8/4.5x although true Seq-Scan elasticity is ~0.01.

## 2026-12-07 Round 6 plan
- Five proxy runs, zero full: queued e033 SUMO comparison and e034/e035 complex-data 2x2 cells, plus e036/e037; no run capacity remains.
- E036 replicates e020 on seed 10 and preregisters deployable PostgreSQL-card score <1.72 and MCV score <1.55, not the true-test-card score alone.
- E037 adds index-condition role to true-card Zero-Shot; require JOB/JOB-cx loop regret <70/<90 s and AP Index-vs-Seq loss <45 s.
- Bold quota is e034/e035 data design plus e037 input design; e036 is the supervisor-required replication and e033 remains a comparison, not a base.
- Both branches merge current main; e037's focused tests and both one-epoch CPU smokes passed; both ready specs validate.
- Analyse all true-card-trained runs on three separate tracks: true test cards, PostgreSQL test cards, and MCV-corrected cards; never compare the oracle track with PG/SUMO.

## Harness problem
- e037 subplex `step3-input-gap:subplex_complex_workload_200k_s1` failed, so the preregistered exact-input model/oracle q50 is unavailable.
- Error in `stages_status.json`: `KeyError: 'feature_statistics'` from `subplex/model_input/families.py` during `extract_model_input`; no workaround was attempted.

## Harness problem
- e036 subplex `step3-input-gap:subplex_complex_workload_200k_s1` failed, so the required decoded-input control and complete causal analysis are unavailable.
- Error in `stages_status.json`: `KeyError: 'feature_statistics'` from `subplex/model_input/families.py` during `extract_model_input`; no workaround was attempted.

## 2026-12-07 Round 6 / e033 SUMO baseline
- Refuted: score 1.790 vs 1.804 e000 / 1.476 SUMO ref; JOB score 4.062 vs 3.655 / 3.023; q50 1.491 passes 1.751.
- AP/AP-agg improved only 1.728/1.642 -> 1.689/1.623; JOB/JOB-cx worsened 2.065/6.469 -> 2.483/6.645.
- Complex range use rose 30% -> 50% and the 98.82-ms floor vanished, but L1 worsened 0.219 -> 0.322 dex.
- JOB/JOB-cx Index Scans stayed flat over 6+ decades; long bias worsened 4.4x/4.8x -> 5.6x/8.6x.
- PO wrong picks fell 49 -> 20, but JOB-cx NL-vs-Hash regret rose 97.20 -> 179.02 s.
- Architecture/subplan supervision is insufficient under e000 data; the strong SUMO reference needs its data/features/protocol.
- Counterfactual loading and input-gap extraction failed; step 3 could not isolate architecture from loops, shuffle or warmup.

## Harness problem
- e034 subplex `step3-input-gap:subplex_complex_workload_200k_s1` failed, so the decoded-input control and complete causal analysis are unavailable.
- Error in `stages_status.json`: `KeyError: 'feature_statistics'` from `subplex/model_input/families.py` during `extract_model_input`; no workaround was attempted.

## Harness problem
- e035 subplex `step3-input-gap:subplex_complex_workload_200k_s1` failed, so the required decoded-input control and complete causal analysis are unavailable.
- Error in `stages_status.json`: `KeyError: 'feature_statistics'` from `subplex/model_input/families.py` during `extract_model_input`; no workaround was attempted.

## Harness problem
- Round 7 PLAN recheck: e034--e037 still have failed `step3-input-gap:subplex_complex_workload_200k_s1` stages and no `input_gap.txt`.
- Command: inspected each run's `stages_status.json`; all report `KeyError: 'feature_statistics'` in `subplex/model_input/families.py`. Per policy, no diagnosis or experiments were planned.

## 2026-12-08 Round 6 / e036 true-card replication
- Inconclusive: true-card score 1.249->1.292, 5/2 vs ref; q50 1.135 passes 1.751.
- Deployable scores replicated: PostgreSQL cards 1.603->1.606; MCV cards 1.443->1.413.
- JOB/JOB-cx loop-vs-Hash loss was 20.49/21.51 s9 ->36.27/22.95 s10 vs 119.19/224.94 ref.
- JOB-cx Index-Scan slope refuted at 0.247->0.026; the long tail is 6.0x under and lookup-card elasticity 0.086->0.008.
- PO Index-Nested-Loop-vs-Hash loss rose 41.22->139.87 s; stable scores hide seed-sensitive operator tails.
- Keep true-card training as the base, but target estimated-card robustness and judge only PG/MCV-card tracks.

## 2026-12-08 Round 6 / e034 complex data
- Refuted: score 1.804->2.087; JOB/JOB-cx 2.065/6.469->2.696/7.438, opposite the >10% gain; q50 1.234 passes 1.751.
- LIKE cost moved ~4--6->22.4 ns/row (30.4 true), but matched LIKE q50 stayed 1.51 with/without it; IN overshot 19.0 vs 6.47.
- JOB/JOB-cx long slopes fell 0.46/0.40->0.34/0.26; cx loop-vs-Hash regret rose 182.19->241.17 s.
- Exact-input model q50 worsened 2.256->2.510 with oracle fixed at 1.100: model use, not input resolution, limits transfer.
- AP regret improved 206.39->102.43 s, but PO INL-vs-Hash exploded 3.95->466.24 s at 0% >10x card error.
- Complex roots teach filter unit costs, but shared predicates do not change margins; do not promote without direct tail/card robustness.

## 2026-12-08 Round 6 / e037 true-card + index condition
- Inconclusive: true-card score 1.249->1.268, 6/1 vs ref; q50 1.138 passes 1.751.
- JOB/JOB-cx loop-vs-Hash is 28.54/21.51 s (<70/<90); AP Index-vs-Seq is 33.64 s (<45): all Step-1 targets pass.
- JOB-cx Index-Scan slope rises 0.247->0.491, but long bias worsens 1.22x->3.02x under and misses <2.5x.
- Exact-input model/oracle q50 moves 3.194/1.088->2.804/1.088; JIT risk stays leading at 0.1501->0.1485.
- PostgreSQL-card score/JOB score is 1.569/3.777 vs e020 1.603/3.93; MCV is 1.434/2.755 vs 1.443/2.72: mixed, below noise.
- The input signature drops `is_index_cond`; keep true-card training, but require a direct toggle and second seed before claiming flag benefit.

## 2026-12-08 Round 6 / e035 complex data + true card
- Refuted: true-card score 1.249->1.364; JOB/JOB-cx 1.329/1.869->1.420/1.973; q50 1.117 passes 1.751.
- JOB/JOB-cx wrong picks moved 46/6->60/6 and loop-vs-Hash loss 20.49/21.51->33.41/38.11 s.
- Average curve L1 improved .252/.243->.211/.206, but Index-Scan response collapsed from post-break slopes .740/.247 to flat .110/.087.
- Exact-input model q50 improved 3.194->2.896 (oracle 1.088); LIKE cost moved 5.5->17.9 ns/row toward 30.4, while IN overshot 6.99->19.4 vs 6.47.
- PG-card score/JOB score is 1.632/4.120 vs e020 1.603/3.93; MCV is 1.439/2.656 vs 1.443/2.72: mixed, below noise.
- Complex roots improve shared-filter calibration but worsen decisive margins and add a 572-s JOB-light tail; do not add them unchanged to the true-card base.

## 2026-12-08 Round 7 diagnosis
- Deployable cards remain the largest gap: e020/e036 true-card training scores 1.603/1.606 with PostgreSQL cards; e036 JOB/JOB-cx are 1.836/6.947 versus 1.341/1.609 with true cards.
- E000 loses 108.46/182.19 s on loop-vs-Hash in JOB/JOB-cx; 76.7/81.0% of decisive nodes exceed 10x card error. E036 true-card curves still flatten JOB-cx Index Scans to slope 0.026 and 14.0% at one mass.
- AP/PO are separate model-bias tails: e036 has 0/1.9% decisive >10x card error yet loses 36.58 s on AP Index-vs-Seq and 139.87 s on PO INL-vs-Hash; e020's PO loss was only 41.22 s.
- Operator sum moves the AP Index-vs-Seq loss 206.39 -> 10.74/20.82 s across seeds and the AP slope 0.83 -> 0.94/0.87, but leaves JOB-cx at 7.37; combine this explained structural gain with true-card training once.
- Step 3: e036 exact-input model/oracle q50 is 2.234/1.088. Linear n_distinct reaches 4,200 scaled units and moves JOB/JOB-cx predictions 3.8/4.5x although true scan elasticity is ~0.01; repeated fixed batches also coincide with e020/e036 PO loss 41.22/139.87 s.

## 2026-12-08 Round 7 plan
- Five two-seed proxies e039--e043 (10 new runs), plus queued e038 gives 12 round runs; zero full runs.
- E039 reshuffles the true-card recipe; target both PO INL-vs-Hash tails <90 s while PG/MCV scores stay <=1.65/1.50.
- E040 trains on coherent 50/50 true/PG card trees; target PG-card score <1.56 and JOB-cx <6.5 mean.
- E041 continuously blends true->PG cards per plan; same target, testing whether input-path coverage beats endpoints.
- E042 signed-log compresses n_distinct; target all/Index-Scan invariance violations 30/34% -> <20/25%.
- E043 combines replicated operator-sum structure with true-card training; target PO/AP decisive losses <25 s per seed.
- E040--e043 are bold; all flags default off, focused/loader tests pass, CPU paths were exercised, and all specs validate.

## 2026-12-09 Round 7 / e038 baseline seeds
- Scores s9/s10/s11 are 1.804/1.792/1.689: 6.8% range; s11 narrowly misses 1.70--1.90 and the e038 mean is 1.741.
- AP is 1.728/1.703/1.069 while JOB-cx is 6.469/5.516/7.753: opposite tails span 61.6/40.5%.
- AP Index-vs-Seq loss is 206.39/199.36/18.19 s; JOB-cx loop-vs-Hash is 182.19/128.57/254.83 s.
- JOB-cx Index Scans stay flat; long bias is 4.8/12.0/7.1x and curve L1 is .106/.129/.565 dex.
- S9/s10 lookup-card elasticity is stable at .054/.046 vs .432 truth, but table-size .545/-.492 and output-n_distinct .003/-.454 reverse.
- Q50 is 1.303/1.233/1.242 and all pass: require mechanism replication; treat <7% score gains as baseline noise.
- Seed 11 lacks Step 3; feedback requests all-seed causal artifacts and an aligned seed-comparison report.

## 2026-12-09 Round 7 / e039 true-card shuffle
- Refuted: true-card score mean is 1.341 vs 1.271 fixed-order; PO INL-vs-Hash loss is 115.95/156.84 s vs 41.22/139.87.
- JOB-cx Index-Scan response is .003/.453 vs .247/.026; reshuffling moves rather than reduces seed dependence.
- AP Index-vs-Seq loss is 151.09/26.57 s vs 11.13/36.58, with 0% >10x decisive card error.
- PG-card score is 1.752/1.611 vs 1.603/1.606; MCV score is 1.552/1.414 vs 1.443/1.413; seed 9 refutes retention.
- Exact-input model/oracle q50 is 2.246/1.088 vs 2.234/1.088; IMDB q50 1.099/1.100 passes.
- Do not use reshuffling as a stability fix; retain the fixed-order true-card base and target AP/PO margins directly.

## 2026-12-09 Round 7 / e040 true/estimated-card mix
- Refuted: PG-card score is 1.619/1.758 (mean 1.689 >1.68 refutation) vs 1.603/1.606 fixed true-card training.
- PG-card JOB score is 3.651/4.481 vs 3.93/3.572; JOB-cx mean improves 7.104->6.812 but misses <6.5 and seed 10 is 7.692.
- MCV score worsens 1.443/1.413->1.474/1.585; true-card score also worsens 1.271->1.343 mean despite 5/2 vs reference.
- JOB-cx Index-Scan slope/mass moves .049/.026 and 9.5/14.0% -> .020/.013 and 22.2/26.1%, opposite the mechanism.
- Exact-input model/oracle q50 is 2.357/1.100 vs 2.234/1.088; est-card response rises only .285->.320 vs 1.159 true.
- Do not promote binary endpoint mixing; require a direct cardinality-response and decisive-margin improvement.

## Harness problem
- E041 harness evaluation and subplex Step 1 disagree on the same checkpoints; e020/e036 controls agree.
- S9 JOB/JOB-cx/PO ratios are 1.485/1.757/1.221 in `result.json` but 2.151/3.305/1.158 in `report/summary.json`; s10 JOB-cx is 1.744 vs 4.197.
- E040 shows the same pattern (s9 JOB-cx 1.516 vs 6.617). Commands: compared experiment `result.json` with each run's `report/summary.json`.
- Per policy, e041 has no verdict or `analysis.md`; fix/re-run the inconsistent evaluation before analysis.

## 2026-12-09 Round 7 / e042 signed-log n_distinct
- Refuted for deployment: PG-card score is 1.652/1.697 (mean 1.675) vs 1.603/1.606 controls; JOB-cx 9.089/8.492 crosses >7.5.
- MCV score retains at 1.458/1.455, but JOB score is 2.864/2.513 vs 2.72/2.283 controls; true-card score mean is 1.290.
- The named invariant is repaired: n_distinct violations fall 30.0/34.0% -> 9.7/11.3% overall/Index Scan.
- JOB-cx global Index-Scan slope stays .001/.004; s9 loses the long bias, while s10 retains 6.0x underprediction and a 36.9% mass.
- True-card JOB loop-vs-Hash loss is 33.06/33.06 s and PO INL-vs-Hash 110.66/114.08 s: tails moved, not removed.
- Out-of-range n_distinct was a real representation defect but not the dominant deployment cause; do not promote normalization alone.

## 2026-12-09 Round 7 / e043 operator sum on true cards
- Refuted: PO Index-Nested-Loop-vs-Hash loss 136.14/107.79 s, both above the >80 s line; PG-card score 1.628/1.903.
- AP response and Seq-Scan table-size elasticity improve, as in e021/e025; the true-card mean 1.354 is 6.6 % worse than e020/e036 (1.271).
- (Supervisor: the phase hit its 2 h limit after writing analysis.md; this entry and the commit were added by hand.)

## 2026-12-10 Round 7 / e040 regenerated analysis
- Corrected subplex confirms refuted: PG-card score 1.619/1.758 (mean 1.689) vs 1.603/1.606 controls, crossing >1.68.
- PG JOB-cx is 5.932/7.692 (mean 6.812 vs 7.102 controls): misses <6.5 and does not hold for both seeds.
- True-card JOB-cx Index-Scan slope/mass is .026/23.8% and .015/25.1% vs .049/9.5% and .026/14.0% controls.
- Exact-input model/oracle q50 is 2.281/1.088 vs 2.234/1.088; est-card response .309 vs .285 and 1.159 truth remains ignored.
- Model loss rises 312/442 -> 430/633 s in aligned seeds; card loss moves 399/371 -> 409/321 s, so mixing worsens the model and not the card cause.
- Retain fixed true-card training; do not promote binary endpoint mixing.

## 2026-12-10 Round 7 / e041 continuous true/estimated-card blend
- Refuted: PG-card score 1.872/1.826 (mean 1.849) and repaired score 1.701/1.671 cross 1.68/1.58 refutation lines.
- PG JOB-cx is 8.254/7.042 (mean 7.648 vs 7.102 controls), not the predicted <6.4.
- True-card JOB-cx Index-Scan slope/mass worsens .049/9.5% and .026/14.0% -> .020/24.5% and .000/17.1%.
- Exact-input q50 is 3.158/1.088 vs named 2.234/1.088; global card response rises .285-.381 -> .455 but remains ignored vs 1.159 truth.
- Model loss rises 312/442 -> 671/880 s; Index-vs-Seq decisive loss rises 32/60 -> 376/461 s, mainly breaking AP.
- Continuous path exposure does not constrain local response or margins; keep fixed true-card training and target loop-aware lookup cost.

## Harness problem
- `python -m autoloop.harness leaderboard` failed refreshing `autoloop/LEADERBOARD.md`.
- Error: `PermissionError: [Errno 13] Permission denied`; no workaround was attempted.

## 2026-12-10 Round 8 diagnosis
- True-card e036 has 442 s model loss versus 371 s added by PostgreSQL cards; deployable PG/repaired scores are 1.606/1.413 (`card_attribution.txt`, `card_injection_score.csv`).
- The largest model failure is (Index) Nested Loop vs Hash: 238.24 s across e036 benchmarks, selected loop plans are 4.4x low (-0.64 dex) while Hash is -0.04 dex; e020 loses 92.12 s on the same pairs.
- Repeated Index Scan vs Seq Scan is second at 62.63 s in e036; AP/AP-agg selected errors are -0.564/-0.583 dex with 0% >10x decisive card errors (`summary.json`).
- Step 2 remains compressed: e020/e036 JOB-cx Index-Scan slopes are 0.049/0.026; e036 is 6.0x low on the long slice and puts 14.0% at one prediction mass (`curve.csv`).
- Step 3: default training has 0 point lookups into >=1 GB tables versus 313 complex + 122 hint-index examples; the model sees total rows, not loops. Exact-input model/oracle q50 is 2.234/1.088 and Actual Loops still separates runtime by 2.112x (`input_gap.txt`).
- Card loss is separate: 90.6% starts at joins, including 289.9 s at `keyword + movie_keyword` (310x error); repaired cards win back 239.1 s, so round 8 targets model loss rather than filter inputs.

## 2026-12-10 Round 8 plan
- Three two-seed proxies e044--e046 (6 runs), zero full; all use the e020/e036 true-card base and are judged on true, PostgreSQL, and repaired-card tracks.
- The existing base plus e045 data-only, e046 loop-input-only, and e044 combined form a 2x2 for the 238-s (I)NL-vs-Hash lookup failure.
- E044 adds log loops + rows/loop and 435 complex/hint-index large-table lookup labels; require aligned loop loss <74/<190 s and PG-card score <=1.61 both.
- E045 adds only the lookup-support data; predicted <20% loop-loss change tests whether labels are unusable without loop decomposition.
- E046 adds only the loop decomposition; target partial loss/slope gains, testing whether representation helps without big-table labels.
- All 6 runs are bold input/data designs. Focused and loader tests pass (11); one-epoch/quick CPU smokes completed; all ready specs validate.
- Defer startup+per-loop structural output until this factorial says whether the feature, data, or interaction moves the same subplex number.

## 2026-12-10 Round 8 / e046 loop-input control
- Inconclusive overall: PG-card score improves 1.603/1.606 -> 1.345/1.498, but repaired score is 1.440/1.521 vs 1.443/1.413.
- True-card (I)NL-vs-Hash loss falls 92.12/238.24 -> 7.83/22.79 s; JOB-cx Index-Scan slope rises .049/.026 -> .285/.114.
- Exact-input model/oracle q50 improves 3.194/1.088 -> 2.752/1.087; Actual-Loops separator only 2.112x -> 1.937x, missing <1.8x.
- Total model loss rises 312.1/442.0 -> 330.7/492.1 s; Index-vs-Seq loss grows 31.7/59.6 -> 261.4/394.1 s.
- Mean true-card score is 1.212 (5/2 vs reference); q50 1.153/1.117 passes the 1.751 guard.
- Subplex cannot ablate/map the new true-loop fields, so explicit multiplicity is not separated from duplicate log-card-per-loop.
- Do not promote alone; require the e044/e045 factorial to retain the loop gain while repairing AP and total model loss.

## 2026-12-10 Round 8 / e045 lookup-data control
- Refuted: data alone cuts true-card (I)NL-vs-Hash loss 92.12/238.24 -> 20.20/29.98 s and model loss 312.1/442.0 -> 234.1/188.0 s.
- JOB-cx Index-Scan slope is seed-mixed at .053/.122 vs .049/.026, but exact-input model/oracle q50 improves 3.194/1.088 -> 2.370/1.088.
- True-card score improves 1.249/1.292 -> 1.176/1.149; all 7 benchmarks beat the fixed reference and q50 1.143/1.114 passes.
- PG-card score worsens 1.603/1.606 -> 1.714/1.700 as card loss rises 399/371 -> 686/821 s; repaired score is 1.477/1.479.
- The 435 complex/hint-index large-table lookups are usable even with folded cards, but the learned margins are card-sensitive and AP regresses.
- Judge e044 by whether it keeps e045's lower loop/total model loss while repairing deployable-card and AP behavior.

## 2026-12-10 Round 8 / e044 loop-aware rich
- Confirmed combined treatment: (I)NL-vs-Hash loss falls 92.12/238.24 -> 13.39/7.37 s; model loss 312.1/442.0 -> 217.5/173.2 s.
- JOB-cx Index-Scan slope rises .049/.026 -> .245/.177; exact-input model/oracle q50 improves 3.194/1.088 -> 2.450/1.087.
- PG-card score is 1.301/1.347 and repaired 1.220/1.315; both beat aligned controls and the 1.476 SUMO score; q50 1.136/1.122 passes.
- The combination repairs control AP tails: Index-vs-Seq loss is 43.56/52.43 s vs 134/79 data-only and 261/394 loop-only.
- Actual-Loops separator worsens 2.112x -> 2.247x; subplex cannot ablate/map log loops versus log card/loop, so field-level cause remains incomplete.
- Retain e044 as the candidate; promotion must preserve both deployable tracks and directly ablate the two loop fields.

## 2026-12-10 Round 9 diagnosis
- E044 cuts true-card model loss to 217.5/173.2 s and (I)NL-vs-Hash loss to 13.39/7.37 s; PG/repaired scores are 1.301/1.347 and 1.220/1.315 (`card_attribution.txt`, `seed_compare.txt`).
- Remaining PO-idx model bias is Merge-vs-Hash: 45.19/40.14 s lost, selected Merge error -0.269/-0.307 dex, only 3.2/4.0% >10x card error; the step-2 curve is flat near 170 ms through 83 ms.
- AP/AP-agg still lose 43.56/52.43 s on Index-vs-Seq across the two seeds, with 0% >10x decisive card error; AP-agg is 1.111/1.168 versus 1.062/1.063 controls despite global slope .99.
- Deployable card loss remains seed-sensitive at 99.5/324.3 s; 85.5/91.0% originates at joins, led by `keyword + movie_keyword` (57.7/61.7 s) and a seed-10 171.5-s three-table join.
- Step 3 is incomplete at field level: exact-input q50 improves 3.194->2.450, but Actual Loops still separates runtime by 2.247x and subplex cannot map/ablate `log_num_loops` versus `log_card_per_loop`; single-field runs are required.

## 2026-12-10 Round 9 plan
- Four experiments / 8 runs: two-seed full promotion e047 plus three two-seed bold proxies; 2 full runs, within the 16-run/3-full limits.
- E047 promotes exact e044 to 100 epochs; require loop loss <25 s, model loss <260 s, and PG/repaired scores <=1.40 in both seeds.
- E048 keeps only log loop count; E049 keeps only log rows/loop. Their aligned loop loss, JOB-cx slope, and deployable scores assign e044's gain to a field instead of score alone.
- E050 adds 22,093 paired stratified access-path alternatives to e044; target Index-vs-Seq loss <35 s and correlation response >2% without losing the loop gain.
- All proxies use seeds 9/10. Default behavior is unchanged; focused tests and bounded CPU train/validation smokes passed, and all four specs validate.

## 2026-12-11 Round 9 / e047 loop-aware full
- Refuted promotion: loop-vs-Hash loss 11.01/4.59 s and model loss 183/203 s pass, but JOB-cx Index-Scan slope is .230/-.650; s10 crosses the <=.05 refutation line.
- PG-card scores improve 1.301/1.347 -> 1.261/1.339 and repaired 1.220/1.315 -> 1.167/1.287; q50 1.123/1.114 passes 1.751.
- True-card score changes only 1.125 -> 1.120; all 7 benchmarks beat the fixed reference in both seeds.
- Exact-input model/oracle q50 improves 2.450/1.087 -> 1.852/1.087, but Actual-Loops separation worsens 2.247x -> 2.353x.
- The 100-epoch cap early-stops at 39/38 versus parent 38/37, so it does not test a materially later checkpoint.
- Retain the recipe on outcome evidence; use e048/e049 for field attribution and do not claim a confirmed longer-training mechanism.

## 2026-12-11 Round 9 / e048 loop count only
- Inconclusive attribution: true-card score 1.126/1.126 and PG/repaired scores 1.289/1.204, 1.331/1.247 retain e044; q50 1.160/1.126 passes.
- Loop-vs-Hash loss is 16.75/3.32 s vs controls 92.12/238.24 and e044 13.39/7.37; total model loss is 219.9/214.0 s vs e044 217.5/173.2.
- JOB-cx Index-Scan slope is .277/.219 vs controls .049/.026 and e044 .245/.177: loop count alone retains the local response.
- Exact-input model/oracle q50 is 3.770/1.087 vs 3.194/1.088 control and 2.450/1.087 e044, crossing the 3.2 refutation line.
- The score did not move through the registered Step-3 cause; rows/loop helps broader calibration even though selected loop margins survive.
- Keep e044's two fields; do not claim loop-count-only causal sufficiency without schema-aware feature interventions.

## 2026-12-11 Round 9 / e049 rows per loop only
- Confirmed true-card mechanism: loop-vs-Hash loss is 4.76/10.51 s and model loss 139.3/171.9 s vs controls 92.12/238.24 and 312.1/442.0 s.
- JOB-cx Index-Scan slope is .096/.110 vs controls .049/.026; exact-input model/oracle q50 improves 3.194/1.088 -> 2.291/1.087.
- True-card score is 1.110/1.100 (7/0 both); q50 1.153/1.131 passes 1.751. Rows/loop retains the local loop response and broader calibration.
- PG/repaired scores are 1.575/1.323 and 1.597/1.344, materially worse than e044; injected-card loss is 536.8/526.8 s.
- E048/e049 each retain loop margins, but only loop-count-bearing e048/e044 preserve deployable robustness; keep e044's two-field recipe pending direct interventions.

## 2026-12-11 Round 9 / e050 loop-aware scan hints
- Refuted: Index-vs-Seq loss rises 43.56/52.43 -> 67.29/73.18 s, crossing the >60 s line in both seeds.
- AP/AP-agg moves 1.111/1.111 -> 1.091/1.155 and 1.068/1.168 -> 1.327/1.262; seed 10 refutes both ratio bounds.
- AP-agg wrong/error moves 76/-.042, 63/.021 -> 46/.028, 69/-.131: error passes, pick count only s9.
- Correlation-0 response rises from 0.1--0.8% to 3.75/5.81%, but AP-agg Index/Seq both move 5.88/5.87%, so the margin cause misses.
- Loop loss stays low at 5.15/10.68 s; PG/repaired scores 1.296/1.223 and 1.496/1.416 pass; q50 1.128/1.128 passes 1.751.
- Score is 1.084/1.168 (mean 1.126 vs e044 1.125), 7/0 both; keep e044 without the scan-only workload.
