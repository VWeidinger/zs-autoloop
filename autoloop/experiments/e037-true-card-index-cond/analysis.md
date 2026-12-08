# e037-true-card-index-cond: analysis

## Verdict

**Inconclusive:** the combination passed all three decisive-tail thresholds and improved the registered scan slope, but it scored 1.268 versus parent e020's 1.249, missed the long-scan bias target, and subplex drops the only added input from its decoded-input signature; on the diagnostic true-card track it is 6 better / 1 worse than the fixed Zero-Shot reference.

## Step 1 - where selection changed

The registered decisive quantities all passed, but the incremental change from e020 was mostly preservation rather than improvement:

| quantity | fixed reference | before | e037 | prediction |
|---|---:|---:|---:|---|
| true-card JOB loop-vs-Hash lost s | 119.19 | 20.49 e020 | **28.54** | <70: pass |
| true-card JOB-complex loop-vs-Hash lost s | 224.94 | 21.51 e020 | **21.51** | <90: pass |
| AP Index-Scan-vs-Seq-Scan lost s | 138.06 | 39.25 e017; 11.13 e020 | **33.64** | <45: pass |

E037 has 45 JOB wrong picks versus 46 for e020 and 82 for the reference. Its JOB loop loss is 20.93 s from Index Nested Loop versus Hash Join plus 7.61 s from Nested Loop versus Hash Join. JOB-complex has five wrong picks versus six for e020 and 21 for the reference; the same statement accounts for the 21.51-s Nested-Loop-vs-Hash loss in both true-card runs. AP has 92 wrong picks versus 65 for e020 and 95 for the reference: the named Index-vs-Seq loss stays below threshold, but the reverse Seq-vs-Index pair adds 15.82 s.

Against the fixed reference, the result ratios are JOB-light 1.047, JOB 1.344, JOB-complex 1.758, AP 1.174, AP-aggregate 1.126, PO 1.411 and PO-index 1.139: six wins and one loss. E020 was 1.021/1.329/1.869/1.101/1.062/1.206/1.329. Relative to that parent, e037 improves JOB-complex and PO-index but regresses the other five benchmarks; score changes 1.249 to 1.268 (+1.5%, below the single-seed noise bar). Parent-to-child flips add 20.80 s on AP and 63.52 s on PO while saving 5.77 s on JOB-complex and 46.47 s on PO-index. Against the reference, e037's JOB flips are 60 better / 18 worse for -156.88 s and JOB-complex is 18 / 3 for -280.02 s; AP is 68 / 65 for -94.50 s, exposing the larger number of small AP regressions hidden by the decisive-tail target.

The oracle true-card track is diagnostic and is not comparable with PostgreSQL or SUMO. With deployable PostgreSQL cards injected, e037 scores **1.569 / JOB score 3.777**, versus e020's 1.603 / 3.93; its ratios are 1.023/1.925/7.413/1.174/1.126/1.050/1.154 in the benchmark order above. With MCV correction it scores **1.434 / 2.755**, versus e020's 1.443 / 2.72, with JOB/JOB-complex at 1.667/4.555. These incremental gains are mixed and below the 5--10% seed-noise threshold; the PostgreSQL-card score is 2.9% below PostgreSQL's 1.616 but 6.3% above the 1.476 SUMO reference, while the separate MCV track is below both.

## Step 2 - how the model's behaviour changed

The JOB-complex Index-Scan curve partially meets the prediction. The fixed reference is flat (slope 0.000); index-condition-only e017 is also flat at about 113--139 ms (slope 0.015). E020 has a breakpoint at 57.0 ms followed by slope **0.247** and a fitted long-segment bias of **1.22x under**. E037 moves the breakpoint to 275 ms and the long slope to **0.491**, passing the `>0.15` target, but its fitted bias is **3.02x under** (`bias2_x=0.331`), missing the `<2.5x` target while staying short of the `>3.5x` refutation line.

Thus the combination separates long Index Scans more strongly but shifts their level too low. The broader complex-workload shape remains compressed: predictions use 33% of the truth's dynamic range, and the global log-log slope is 0.24. The favorable JOB/JOB-complex tail ranks therefore do not establish calibrated scan costs.

## Step 3 - whether the cause moved

The exact-input model/oracle q50 changes from **3.194 / 1.088** in e020 to **2.804 / 1.088** in e037. The model value improves 12.2% but misses the preregistered `<2.8` line by 0.004; the unchanged oracle passes `<=1.2` and locates the improvement in learned use rather than additional runtime-identifying information. However, `input_gap.txt` explicitly says that `is_index_cond` is dropped from the `Index Cond` signature, and the counterfactual stage has no toggle for it. The framework therefore cannot attribute the learned-response change to the only added feature. Consistently, the observational lookup Index-Scan card response moves 0.086 to 0.059 dex/SD against 0.432 truth rather than improving.

The negative control passes. JIT remains the leading raw-plan regime marker: `jit_present` runtime-at-risk changes only 0.1501 to 0.1485 (effect 2.48x to 2.45x), and `jit_total_ms` stays second at 0.0979 to 0.0972. No execution-time input was added. This rules out a newly supplied JIT signal, but does not prove direct use of the index-condition role.

The true-card IMDB 200k q50 is **1.138**, versus e020's 1.132 and the 1.751 guard, so the guard passes.

## Explanation

True-card supervision remains responsible for the large gap from the fixed reference: it preserves the low loop-vs-Hash regrets and the deployable true-train/estimated-test lead. Adding the index-condition role preserves the preregistered AP tail and produces a steeper JOB-complex Index-Scan segment, while exact-input model q50 improves.

The incremental evidence is not a confirmation. E037 does not beat e020 on the true-card score, its AP and PO parent flips cost 84.32 s, and the stronger scan slope is offset by 3.02x long underprediction. On the fair PostgreSQL-card and separate MCV tracks, score changes are only 2.1% and 0.6%, with mixed JOB scores. Most importantly, the framework cannot show that the change acted through `is_index_cond`: its decoded signature omits that field and its counterfactuals do not intervene on it. Keep true-card training as the base, but do not claim that the added flag improves it without a direct feature intervention and another seed.

## Framework value

The score alone ranks e037 second and hides why it does not advance the parent. Subplex showed that all targeted decisive tails survived, but the incremental trade-off moved runtime from PO-index/JOB-complex into PO/AP; it also separated a better slope from a worse long-scan level and showed that the exact-input oracle did not move. The JIT negative control ruled out an execution-input explanation.

The framework fell short at the decisive causal link: its decoded-input signature still drops `is_index_cond`, so neither the q50 change nor individual rank-margin flips can be assigned to the new flag. A schema-aware signature and categorical toggle proposal is recorded in `autoloop/SUBPLEX_FEEDBACK.md`. As already recorded for e036, `card_injection` also lacks plan IDs and decisive-node reports, so the deployable score changes cannot be localized to specific margins.
