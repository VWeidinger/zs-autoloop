# How the subplex framework drove the experiments (generated, do not edit)

Built by `python -m autoloop.harness framework-report` from the hypotheses, analyses, results and the automatically recorded subplex commands of every agent phase.

## Framework use per agent phase

| phase | step 1 where | step 2 what | step 3 why | step 3 training (step 7) | guide/other |
|---|---|---|---|---|---|
| plan-r1 | 3 | 6 | 0 | 4 | 3 |
| analyse-e000-baseline-pgopt-proxy | 0 | 0 | 0 | 0 | 3 |
| analyse-e001-baseline-pgopt-full | 2 | 2 | 4 | 0 | 3 |

## Experiments

### e000-baseline-pgopt-proxy

- **targeted (step 1):** -
- **behaviour (step 2):** -
- **cause (step 3):** -
- **change:** -
- **score:** -
- **verdict:** -
- **what only subplex showed:** -

### e001-baseline-pgopt-full

- **targeted (step 1):** -
- **behaviour (step 2):** -
- **cause (step 3):** -
- **change:** -
- **score:** 1.7674730056080379
- **verdict:** **Inconclusive baseline replication:** the unchanged model scored 1.767 versus 1.808 for the historical reference (-2.3%, below the approximately 5% noise threshold), with 4 better / 1 worse / 2 same benchmarks, but the human-written hypothesis specified no predicted framework quantities and the underlying behaviour changed in conflicting ways. The run finished normally (exit 0; gate passed). Its  ...
- **what only subplex showed:** Only subplex showed that an apparently similar baseline (q50 1.251 -> 1.252; score -2.3%) learned a qualitatively different function: the common prediction floor disappeared, scan/table-card elasticities recovered, output-column sensitivity doubled, and benchmark gains came from a few decisive-node loss reductions rather than uniformly better estimates. It also exposed the AP side effect: fewer wr ...

