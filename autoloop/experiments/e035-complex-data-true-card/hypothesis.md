# e035-complex-data-true-card (human-written comparison run)

## Step 1
JOB and JOB-complex carry most of the avoidable loss. e000 (PostgreSQL cardinalities) is at 2.06 / 6.47, e020 (true
cardinalities) at 1.33 / 1.87, both trained on workload_200k_s1 only.

## Step 2
Compare the step 2 curves with e000 and e020. The IMDB complex subplans that subplex uses are closer to this run's
training distribution, so judge the curves on the benchmark subplans first.

## Step 3
subplex workload_coverage: workload_200k_s1 has no LIKE, IN or IS NULL filter at all; complex_workload_200k_s1 has
them (LIKE 24 %, IN 29 % of the queries) at about the same join cardinality error (16 % off by more than 10x).

## Change
Training data only: complex_workload_200k_s1 of the 19 training databases is added to the e020 recipe (true cardinalities in training and test; diagnostic, not a candidate).

## Predicted framework change
Better than e020 (score 1.249, JOB 1.33, JOB-complex 1.87) by more than the seed noise means that the training data limits the cost model itself, independent of cardinality errors.
