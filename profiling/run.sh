#!/usr/bin/env bash
# usage: run.sh <run_name> <epochs> [extra main.py args]   (env: GPU, PYSPY=1, PROF_* passed through)
set -euo pipefail
RUN=$1; EPOCHS=$2; shift 2
BASE=/mnt/labstore/vweidinger/profile_zs
OUT=$BASE/runs/$RUN
CODEDIR=${CODEDIR:-$BASE/code}
CODE=$CODEDIR/src/ldb_models
PY=/mnt/labstore/vweidinger/agent_zs-autoloop/venvs/3fedfb092158/bin/python
P3=/mnt/labstore/SIGs/ML/learned_db/runs/parsed_plans3
mkdir -p "$OUT"
export PROF_OUT=$OUT PROF_SRC=$CODE
export PYTHONPATH=$CODEDIR/src PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES=${GPU:?set GPU}
unset WANDB_API_KEY WANDB_ENTITY WANDB_PROJECT WANDB_RUN_GROUP
export WANDB_MODE=offline WANDB_DIR=$OUT WANDB_SILENT=true
TRAIN=""
for db in accidents_scaled1 airline_scaled1 baseball_scaled10 basketball_scaled200 carcinogenesis_scaled674 consumer_scaled6 credit_scaled5 employee_scaled3 fhnk_scaled2 financial_scaled4 geneea_scaled23 genome_scaled6 hepatitis_scaled2000 movielens_scaled8 seznam_scaled2 ssb_scaled1 tournament_scaled50 tpc_h_scaled1 walmart_scaled1; do
  TRAIN="$TRAIN $P3/$db/workload_200k_s1.json"
done
TEST=""
for f in workload_200k_s1 join_order job_w_optimal_w_idxs job_complex_w_optimal_w_idxs access_path_selection access_path_selection_with_aggregate physical_operator physical_operator_w_idx; do
  TEST="$TEST $P3/imdb_scaled1/$f.json"
done
if [ "${SMOKE:-0}" = 1 ]; then TEST="$P3/imdb_scaled1/physical_operator.json $P3/imdb_scaled1/join_order.json"; fi
CMD=("$PY" -X importtime "$BASE/tools/prof_wrap.py" --mode train
  --wandb_project profile-zs --wandb_name "profile/$RUN"
  --model_type "pm-zeroshot-include_pg_opt_workloads-reproducible_message_passing-epochs$EPOCHS"
  --device cuda:0 --model_dir "$OUT/models" --target_dir "$OUT/evaluation"
  --statistics_file /mnt/labstore/SIGs/ML/learned_db/feature_statistics/parsed_plans3_feature_statistics_v20260309.json
  --seed 9 --version 5 --workload_runs $TRAIN --test_workload_runs $TEST --qo_eval_after_each_epoch "$@")
{ echo "host=$(hostname) gpu=$GPU start=$(date -Is)"; cd $CODEDIR && git log --oneline -1 && git status --short | head; } > "$OUT/setup.txt"
printf '%q ' "${CMD[@]}" >> "$OUT/setup.txt"; echo >> "$OUT/setup.txt"
nvidia-smi dmon -i "$GPU" -s um -d 1 -o T > "$OUT/dmon.txt" 2>&1 &
DMON=$!
if [ "${PYSPY:-0}" = 1 ]; then
  timeout --kill-after=60 "${MAXMIN:-50}m" "$BASE/tools/pyspy/bin/py-spy" record --rate 20 --idle --subprocesses --format raw -o "$OUT/pyspy.raw" -- "${CMD[@]}" > "$OUT/train.log" 2> "$OUT/importtime_and_stderr.log" &
else
  timeout --kill-after=60 "${MAXMIN:-50}m" "${CMD[@]}" > "$OUT/train.log" 2> "$OUT/importtime_and_stderr.log" &
fi
MAIN=$!
python3 "$BASE/tools/sampler.py" "$MAIN" "$OUT/cpu.csv" 2 &
SAMP=$!
set +e
wait $MAIN; RC=$?
kill $DMON 2>/dev/null; wait $SAMP 2>/dev/null
echo "end=$(date -Is) rc=$RC" >> "$OUT/setup.txt"
exit $RC
