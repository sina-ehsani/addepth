#!/bin/bash
# Input-conditioned vs positional router on PredRNN precipitation (Nov 7), 3 seeds each.
# Input-conditioned = content MLP + per-position bias, warm-started at the same prior
# [1,1,1,1,1,6] (MLP output zeroed, so it starts exactly at the positional warm start).
# The positional router is RE-RUN alongside on the same current code + recipe: replaying the
# July runs showed a data-order change since July, so July numbers are not like-for-like.
# Recipe = the precip uniform controls (run_uniform3.sh): script defaults + val_interval 400 + amp.
set -u
cd "$(dirname "$0")"
PY=${PYTHON:-python}
R="--mode routed --layers 6 --init_schedule 1 1 1 1 1 6 --init_margin 3.0 --lambda_budget 0.0 --val_interval 400 --amp --gpu 0"
run() { local gpu=$1 log=$2; shift 2
  echo "[GPU$gpu $(date +%F\ %H:%M:%S)] START $log"
  CUDA_VISIBLE_DEVICES=$gpu $PY -u bench_predrnn_precip.py "$@" > "logs/$log.log" 2>&1
  echo "[GPU$gpu $(date +%F\ %H:%M:%S)] DONE  $log (exit $?)"; }
run 1 precip_inputcond_s0 $R --input_conditioned --label inputcond_7015 --seed 0 &
run 5 precip_inputcond_s1 $R --input_conditioned --label inputcond_7015 --seed 1 &
run 7 precip_inputcond_s2 $R --input_conditioned --label inputcond_7015 --seed 2 &
run 3 precip_posrerun_s0 $R --label posrerun_7015 --seed 0 &
run 3 precip_posrerun_s1 $R --label posrerun_7015 --seed 1 &
run 1 precip_posrerun_s2 $R --label posrerun_7015 --seed 2 &
wait
echo "=== PRECIP INPUT-COND + POSITIONAL RERUN DONE $(date) ==="
