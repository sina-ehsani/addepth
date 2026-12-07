#!/bin/bash
# Grow-from-shallow at 20M (Nov 8), 3 seeds: all-shallow init (margin 1.0) + compute brake
# lambda 5e-4, i.e. the 5.1M growbudget_lam5e-4 config, on the 20M recipe from
# run_tuned_multiseed.sh (h128, lr 5e-4 one-cycle, clip 1.0, 100 epochs, no early stop).
# GPUs: s0/s1 share GPU5/GPU7 with one precip job each; s2 waits for both precip runs on GPU3.
set -u
cd "$(dirname "$0")"
PY=${PYTHON:-python}
T="--hidden 128 --layers 4 --t_in 10 --t_out 10 --lr 5e-4 --sched onecycle --grad_clip 1.0 --epochs 100 --patience 9999 --val_interval 200 --batch_size 16 --num_workers 8 --gpu 0"
G="--mode routed --init_schedule 1 1 1 1 1 1 1 1 1 1 --init_margin 1.0 --lambda_budget 5e-4"
run() { local gpu=$1 log=$2; shift 2
  echo "[GPU$gpu $(date +%F\ %H:%M:%S)] START $log"
  CUDA_VISIBLE_DEVICES=$gpu $PY -u bench_predrnn.py "$@" > "logs/$log.log" 2>&1
  echo "[GPU$gpu $(date +%F\ %H:%M:%S)] DONE  $log (exit $?)"; }
run 5 grow20m_lam5e-4_s0 $G $T --label growcyc_lam5e-4_h128 --seed 0 &
run 7 grow20m_lam5e-4_s1 $G $T --label growcyc_lam5e-4_h128 --seed 1 &
( # s2 was started by hand on GPU0 (Nov 8) instead of waiting for GPU3
  : run 3 grow20m_lam5e-4_s2 $G $T --label growcyc_lam5e-4_h128 --seed 2 ) &
wait
echo "=== GROW 20M DONE $(date) ==="
