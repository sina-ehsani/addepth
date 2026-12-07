#!/bin/bash
# Extra test metrics (MAE / SSIM) for the main-table checkpoints -- eval only, no training (Nov 15).
# Precipitation (MAE / CSI / SSIM) is done separately by eval_precip_metrics.py.
set -u
cd "$(dirname "$0")"
PY=${PYTHON:-python}
M20="--hidden 128 --t_in 10 --t_out 10 --num_workers 4 --gpu 0 --eval_ckpt"
M5="--hidden 64 --num_workers 4 --gpu 0 --eval_ckpt"
RAMP="--encode_depths 1 1 1 2 2 2 3 3 4 4"
TAXI="--pool_resplit --hidden 64 --window 7 --gpu 0 --eval_ckpt"
TBJ="--num_workers 4 --gpu 0 --eval_ckpt"
ev() { local gpu=$1; shift; CUDA_VISIBLE_DEVICES=$gpu $PY -u "$@" 2>&1 | grep -E "EVAL|Error|Traceback" | cut -c1-300; }

( for s in 0 1 2; do
    ev 3 bench_predrnn.py --mode uniform --layers 4 --label deepcyc_h128 --seed $s $M20
    ev 3 bench_predrnn.py --mode routed --layers 4 --label initreccyc_h128 --seed $s $M20
    ev 3 bench_predrnn.py --mode custom $RAMP --layers 4 --label rampcyc_h128 --seed $s $M20
    ev 3 bench_predrnn.py --mode uniform --layers 3 --label uni3cyc_h128 --seed $s $M20
  done ) &
( for s in 0 1 2; do
    ev 5 bench_predrnn.py --mode uniform --layers 4 --label deep_long --seed $s $M5
    ev 5 bench_predrnn.py --mode routed --layers 4 --label routed_initrec_lam0 --seed $s $M5
    ev 5 bench_predrnn.py --mode uniform --layers 3 --label uni3 --seed $s $M5
  done
  for s in 1 2; do ev 5 bench_predrnn.py --mode custom $RAMP --layers 4 --label ramp --seed $s $M5; done ) &
( for s in 0 1 2; do
    ev 7 bench_predrnn_taxibj.py --mode deep --layers 4 --label deep --seed $s $TBJ
    ev 7 bench_predrnn_taxibj.py --mode routed --layers 4 --label initramp --seed $s $TBJ
    ev 7 bench_predrnn_taxibj.py --mode deep --layers 3 --label uni3cyc --seed $s $TBJ
    ev 7 bench_predrnn_taxi.py --mode deep --layers 6 --label deep_pooled --seed $s $TAXI
    ev 7 bench_predrnn_taxi.py --mode routed --layers 6 --label initshallow_pooled --seed $s $TAXI
    ev 7 bench_predrnn_taxi.py --mode deep --layers 2 --label uni2_pooled --seed $s $TAXI
    ev 7 bench_predrnn_taxi.py --mode deep --layers 3 --label uni3_pooled --seed $s $TAXI
  done ) &
wait
echo "=== EXTRA METRICS DONE $(date) ==="
