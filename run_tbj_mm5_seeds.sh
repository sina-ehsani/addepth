#!/bin/bash
# Extra seeds (Nov 2):
#  GPU4: MMNIST 5.1M full depth (long) s1,s2 + router (warm-start recency) s2  [s2 was killed in July]
#  GPU6: TaxiBJ full depth s1,s2 + router (warm-start ramp [1,2,3,4]) s1,s2, then the TaxiBJ
#        uniform-3 control re-run on the SAME one-cycle recipe (the Oct 26 uni3 runs used the script
#        default constant lr 1e-3 + early stop, i.e. not matched to deep/router).
# Recipes recovered by replaying seed 0: TaxiBJ deep reproduces the original log exactly with
#   onecycle lr 5e-4 + amp (grad_clip 1.0 vs none indistinguishable over 3.8k batches; originals ran
#   all 50 epochs -> patience 9999). 5.1M: copied from run_predrnn_3seed.sh (deep_long) and the
#   router log header (init [1^9,4], margin 3, lambda 0) + the standard 5.1M recipe.
set -u
cd "$(dirname "$0")"
PY=${PYTHON:-python}
M5="--layers 4 --hidden 64 --amp --num_workers 8 --gpu 0"
TB="--amp --sched onecycle --lr 5e-4 --grad_clip 1.0 --patience 9999 --gpu 0"
run() { local gpu=$1 script=$2 log=$3; shift 3
  echo "[GPU$gpu $(date +%F\ %H:%M:%S)] START $log"
  CUDA_VISIBLE_DEVICES=$gpu $PY -u $script "$@" > "logs/$log.log" 2>&1
  echo "[GPU$gpu $(date +%F\ %H:%M:%S)] DONE  $log (exit $?)"; }

for s in 1 2; do
  run 4 bench_predrnn.py deep_long_s$s --mode uniform --label deep_long --epochs 150 --patience 40 $M5 --seed $s &
done
run 4 bench_predrnn.py routed_L4_initrec_lam0_s2 --mode routed --init_schedule 1 1 1 1 1 1 1 1 1 4 \
  --lambda_budget 0.0 --label routed_initrec_lam0 --epochs 50 --patience 15 $M5 --seed 2 &

( for s in 1 2; do
    run 6 bench_predrnn_taxibj.py taxibj_deep_s$s --mode deep --layers 4 --label deep $TB --seed $s &
    run 6 bench_predrnn_taxibj.py taxibj_initramp_s$s --mode routed --layers 4 --init_schedule 1 2 3 4 \
      --init_margin 3.0 --lambda_budget 0.0 --label initramp $TB --seed $s &
  done; wait
  for s in 0 1 2; do
    run 6 bench_predrnn_taxibj.py uni3cyc_taxibj_s$s --mode deep --layers 3 --label uni3cyc $TB --seed $s &
  done; wait ) &

wait
echo "=== TBJ + MMNIST-5.1M SEEDS DONE $(date) ==="
