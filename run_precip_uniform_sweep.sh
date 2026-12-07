#!/bin/bash
# Precipitation uniform-depth sweep for the compute/accuracy Pareto plot (Nov 25).
# Uniform-k = a k-layer PredRNN at full depth (compute k/6 of the L=6 model). Existing: uni2_7015,
# uni3_7015 (3 seeds each). New: uni1, uni4, uni5, and full depth re-run on current code
# (deeprerun_7015; the July deep_7015 runs predate the data-order change, see results_update.md §3).
# Same recipe as uni2/uni3: constant lr 1e-3, h64, val every 400 batches, patience 15, AMP.
# Seed 0 was started by hand on shared GPUs (0: deeprerun + uni1, 4: uni5); the rest is queued
# and only starts on a GPU with free memory >= need (default: a fully idle GPU).
set -u
cd "$(dirname "$0")"
PY=${PYTHON:-python}
P="--mode deep --val_interval 400 --amp --gpu 0"
#   CUDA_VISIBLE_DEVICES=0 $PY -u bench_predrnn_precip.py $P --layers 6 --label deeprerun_7015 --seed 0
#   CUDA_VISIBLE_DEVICES=0 $PY -u bench_predrnn_precip.py $P --layers 1 --label uni1_7015 --seed 0
#   CUDA_VISIBLE_DEVICES=4 $PY -u bench_predrnn_precip.py $P --layers 5 --label uni5_7015 --seed 0
QUEUE=("4 0" "6 1" "1 1" "5 1" "4 1" "6 2" "1 2" "5 2" "4 2")   # "layers seed"
need_mib() { echo $(( 6000 + 3500 * $1 + 2000 )); }               # ~26 GB at L=6, + margin
gpu_with_room() {   # idle GPU first; uni4 s0 may also squeeze onto GPU 0/4 if they have room
  local need=$1 allow_shared=$2
  nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits |
  while IFS=', ' read -r i used tot; do
    if [ "$used" -lt 1000 ]; then echo "$i"; return; fi
    if [ "$allow_shared" = 1 ] && { [ "$i" = 0 ] || [ "$i" = 4 ]; } && [ $((tot - used)) -gt "$need" ]; then
      echo "$i"; return; fi
  done; }
for job in "${QUEUE[@]}"; do
  read -r L s <<< "$job"
  label=$([ "$L" = 6 ] && echo deeprerun_7015 || echo uni${L}_7015)
  shared=$([ "$job" = "4 0" ] && echo 1 || echo 0)
  while :; do g=$(gpu_with_room "$(need_mib $L)" "$shared"); [ -n "$g" ] && break; sleep 300; done
  echo "[$(date +%F\ %H:%M)] START $label s$s on GPU$g"
  CUDA_VISIBLE_DEVICES=$g nohup $PY -u bench_predrnn_precip.py $P --layers $L --label $label --seed $s \
    > logs/precip_${label}_s$s.log 2>&1 &
  sleep 600   # let it allocate before the next memory check
done
wait
echo "=== PRECIP UNIFORM SWEEP DONE $(date) ==="
